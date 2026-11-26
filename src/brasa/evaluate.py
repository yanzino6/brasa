"""Evaluate a trained model by generating answers and scoring them.

    uv run python -m brasa.evaluate --run runs/brasa-12m
    uv run python -m brasa.evaluate --run runs/brasa-12m --model-card model-card.json     # the release card
    uv run python -m brasa.evaluate --run runs/brasa-12m --tune-prior                     # see tune_prior()
    uv run python -m brasa.evaluate --run runs/brasa-12m --tune-rerank                    # see tune_rerank()

Every question is answered in several modes: open-book (facts from the retriever in the prompt, the way the
browser does it) and closed-book (question only, the answer has to come from the weights), each with free
greedy decoding and with decoding constrained to the knowledge base (the mode names ending in
"_constrained"; see constrain.py). Two more, on request (--modes):
  open_book_retrieved      open-book, and the answer may only be made of the facts that are IN THE CONTEXT
                           (or be one of the fixed answers): the model chooses among what the retriever found
  open_book_ranked         the same, and the retriever's ranking counts as a prior on that choice
                           (--prior-weight nats per rank, see constrain.ranking_priors): what the site does
  open_book_reranked       the same, and a learned re-ranking head (rerank.py: a cross-encoder score from the same
                           network) re-orders the retriever's top-K before the facts are shown and weighs in on the
                           choice (--rerank-k/-weight/-retriever-weight, see constrain.rerank_select; tuned on
                           validation by --tune-rerank). Needs a head: <run>/rerank_head.pt or a joint run's checkpoint
  first_hit                no model at all: the answer is the retriever's first fact. The baseline every
                           open-book number has to beat; it can never decline a question
Splits: "train" is a sample of SEEN questions, "val" and "test" are held-out paraphrases plus unseen
out-of-scope questions; "final" is the untouched slice, evaluated once for the released model.

Strict metrics (per split and mode: overall, per language, per question kind, per topic):
  em                       normalised exact match (case, punctuation and spacing ignored)
  f1                       token-level F1 against the gold answer
  key_span_recall          share of the required names/numbers (key_spans) present in the answer
  refusal_precision/recall an answer counts as a refusal when it matches one of the refusal texts of the
                           data (token F1 >= 0.6); recall is measured on the out-of-scope questions
  refusal_rate             share of answers that are refusals (should be ~0 for in-scope groups)
  language_consistency     share of answers written in the language of the question
  unsupported_number_rate  share of the numbers in the answers that appear neither in the gold answer,
                           nor in the retrieved context, nor in the question (digits only: "nine" is
                           not checked)
  retrieval_hit            open-book only: share of questions whose gold facts were all retrieved; the
                           "by_retrieval" group scores the answers separately for the questions whose gold
                           facts were retrieved and for those where the retriever missed them

Metrics that describe what a visitor gets (an adjacent fact of the right subject is often a fine answer,
an invented sentence never is):
  verbatim_rate            share of answers made only of curated sentences: one fact, two or three facts
                           in a row, or one of the fixed answers. 1 - verbatim_rate is the share of
                           answers the model worded itself (blends, invented numbers, broken sentences)
  right_topic_rate         questions with gold facts: the answer is one to three curated facts and all of
                           them belong to a topic of the gold facts (exact matches included)
  gold_in_top1/2/4         open-book only, the retriever alone: all gold facts among its first k hits
                           (a question with two gold facts cannot score at k = 1); in open_book_reranked, the
                           facts shown, in their fused order
  candidates_hit,          open_book_reranked only: the gold facts are among the K candidates the head scored;
  retriever_gold_in_top1   they are the retriever's first hit (what re-ranking has to beat)
  oos_auc_max_score        open_book_reranked only: AUC of the best head score, facts questions against questions
                           without facts (a diagnostic: the head does not decide what is out of scope)

Results go to <run>/eval.json, the individual answers to <run>/predictions.jsonl and a summary into the
model card (default <run>/model-card.json).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import torch

from .config import EOS, PAD, PromptConfig
from .constrain import PRIOR_KINDS, AnswerTrie, constrained_answers, ranking_priors, rerank_select
from .data import LANGS, Dataset, QARecord, build_prompt, load_dataset
from .model import GPT
from .retrieval import LAYOUTS, Bm25Retriever, kb_answers
from .tokenizer import BPETokenizer

MODES = ("open_book", "closed_book", "open_book_constrained", "closed_book_constrained")
EXTRA_MODES = ("open_book_retrieved", "open_book_ranked", "open_book_reranked", "first_hit")
# weight 0 = no prior (open_book_ranked = open_book_retrieved). "score" keeps multi-fact answers better than
# "rank" at the same exact match (research log, entry 13), so it is the kind --tune-prior sweeps by default.
DEFAULT_PRIOR = {"kind": "score", "weight": 0.0, "fixed": 0.0}
TOP_KS = (1, 2, 4)
RERANK_KEYS = ("k", "weight", "retriever_weight", "kind")
RERANK_METRICS = ("candidates_hit", "retriever_gold_in_top1", "oos_auc_max_score", "shown_other_lang")

# --------------------------------------------------------------------------------------- text metrics
_WORD = re.compile(r"\w+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

_PT = set("o os um uma de da dos das em na nos nas é que com para por não ele ela você sobre mais como seu sua "
          "dele dela tem são foi está só sei pelo pela ou ao também já meu minha isso este esta esse essa muito "
          "quando onde qual quais quem trabalho perguntas responder tente perguntar e se sou pode".split())
_EN = set("the an of in on at is are was were he she his her him you your and or with for to about by from "
          "has have had it its this that these those can only answer questions not does did what who where "
          "when which how i my be been but if more most work try asking am ask".split())


def tokens(text: str) -> list[str]:
    """Lower-cased word tokens; punctuation and spacing are dropped, accents are kept."""
    return _WORD.findall(unicodedata.normalize("NFC", text).lower())


def exact_match(pred: str, gold: str) -> float:
    return float(tokens(pred) == tokens(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return float(p == g)
    remaining: dict[str, int] = defaultdict(int)
    for w in g:
        remaining[w] += 1
    common = 0
    for w in p:
        if remaining[w] > 0:
            common += 1
            remaining[w] -= 1
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def contains_span(pred: str, span: str) -> bool:
    """True when the tokens of span occur contiguously in pred ("40" does not match "140")."""
    p, s = tokens(pred), tokens(span)
    return bool(s) and any(p[i : i + len(s)] == s for i in range(len(p) - len(s) + 1))


def detect_language(text: str) -> str | None:
    """'pt', 'en' or None: counts function words of each language (and accented words for Portuguese)."""
    ws = tokens(text)
    pt = sum(w in _PT for w in ws) + sum(any(c in "ãõáéíóúâêôàç" for c in w) for w in ws)
    en = sum(w in _EN for w in ws)
    return None if pt == en else ("pt" if pt > en else "en")


def numbers(text: str) -> list[str]:
    return [n.replace(",", ".") for n in _NUMBER.findall(text)]


def is_refusal(pred: str, refusals: list[str], threshold: float = 0.6) -> bool:
    return any(f1_score(pred, r) >= threshold for r in refusals)


class FactMatcher:
    """Recognises curated sentences in an answer, with the same normalisation as exact match."""

    def __init__(self, dataset: Dataset):
        self.by_tokens: dict[tuple[str, ...], str] = {}
        for fact in dataset.facts.values():
            for lang in LANGS:
                self.by_tokens.setdefault(tuple(tokens(fact.text(lang))), fact.id)
        self.lengths = sorted({len(k) for k in self.by_tokens})
        self.canonical = {tuple(tokens(r.a)) for r in dataset.qa if not r.facts}

    def facts(self, pred: str, max_sentences: int = 3) -> list[str] | None:
        """The fact ids when pred is one to max_sentences curated facts in a row, else None."""
        p = tuple(tokens(pred))

        def walk(start: int, left: int) -> list[str] | None:
            if start == len(p):
                return []
            if left == 0:
                return None
            for n in self.lengths:
                if start + n > len(p):
                    break
                fact_id = self.by_tokens.get(p[start : start + n])
                rest = walk(start + n, left - 1) if fact_id is not None else None
                if rest is not None:
                    return [fact_id, *rest]
            return None

        return walk(0, max_sentences) if p else None

    def is_canonical(self, pred: str) -> bool:
        return tuple(tokens(pred)) in self.canonical


# --------------------------------------------------------------------------------------- generation
@torch.no_grad()
def generate_answers(model: GPT, tok: BPETokenizer, prompts: list[list[int]], max_new_tokens: int,
                     device: torch.device | str, max_tokens: int = 60000) -> list[str]:
    """Greedy answers for many prompts at once.

    Rows are right-padded and the whole batch is re-run at every step: causal attention makes the padding
    after a row's last token invisible to it, so no attention mask and no per-row cache are needed."""
    model.eval()
    pad, eos = tok.special_ids[PAD], tok.special_ids[EOS]
    block = model.cfg.block_size
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    answers = [""] * len(prompts)
    start = 0
    while start < len(order):
        longest = len(prompts[order[start]])
        end = start + 1
        while end < len(order):
            width = min(block, len(prompts[order[end]]) + max_new_tokens)
            if (end - start + 1) * width > max_tokens:
                break
            longest = len(prompts[order[end]])
            end += 1
        rows = order[start:end]
        width = min(block, longest + max_new_tokens)
        buf = torch.full((len(rows), width), pad, dtype=torch.long, device=device)
        for r, i in enumerate(rows):
            buf[r, : len(prompts[i])] = torch.tensor(prompts[i], device=device)
        cur = torch.tensor([len(prompts[i]) for i in rows], device=device)
        done = cur >= width
        index = torch.arange(len(rows), device=device)
        for _ in range(max_new_tokens):
            logits, _, _ = model(buf[:, : int(cur.max())])
            nxt = logits[index, cur - 1].argmax(-1)
            active = ~done
            buf[index[active], cur[active]] = nxt[active]
            done = done | (nxt == eos)
            cur = torch.where(done, cur, cur + 1)
            done = done | (cur >= width)
            if bool(done.all()):
                break
        for r, i in enumerate(rows):
            gen = buf[r, len(prompts[i]) :].tolist()
            gen = gen[: gen.index(eos)] if eos in gen else [t for t in gen if t != pad]
            answers[i] = tok.decode(gen).strip()
        start = end
    return answers


# --------------------------------------------------------------------------------------- scoring
def score_record(rec: QARecord, pred: str, context: list[str], refusals: list[str], dataset: Dataset,
                 retrieved: list[str] | None, matcher: FactMatcher | None = None,
                 candidates: list[str] | None = None, rerank_scores: list[float] | None = None) -> dict:
    matcher = matcher or FactMatcher(dataset)
    answer_facts = matcher.facts(pred)
    gold_topics = {dataset.facts[f].topic for f in rec.facts}
    supported = set(numbers(rec.a)) | set(numbers(rec.q)) | {n for c in context for n in numbers(c)}
    nums = numbers(pred)
    row = {
        "id": rec.id, "lang": rec.lang, "kind": rec.kind, "split": rec.split, "topic": dataset.topic_of(rec),
        "q": rec.q, "gold": rec.a, "pred": pred,
        "em": exact_match(pred, rec.a), "f1": round(f1_score(pred, rec.a), 4),
        "spans_total": len(rec.key_spans), "spans_found": sum(contains_span(pred, s) for s in rec.key_spans),
        "refused": is_refusal(pred, refusals), "lang_detected": detect_language(pred),
        "numbers": len(nums), "unsupported_numbers": sum(n not in supported for n in nums),
        "answer_facts": answer_facts, "verbatim": answer_facts is not None or matcher.is_canonical(pred),
        "right_topic": (answer_facts is not None and all(dataset.facts[f].topic in gold_topics for f in answer_facts)
                        if rec.facts else None),
    }
    if retrieved is not None:
        row["retrieved"] = retrieved
        row["retrieval_hit"] = (set(rec.facts) <= set(retrieved)) if rec.facts else None
        for k in TOP_KS:
            row[f"gold_in_top{k}"] = (set(rec.facts) <= set(retrieved[:k])) if rec.facts else None
    if candidates is not None:  # open_book_reranked: what the head was given and what it said
        row["candidates"] = candidates
        row["rerank_scores"] = [round(s, 6) for s in rerank_scores or []]
        row["answerable"] = bool(rec.facts)
        row["candidates_hit"] = (set(rec.facts) <= set(candidates)) if rec.facts else None
        row["retriever_gold_in_top1"] = (set(rec.facts) <= set(candidates[:1])) if rec.facts else None
    return row


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def auc(positives: list[float], negatives: list[float]) -> float | None:
    """P(a positive scores above a negative), ties counting half; None when either group is empty."""
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return round(wins / (len(positives) * len(negatives)), 4)


def aggregate(rows: list[dict]) -> dict:
    """Metrics of one group of scored answers."""
    n = len(rows)
    detected = [r for r in rows if r["lang_detected"] is not None]
    oos = [r for r in rows if r["kind"] == "oos"]
    refused = [r for r in rows if r["refused"]]
    hits = [r["retrieval_hit"] for r in rows if r.get("retrieval_hit") is not None]
    with_gold = [r for r in rows if r.get("right_topic") is not None]
    out = {
        "n": n,
        "em": _ratio(sum(r["em"] for r in rows), n),
        "f1": _ratio(sum(r["f1"] for r in rows), n),
        "key_span_recall": _ratio(sum(r["spans_found"] for r in rows), sum(r["spans_total"] for r in rows)),
        "refusal_rate": _ratio(len(refused), n),
        "refusal_precision": _ratio(sum(r["kind"] == "oos" for r in refused), len(refused)),
        "refusal_recall": _ratio(sum(r["refused"] for r in oos), len(oos)),
        "language_consistency": _ratio(sum(r["lang_detected"] == r["lang"] for r in detected), len(detected)),
        "unsupported_number_rate": _ratio(sum(r["unsupported_numbers"] for r in rows), sum(r["numbers"] for r in rows)),
        "answers_with_unsupported_number": _ratio(sum(r["unsupported_numbers"] > 0 for r in rows), n),
        "verbatim_rate": _ratio(sum(bool(r.get("verbatim")) for r in rows), n),
        "right_topic_rate": _ratio(sum(r["right_topic"] for r in with_gold), len(with_gold)),
    }
    if hits:
        out["retrieval_hit"] = _ratio(sum(hits), len(hits))
        for k in TOP_KS:
            out[f"gold_in_top{k}"] = _ratio(sum(bool(r.get(f"gold_in_top{k}")) for r in rows
                                                if r.get("retrieval_hit") is not None), len(hits))
    reranked = [r for r in rows if "candidates" in r]
    if reranked:  # open_book_reranked
        found = [r for r in reranked if r["candidates_hit"] is not None]
        out["candidates_hit"] = _ratio(sum(bool(r["candidates_hit"]) for r in found), len(found))
        out["retriever_gold_in_top1"] = _ratio(sum(bool(r["retriever_gold_in_top1"]) for r in found), len(found))
        best = [max(r["rerank_scores"], default=float("-inf")) for r in reranked]
        out["shown_other_lang"] = _ratio(sum(r.get("shown_other_lang", 0.0) for r in reranked), len(reranked))
        out["oos_auc_max_score"] = auc([b for r, b in zip(reranked, best, strict=True) if r["answerable"]],
                                       [b for r, b in zip(reranked, best, strict=True) if not r["answerable"]])
    return out


def report(rows: list[dict]) -> dict:
    def by(key: str) -> dict:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        return {k: aggregate(v) for k, v in sorted(groups.items())}

    out = {"overall": aggregate(rows), "by_lang": by("lang"), "by_kind": by("kind"), "by_topic": by("topic")}
    with_gold = [r for r in rows if r.get("retrieval_hit") is not None]
    if with_gold:  # open-book: separate what the retriever lost from what the model got wrong
        out["by_retrieval"] = {"gold_retrieved": aggregate([r for r in with_gold if r["retrieval_hit"]]),
                               "gold_missed": aggregate([r for r in with_gold if not r["retrieval_hit"]])}
    return out


def retriever_for(run: dict, lexical, model: GPT, tok: BPETokenizer, device, which: str = "auto",
                  encoder: str | Path | None = None):
    """(retriever, description) a run answers open-book questions with.

    "lexical" is the BM25 index alone. "auto" adds what the run has learned: a run trained with
    --retrieval-weight ranks the facts with its own hidden states too (BM25 and cosine fused with the weight
    chosen on validation, recorded in run.json). `encoder` fuses a stand-alone brasa.encoder run instead."""
    from .encoder import DenseRetriever, load_encoder

    def fused(net, net_tok, pooling, weight):
        return DenseRetriever(net, net_tok, lexical.docs, pooling, lexical, weight, device)

    if encoder:
        net, net_tok, enc_run = load_encoder(encoder, device)
        report = Path(encoder) / "eval-retrieval.json"
        weight = json.loads(report.read_text(encoding="utf-8")).get("best_weight", 1.0) if report.exists() else 1.0
        pooling = enc_run["checkpoint"]["encoder_config"]["pooling"]
        return fused(net, net_tok, pooling, weight), {"kind": "bm25+encoder", "encoder": str(encoder), "weight": weight}
    info = run.get("retrieval") or {}
    if which == "auto" and info.get("weight") is not None:
        return fused(model, tok, info["pooling"], info["weight"]), {"kind": "bm25+own", "weight": info["weight"]}
    return lexical, {"kind": "bm25"}


def answer_tries(dataset: Dataset, tok: BPETokenizer, retriever=None, langs=(*LANGS, None)) -> dict:
    """{lang: AnswerTrie} of what constrained decoding may write; the key None allows both languages.

    The sentences come from the retrieval index when it carries them (what the browser ships), otherwise
    from the dataset, which gives the same trie for an index built from that dataset."""
    index = getattr(retriever, "index", None)
    if not (index and "answers" in index):
        docs = [{"id": f.id, "lang": lang, "text": f.text(lang)} for f in dataset.facts.values() for lang in LANGS]
        index = {"docs": docs, "answers": kb_answers(dataset)}
    return {lang: AnswerTrie.from_index(index, tok, lang) for lang in langs}


def _rerank_setting(index: dict | None, rerank: dict | None, prior: dict, prompt_cfg: PromptConfig, reranker) -> dict:
    """The {"k", "weight", "retriever_weight", "kind"} of open_book_reranked (see evaluate_model)."""
    if reranker is None:
        raise ValueError("open_book_reranked needs a reranker: train a head (python -m brasa.rerank --probe RUN, or "
                         "brasa.train --rerank-weight) and pass reranker=rerank.Reranker(...)")
    section = (index or {}).get("rerank")
    if not section and not rerank:
        raise ValueError("open_book_reranked needs a reranker setting: the retrieval index has no rerank section, "
                         "so pass rerank={k, weight, retriever_weight, kind} (evaluate --tune-rerank chooses them)")
    stored = {"k": section["k"], **section["decoding"]} if section else {}
    setting = {"k": prompt_cfg.max_facts, "weight": 0.0, "retriever_weight": prior["weight"], "kind": prior["kind"],
               **stored, **{key: v for key, v in (rerank or {}).items() if v is not None}}
    if setting["kind"] not in PRIOR_KINDS:
        raise ValueError(f"unknown prior kind {setting['kind']!r}; choose from {PRIOR_KINDS}")
    return {key: setting[key] for key in RERANK_KEYS}


def evaluate_model(model: GPT, tok: BPETokenizer, dataset: Dataset, retriever, device: torch.device | str,
                   prompt_cfg: PromptConfig | None = None, splits=("train", "val", "test"),
                   modes=MODES, seen_sample: int = 300, seed: int = 0, max_new_tokens: int | None = None,
                   beam: int = 1, constrain_lang: str = "any", prior: dict | None = None, reranker=None,
                   rerank: dict | None = None) -> tuple[dict, list[dict]]:
    """Returns (results[mode][split] -> report, scored rows).

    modes: "open_book" / "closed_book" decode freely; with the suffix "_constrained" the answer is
    restricted to the curated sentences (beam: 1 = greedy). constrain_lang: "any" lets the model choose
    between the Portuguese and the English sentences, as the browser does when it is not told the language;
    "question" only allows the sentences in the language of the question.
    prior: {"kind", "weight", "fixed"} of open_book_ranked: the retriever's ranking as a prior on the retrieved
    facts (constrain.ranking_priors) and the prior of the fixed answers; default: the one stored in the
    retrieval index ("answers" -> "prior"), else none.
    reranker / rerank: open_book_reranked. reranker is a rerank.Reranker (scores with the quantised head);
    rerank = {"k", "weight", "retriever_weight", "kind"} is how its scores are fused (constrain.rerank_select):
    k retrieved facts are scored, the best prompt_cfg.max_facts by fused score are shown. What `rerank` leaves
    out comes from the retrieval index's "rerank" section (k, weight, retriever_weight, kind), then, for
    retriever_weight and kind, from `prior`, and for weight 0 and k = max_facts. Without `rerank` and without
    that section the mode raises: there is nothing to say how much the head counts."""
    prompt_cfg = prompt_cfg or PromptConfig()
    max_new = max_new_tokens or prompt_cfg.answer_reserve
    refusals = sorted({r.a for r in dataset.qa if r.kind == "oos"})
    matcher = FactMatcher(dataset)
    tries = answer_tries(dataset, tok, retriever) if any(m.endswith("_constrained") for m in modes) else {}
    results: dict = {}
    all_rows: list[dict] = []
    index = getattr(retriever, "index", None)
    prior = {**DEFAULT_PRIOR, **(((index or {}).get("answers") or {}).get("prior") or {}), **(prior or {})}
    if "open_book_reranked" in modes:
        rerank = _rerank_setting(index, rerank, prior, prompt_cfg, reranker)
    for mode in modes:
        if mode not in MODES + EXTRA_MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES + EXTRA_MODES}")
        book = "closed_book" if mode.startswith("closed_book") else "open_book"
        if book == "open_book" and retriever is None:
            raise ValueError(f"mode {mode!r} needs a retriever")
        constrained = mode.endswith("_constrained")
        results[mode] = {}
        for split in splits:
            records = dataset.split(split)
            if split == "train" and len(records) > seen_sample:
                records = random.Random(seed).sample(records, seen_sample)
            if not records:
                continue
            prompts, contexts, retrieved, first, ranked = [], [], [], [], []
            candidates, cand_scores, fused = [], [], []
            if mode == "open_book_reranked":
                found = [retriever.search(rec.q, max(rerank["k"], prompt_cfg.max_facts)) for rec in records]
                all_scores = reranker.score_many([(rec.q, h[: rerank["k"]])
                                                  for rec, h in zip(records, found, strict=True)])
            for i, rec in enumerate(records):
                if mode == "open_book_reranked":
                    hits, priors = rerank_select(found[i], all_scores[i], max_facts=prompt_cfg.max_facts, **rerank)
                    candidates.append([h.id for h in found[i][: rerank["k"]]])
                    cand_scores.append(all_scores[i])
                    fused.append(priors)
                else:
                    hits = retriever.search(rec.q, prompt_cfg.max_facts) if book == "open_book" else []
                ids, used = build_prompt(tok, rec.q, [h.text for h in hits], model.cfg.block_size, prompt_cfg)
                prompts.append(ids)
                contexts.append([h.text for h in hits[:used]])
                retrieved.append([h.id for h in hits[:used]] if book == "open_book" else None)
                first.append(hits[0].text if hits else "")
                ranked.append(hits[:used])
            if mode == "first_hit":
                preds = first
            elif mode in ("open_book_retrieved", "open_book_ranked", "open_book_reranked"):
                if not (index and "answers" in index):
                    raise ValueError(f"{mode} needs a retrieval index that carries the fixed answers")
                use_prior = mode != "open_book_retrieved"
                per_prompt = [AnswerTrie.from_index(
                    index, tok, rec.lang if constrain_lang == "question" else None, only={h.id for h in hits},
                    priors=(({h.id: fused[i][h.id] for h in hits if h.id in fused[i]} if mode == "open_book_reranked"
                             else ranking_priors(hits, prior["weight"], prior["kind"])) if use_prior else None),
                    fixed_prior=prior["fixed"] if use_prior else 0.0)
                    for i, (rec, hits) in enumerate(zip(records, ranked, strict=True))]
                preds = constrained_answers(model, tok, prompts, per_prompt, max_new, device, 1 if use_prior else beam)
            elif constrained:
                per_prompt = [tries[rec.lang if constrain_lang == "question" else None] for rec in records]
                preds = constrained_answers(model, tok, prompts, per_prompt, max_new, device, beam)
            else:
                preds = generate_answers(model, tok, prompts, max_new, device)
            rows = [score_record(rec, p, c, refusals, dataset, r, matcher,
                                 candidates[i] if candidates else None, cand_scores[i] if candidates else None)
                    for i, (rec, p, c, r) in enumerate(zip(records, preds, contexts, retrieved, strict=True))]
            if candidates:  # how often the context shows the other language's version of a fact
                for row, hits in zip(rows, ranked, strict=True):
                    row["shown_other_lang"] = round(sum(h.lang != row["lang"] for h in hits) / max(1, len(hits)), 4)
            for row in rows:
                row["mode"] = mode
            results[mode][split] = report(rows)
            all_rows += rows
    return results, all_rows


PRIOR_WEIGHTS = {"score": (0.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0), "rank": (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)}
PRIOR_TOLERANCE = 0.005  # exact match: half a point


def tune_prior(model: GPT, tok: BPETokenizer, dataset: Dataset, retriever, device, prompt_cfg: PromptConfig,
               kind: str = "score", weights=None, fixed: float = 0.0, split: str = "val",
               tolerance: float = PRIOR_TOLERANCE) -> dict:
    """Choose how much the retriever's ranking weighs in open_book_ranked, on the VALIDATION questions.

    Every weight is evaluated (exact match over all question kinds) and the SMALLEST weight within
    `tolerance` of the best exact match is kept: the weakest prior that does the job, so that the model
    keeps deciding wherever the retriever is unsure. Returns {"prior": {"kind", "weight", "fixed"}, "split",
    "tolerance", "sweep": [{"weight", "em", "em_facts", "em_fixed", "refusal_precision", "refusal_recall"}]}."""
    weights = PRIOR_WEIGHTS[kind] if weights is None else weights
    sweep = []
    for weight in weights:
        results, _ = evaluate_model(model, tok, dataset, retriever, device, prompt_cfg, splits=(split,),
                                    modes=("open_book_ranked",),
                                    prior={"kind": kind, "weight": weight, "fixed": fixed})
        rep = results["open_book_ranked"][split]

        def em(kinds, rep=rep):
            groups = [v for k, v in rep["by_kind"].items() if k in kinds]
            return _ratio(sum(v["em"] * v["n"] for v in groups), sum(v["n"] for v in groups))

        sweep.append({"weight": weight, "em": rep["overall"]["em"], "em_facts": em(("single", "multi", "meta")),
                      "em_fixed": em(("chitchat", "oos")), "refusal_precision": rep["overall"]["refusal_precision"],
                      "refusal_recall": rep["overall"]["refusal_recall"]})
    best = max(row["em"] for row in sweep)
    chosen = min((row for row in sweep if row["em"] >= best - tolerance), key=lambda row: row["weight"])
    return {"prior": {"kind": kind, "weight": chosen["weight"], "fixed": fixed}, "split": split,
            "tolerance": tolerance, "sweep": sweep}


PRIOR_FIELDS = ("kind", "weight", "fixed")


def merge_tuned_prior(decoding: dict | None, tuned: dict, checkpoint: str, retriever_info: dict) -> dict:
    """run.json "decoding" after --tune-prior: the old entries are kept (a `rerank` setting chosen by
    --tune-rerank above all), the prior, its sweep, the checkpoint and the retriever are replaced.

    The rerank setting's retriever_weight was swept around the prior in force when it was tuned
    (rerank["tuned_with_prior"]). If the new prior differs, or the setting does not say, it is marked
    "stale" (with the reason) and export refuses it until --tune-rerank is run again; if the prior is unchanged
    the setting is left as it is."""
    merged = {**(decoding or {}), **tuned, "checkpoint": checkpoint, "retriever": retriever_info}
    rerank = merged.get("rerank")
    if rerank:
        before = rerank.get("tuned_with_prior")
        now = {key: tuned["prior"][key] for key in PRIOR_FIELDS}
        rerank = {k: v for k, v in rerank.items() if k not in ("stale", "stale_reason")}
        if before != now:
            rerank["stale"] = True
            rerank["stale_reason"] = (f"decoding.rerank was tuned with prior {json.dumps(before)} and --tune-prior "
                                      f"changed it to {json.dumps(now)}: re-run evaluate --tune-rerank")
        merged["rerank"] = rerank
    return merged


RERANK_KS = (4, 8)
RERANK_WEIGHTS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
RERANK_FINALISTS = 3


def tune_rerank(model: GPT, tok: BPETokenizer, dataset: Dataset, retriever, reranker, device,
                prompt_cfg: PromptConfig, prior: dict | None = None, ks=RERANK_KS, weights=RERANK_WEIGHTS,
                finalists: int = RERANK_FINALISTS, tolerance: float = PRIOR_TOLERANCE, batch: int = 256) -> dict:
    """Choose how the head's scores are fused (open_book_reranked), on the VALIDATION questions only.

    Stage 1 (no decoding): every point of the grid k x weight x retriever_weight, where retriever_weight is the
    run's own prior weight (`prior`) and 0, is scored by how often the fused first fact is the gold fact of a
    single-fact question (the "proxy"). Stage 2: the `finalists` best points of stage 1 (ties go to the smaller
    k, then the smaller weight) and the plain ranked path (weight 0, k = max_facts, the run's retriever_weight)
    are decoded in open_book_reranked; the point with the SMALLEST head weight within `tolerance` of the best
    exact match is kept (then the smaller k: a browser pays for every candidate it scores), the weakest use of
    the head that does the job. Returns {"rerank": {"k", "weight", "retriever_weight", "kind"}, "split": "val",
    "tolerance", "proxy_sweep": [{k, weight, retriever_weight, top1, n}], "sweep": [{k, weight,
    retriever_weight, em, em_facts, em_fixed, refusal_precision, refusal_recall, candidates_hit}]}."""
    split = "val"
    prior = {**DEFAULT_PRIOR, **(prior or {})}
    max_facts = prompt_cfg.max_facts
    records = [r for r in dataset.split(split) if len(r.facts) == 1]
    if not records:
        raise ValueError("there are no single-fact validation questions to tune on")
    if hasattr(retriever, "encode_queries"):
        retriever.encode_queries([r.q for r in records])
    top = max(max(ks), max_facts)
    found = [retriever.search(r.q, top) for r in records]
    scores: list[list[float]] = []
    for i in range(0, len(records), batch):
        scores += reranker.score_many([(r.q, h[: max(ks)]) for r, h in zip(records[i : i + batch], found[i : i + batch],
                                                                          strict=True)])
    ret_weights = sorted({0.0, float(prior["weight"])})
    proxy = []
    for k in ks:
        for weight in weights:
            for rw in ret_weights:
                right = 0
                for r, hits, s in zip(records, found, scores, strict=True):
                    shown, _ = rerank_select(hits, s[:k], k=k, weight=weight, retriever_weight=rw, kind=prior["kind"],
                                             max_facts=max_facts)
                    right += bool(shown) and shown[0].id == r.facts[0]
                proxy.append({"k": k, "weight": weight, "retriever_weight": rw, "top1": _ratio(right, len(records)),
                              "n": len(records)})
    def order(row: dict) -> tuple:
        return (-row["top1"], row["k"], row["weight"], row["retriever_weight"])

    points = [{k: row[k] for k in ("k", "weight", "retriever_weight")} for row in sorted(proxy, key=order)[:finalists]]
    plain = {"k": max_facts, "weight": 0.0, "retriever_weight": float(prior["weight"])}
    if plain not in points:
        points.append(plain)
    sweep = []
    for point in points:
        results, _ = evaluate_model(model, tok, dataset, retriever, device, prompt_cfg, splits=(split,),
                                    modes=("open_book_reranked",), prior=prior, reranker=reranker,
                                    rerank={**point, "kind": prior["kind"]})
        rep = results["open_book_reranked"][split]

        def em(kinds, rep=rep):
            groups = [v for k, v in rep["by_kind"].items() if k in kinds]
            return _ratio(sum(v["em"] * v["n"] for v in groups), sum(v["n"] for v in groups))

        sweep.append({**point, "em": rep["overall"]["em"], "em_facts": em(("single", "multi", "meta")),
                      "em_fixed": em(("chitchat", "oos")), "refusal_precision": rep["overall"]["refusal_precision"],
                      "refusal_recall": rep["overall"]["refusal_recall"],
                      "candidates_hit": rep["overall"].get("candidates_hit")})
    best = max(row["em"] for row in sweep)
    chosen = min((row for row in sweep if row["em"] >= best - tolerance),
                 key=lambda row: (row["weight"], row["k"], row["retriever_weight"]))
    return {"rerank": {"k": chosen["k"], "weight": chosen["weight"], "retriever_weight": chosen["retriever_weight"],
                       "kind": prior["kind"]},
            "split": split, "tolerance": tolerance, "proxy_sweep": proxy, "sweep": sweep}


def headline(results: dict) -> dict:
    """The few numbers worth printing: seen vs held-out, per mode."""
    out: dict = {}
    for mode, per_split in results.items():
        out[mode] = {}
        for split, rep in per_split.items():
            o = rep["overall"]
            inscope = [v for k, v in rep["by_kind"].items() if k != "oos"]
            n_in = sum(v["n"] for v in inscope)
            out[mode]["seen" if split == "train" else split] = {
                "n": o["n"], "em": o["em"], "f1": o["f1"],
                "in_scope_em": _ratio(sum(v["em"] * v["n"] for v in inscope), n_in),
                "in_scope_f1": _ratio(sum(v["f1"] * v["n"] for v in inscope), n_in),
                "key_span_recall": o["key_span_recall"],
                "refusal_precision": o["refusal_precision"], "refusal_recall": o["refusal_recall"],
                "language_consistency": o["language_consistency"],
                "unsupported_number_rate": o["unsupported_number_rate"],
                "verbatim_rate": o["verbatim_rate"], "right_topic_rate": o["right_topic_rate"],
                **({k: o[k] for k in ("retrieval_hit", *(f"gold_in_top{k}" for k in TOP_KS)) if k in o}),
                **({k: o[k] for k in RERANK_METRICS if k in o}),
                **({f"em_when_{k}": v["em"] for k, v in rep["by_retrieval"].items()} if "by_retrieval" in rep else {}),
            }
    return out


# --------------------------------------------------------------------------------------- model card
def update_model_card(path: str | Path, sections: dict) -> dict:
    """Merge sections into the JSON model card (created when missing). Nested dicts are merged."""

    def merge(a: dict, b: dict) -> dict:
        for k, v in b.items():
            a[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return a

    path = Path(path)
    card = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"schema_version": 1}
    merge(card, sections)
    card["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    path.write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return card


def card_sections_from_run(run_dir: Path) -> dict:
    """Model, tokenizer, training and data sections of the card, taken from <run>/run.json."""
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    tc = run["train_config"]
    return {
        "name": run["preset"],
        "model": run["model"],
        "tokenizer": {"type": "byte-level BPE", **run["tokenizer"]},
        "training": {
            "steps": run["steps"], "batch_tokens": tc["batch_tokens"], "lr": run["lr"], "warmup": tc["warmup"],
            "min_lr_ratio": tc["min_lr_ratio"], "weight_decay": tc["weight_decay"], "dropout": tc["dropout"],
            "grad_clip": tc["grad_clip"], "betas": [tc["beta1"], tc["beta2"]], "seed": tc["seed"],
            "device": run["device"], "compile": run["compile"], "amp": run["amp"], "torch": run["torch"],
            "train_seconds": run["train_seconds"], "tokens_per_second": run["tokens_per_second"],
            "tokens_seen": run["tokens_seen"], "epochs_equivalent": run["epochs_equivalent"],
            "best_val_loss": run["best_val_loss"], "final_val": run["final_val"], "data_config": tc["data"],
            "index": tc.get("index"), "label_smoothing": tc.get("label_smoothing"),
            # what the run started from (a brasa.pretrain run, still from scratch) and how it ranks facts
            "init_from": run.get("init_from"), "contexts_from": run.get("contexts_from"),
            "retrieval_weight": tc.get("retrieval_weight"), "retrieval": _retrieval_summary(run.get("retrieval")),
            "distillation": run.get("distillation"), "rerank": _rerank_summary(_shipped_rerank_entry(run),
                                                                  shipped=bool((run.get("decoding") or {}).get("rerank"))),
        },
        "data": {**run["data"], "training_examples": run["examples"]},
    }


def _shipped_rerank_entry(run: dict) -> dict | None:
    """run.json's record of the head the tuned setting uses: "rerank_probe" when --tune-rerank was run with a
    forced probe next to a joint head, else "rerank"."""
    head = ((run.get("decoding") or {}).get("rerank") or {}).get("head") or {}
    if head.get("source") == "probe" and run.get("rerank_probe"):
        return run["rerank_probe"]
    return run.get("rerank")


def _retrieval_summary(info: dict | None) -> dict | None:
    """The learned ranking of a --retrieval-weight run: how it is fused and what it finds on held-out questions."""
    if not info:
        return None
    out = {k: info.get(k) for k in ("pooling", "temperature", "weight")}
    out["recall"] = {"lexical": info.get("lexical"), "dense": info.get("dense"),
                     "fused": (info.get("fused") or {}).get(str(info.get("weight")))}
    return out


def _rerank_summary(info: dict | None, shipped: bool = True) -> dict | None:
    """The re-ranking head of a run as the card discloses it (run.json "rerank": a joint run's summary or the
    probe's). `shipped` is False when no decoding setting uses the head, so the export leaves it out. The teacher,
    when negatives came from one, is never shipped."""
    if not info:
        return None
    cfg = info.get("config") or {}
    lq, lf = cfg.get("max_question_tokens"), cfg.get("max_fact_tokens")
    return {
        "mode": info.get("mode"), "weight": info.get("weight"), "k_train": cfg.get("k_train"),
        "negatives": cfg.get("negatives"), "folds": cfg.get("folds"), "fold_top": cfg.get("fold_top"),
        "null": cfg.get("null"), "pooling": cfg.get("pooling"), "batch": cfg.get("batch"),
        "sequence": (f"[BOS] <|q|> question (at most {lq} tokens) <|sep|> fact text (at most {lf} tokens) <|sep|>"
                     if cfg else None),
        "steps": info.get("steps"), "lr": info.get("lr"), "final_loss": info.get("final_loss"),
        "retriever": info.get("retriever"), "prep_seconds": info.get("prep_seconds"), "val": info.get("val"),
        "teacher": ({**info["teacher"], "shipped": False} if info.get("teacher") else None),
        "shipped": shipped,
    }


def _rerank_card_setting(setting: dict, stored: dict | None) -> dict:
    """decoding -> rerank of the card: the setting open_book_reranked ran with, and how it was chosen. The
    validation sweeps are copied only when the setting is the one --tune-rerank chose; every key is always
    present, so that merging into an older card cannot leave the sweeps of another setting behind."""
    stored = stored or {}
    if stored and all(stored.get(key) == setting[key] for key in RERANK_KEYS):
        return {**setting, **{key: stored.get(key) for key in ("chosen_on", "tolerance", "proxy_sweep", "sweep")}}
    return {**setting, **dict.fromkeys(("chosen_on", "tolerance", "proxy_sweep", "sweep"))}


def load_run(run_dir: str | Path, checkpoint: str = "last", device: str | torch.device = "cpu"):
    """(model, tokenizer, retriever, run.json) of a run directory."""
    from .train import load_weights

    run_dir = Path(run_dir)
    model, _ = load_weights(run_dir / f"ckpt_{checkpoint}.pt", device)
    tok = BPETokenizer.load(run_dir / "tokenizer.json")
    retriever = Bm25Retriever.load(run_dir / "retrieval.json")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return model, tok, retriever, run


def load_reranker(run_dir: str | Path, checkpoint: str, model: GPT, tok: BPETokenizer, retriever, device,
                  source: str = "auto"):
    """The rerank.Reranker of a run, scoring with the head QUANTISED as it is shipped: the head of the checkpoint
    (a joint run) or <run>/rerank_head.pt (the probe), as `source` says ("auto": the joint head first); failing
    both, the "rerank" section of the retrieval index."""
    from .rerank import RerankConfig, Reranker, load_rerank_head_info

    loaded = load_rerank_head_info(run_dir, checkpoint, source)
    if loaded is not None:
        head, saved = loaded["head"], loaded["config"]
        fields = RerankConfig.__dataclass_fields__
        return Reranker.from_head(model, tok, head, RerankConfig(**{k: v for k, v in saved.items() if k in fields}),
                                  device=device)
    section = (getattr(retriever, "index", None) or {}).get("rerank")
    if section:
        from .retrieval import decode_rerank

        return Reranker(model, tok, decode_rerank(section), device)
    raise ValueError(f"{run_dir} has no re-ranking head: open_book_reranked and --tune-rerank need "
                     f"{Path(run_dir) / 'rerank_head.pt'} (python -m brasa.rerank --probe {run_dir}) or a checkpoint "
                     "trained with --rerank-weight")


def main(argv=None) -> None:
    from .train import pick_device

    ap = argparse.ArgumentParser(description="Generate answers with a trained run and score them.")
    ap.add_argument("--run", required=True, help="run directory written by brasa.train")
    ap.add_argument("--data-dir", help="defaults to the data directory the run was trained on")
    ap.add_argument("--checkpoint", default="last", choices=["last", "best"])
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--modes", default=",".join(MODES),
                    help="open_book, closed_book (free decoding), the same with the suffix _constrained, "
                         "open_book_retrieved (only the retrieved facts may be written), open_book_ranked (the same "
                         "with the retriever's ranking as a prior), open_book_reranked (the same, with the facts "
                         "re-ordered by the run's re-ranking head; needs rerank_head.pt or a joint run) and first_hit "
                         "(no model)")
    ap.add_argument("--prior", choices=PRIOR_KINDS, help="open_book_ranked: prior from the rank or from the scores")
    ap.add_argument("--prior-weight", type=float,
                    help="open_book_ranked: nats a fact loses per rank (rank) or at score 0 (score); default: the "
                         "value chosen for the run (run.json 'decoding'), else 0 = no prior")
    ap.add_argument("--fixed-prior", type=float, help="open_book_ranked: prior of the fixed answers, in nats")
    ap.add_argument("--tune-prior", action="store_true",
                    help="choose --prior-weight on the validation questions (the smallest weight within half a point "
                         "of the best exact match), record it in run.json as the run's decoding prior, and exit")
    ap.add_argument("--rerank-k", type=int, help="open_book_reranked: retrieved facts the head scores; default: the "
                    "value chosen for the run (run.json 'decoding' -> 'rerank'), else the facts shown")
    ap.add_argument("--rerank-weight", type=float,
                    help="open_book_reranked: nats per unit of head score above the best candidate's; 0 = the "
                         "retriever's order (default: the value chosen for the run)")
    ap.add_argument("--rerank-retriever-weight", type=float,
                    help="open_book_reranked: the retriever prior kept next to the head's score (default: the value "
                         "chosen for the run, else the run's --prior-weight)")
    ap.add_argument("--tune-rerank", action="store_true",
                    help="choose --rerank-k/-weight/-retriever-weight on the validation questions (see tune_rerank), "
                         "record them in run.json as decoding -> rerank, and exit")
    ap.add_argument("--rerank-head", choices=["auto", "joint", "probe"],
                    help="which re-ranking head open_book_reranked and --tune-rerank use: joint (the checkpoint's), "
                         "probe (<run>/rerank_head.pt) or auto (the joint head first); default: the source recorded "
                         "with the run's tuned setting, else auto")
    ap.add_argument("--beam", type=int, default=1, help="constrained modes: 1 = greedy, more = beam search")
    ap.add_argument("--constrain-lang", default="any", choices=["any", "question"],
                    help="constrained modes: sentences of both languages, or only of the question's language")
    ap.add_argument("--index", choices=LAYOUTS,
                    help="rebuild the BM25 index from the data with this layout instead of using the run's own")
    ap.add_argument("--retriever", default="auto", choices=["auto", "lexical"],
                    help="auto: BM25 fused with the run's own learned ranking when it was trained with "
                         "--retrieval-weight; lexical: BM25 alone")
    ap.add_argument("--encoder", help="a brasa.encoder run whose ranking is fused with BM25 (instead of the run's own)")
    ap.add_argument("--tag", help="write eval-<tag>.json and predictions-<tag>.jsonl and leave the model card alone")
    ap.add_argument("--seen-sample", type=int, default=300, help="training questions sampled as the 'seen' set")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-card", help="model card to update (default: <run>/model-card.json)")
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    device = pick_device(args.device)
    model, tok, retriever, run = load_run(run_dir, args.checkpoint, device)
    dataset = load_dataset(args.data_dir or run["train_config"]["data_dir"])
    prompt_cfg = PromptConfig(**run["train_config"]["data"]["prompt"])
    if args.index:
        retriever = Bm25Retriever.from_dataset(dataset, layout=args.index)
    retriever, retriever_info = retriever_for(run, retriever, model, tok, device, args.retriever, args.encoder)
    prior = {**DEFAULT_PRIOR, **((run.get("decoding") or {}).get("prior") or {})}
    for key, value in (("kind", args.prior), ("weight", args.prior_weight), ("fixed", args.fixed_prior)):
        if value is not None:
            prior[key] = value
    modes = args.modes.split(",")
    reranker, rerank = None, None
    if args.tune_rerank or "open_book_reranked" in modes:
        stored = ((run.get("decoding") or {}).get("rerank") or {})
        head_source = args.rerank_head or (stored.get("head") or {}).get("source") or "auto"
        reranker = load_reranker(run_dir, args.checkpoint, model, tok, retriever, device, head_source)
        from .rerank import load_rerank_head_info

        found = load_rerank_head_info(run_dir, args.checkpoint, head_source)
        head_info = {"source": found["source"], "sha256": found["sha256"]} if found else None
        flags = {"k": args.rerank_k, "weight": args.rerank_weight, "retriever_weight": args.rerank_retriever_weight,
                 "kind": args.prior}
        rerank = {**{key: stored[key] for key in RERANK_KEYS if key in stored},
                  **{key: v for key, v in flags.items() if v is not None}} or None
    if args.tune_rerank:
        tuned = tune_rerank(model, tok, dataset, retriever, reranker, device, prompt_cfg, prior)
        decoding = run.setdefault("decoding", {})
        # what the setting was tuned WITH: the retriever weight was swept around this prior, and the fusion is
        # the one of this head; export refuses a head, checkpoint or prior that differs (export.load_rerank_export)
        decoding["rerank"] = {**tuned["rerank"], "chosen_on": tuned["split"], "tolerance": tuned["tolerance"],
                              "proxy_sweep": tuned["proxy_sweep"], "sweep": tuned["sweep"],
                              "checkpoint": args.checkpoint, "head": head_info,
                              "tuned_with_prior": {key: prior[key] for key in PRIOR_FIELDS}}
        (run_dir / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
        for row in tuned["sweep"]:
            print(json.dumps(row))
        print(f"rerank setting chosen on {tuned['split']}: {json.dumps(tuned['rerank'])} -> {run_dir / 'run.json'}")
        return
    if args.tune_prior:
        tuned = tune_prior(model, tok, dataset, retriever, device, prompt_cfg, kind=prior["kind"], fixed=prior["fixed"])
        run["decoding"] = merge_tuned_prior(run.get("decoding"), tuned, args.checkpoint, retriever_info)
        if (run["decoding"].get("rerank") or {}).get("stale"):
            print(f"warning: {run['decoding']['rerank']['stale_reason']}")
        (run_dir / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
        for row in tuned["sweep"]:
            print(json.dumps(row))
        print(f"decoding prior chosen on {tuned['split']}: {json.dumps(tuned['prior'])} -> {run_dir / 'run.json'}")
        return
    t0 = time.time()
    results, rows = evaluate_model(model, tok, dataset, retriever, device, prompt_cfg,
                                   splits=args.splits.split(","), modes=modes,
                                   seen_sample=args.seen_sample, seed=run["train_config"]["seed"],
                                   beam=args.beam, constrain_lang=args.constrain_lang, prior=prior,
                                   reranker=reranker, rerank=rerank)
    seconds = round(time.time() - t0, 1)
    suffix = f"-{args.tag}" if args.tag else ""
    eval_path = run_dir / f"eval{suffix}.json"
    eval_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(run_dir / f"predictions{suffix}.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(headline(results), indent=1))
    if args.tag:
        print(f"evaluated {len(rows)} answers in {seconds}s -> {eval_path} "
              f"(retriever: {json.dumps(retriever_info)}, prior: {json.dumps(prior)}"
              f"{', rerank: ' + json.dumps(rerank) if reranker else ''})")
        return
    card = args.model_card or run_dir / "model-card.json"
    decoding = {"constrained_beam": args.beam, "constrained_language": args.constrain_lang,
                "retriever": retriever_info, "prior": prior,
                **({"rerank": _rerank_card_setting(
                    _rerank_setting(getattr(retriever, "index", None), rerank, prior, prompt_cfg, reranker),
                    (run.get("decoding") or {}).get("rerank"))} if "open_book_reranked" in modes else {})}
    update_model_card(card, {**card_sections_from_run(run_dir),
                             "evaluation": {"float32": {"checkpoint": args.checkpoint, "seconds": seconds,
                                                        "decoding": decoding,
                                                        "headline": headline(results), "full": results}}})
    print(f"evaluated {len(rows)} answers in {seconds}s -> {eval_path}, {card}")


if __name__ == "__main__":
    main()
