"""A learned re-ranking head: a cross-encoder score from the SAME network, for the facts the retriever found.

The retriever (BM25, alone or fused with the network read as a dual encoder) ranks facts by how much they
look like the question. A cross-encoder reads the two together, so it can tell apart what a bag of features
cannot: "where does she work" and "where did she study" against two facts of the same topic. Here it is one
more read of the network that is already shipped, not another network:

    sequence   <|bos|><|q|> question <|sep|> fact <|sep|>
    h          encoder.pool(model.hidden(sequence), "last"): the unit vector of the last position
    score      s(question, fact) = w . h + b                    (RerankHead: a zero-initialised Linear(d, 1))

The question comes first so that the K candidates of a question share the prefix `[BOS, Q, question, SEP]`,
which the browser runs once and then rewinds to. The pattern `<|q|> ... <|sep|>` never occurs in the language
model's data, so the head's gradient does not fight the model at `<|a|>`.

Objective, per (question, gold fact) row: a listwise softmax cross-entropy over [gold, negatives, null]. The
null logit is a constant 0 column, so b and the scale of w mean something (s > 0 reads as "answerable"); the
rows of chit-chat and out-of-scope questions have no fact and target the null column. Other gold facts of a
multi-fact question are masked out, never negatives. Negatives (candidate_pools, make_rerank_batch) are what a
NEW phrasing of the question would be confused with: the cross-fitted BM25 top facts (an index built without
the question's fold, data.fold_retrievers), siblings of the same topic, and optionally the top facts of a
teacher (distill.Teacher; never shipped). Everything is a pure function of (seed, step).

Shipping: the head goes into retrieval.json "rerank" (retrieval.pack_rerank): w as int16 plus one scale, and
b. Reranker scores with that QUANTISED head, which is what the browser computes, and constrain.rerank_select
fuses the scores into the ranking. This module only reads encoder.py and distill.py; it never edits them.

    uv run python -m brasa.rerank --probe runs/x2-12m-kw       # freeze the network, train only the head
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .config import BOS, PAD, SEP, Q
from .data import Dataset, add_noise, fold_of, fold_retrievers
from .retrieval import Bm25Retriever, Hit, decode_rerank, pack_rerank, rerank_score
from .tokenizer import BPETokenizer

_MASKED = -1e9  # finite on purpose: -inf times a zero probability is nan, in the value and in the gradient
SOURCES = ("folds", "siblings", "teacher")
DEFAULT_DECODING = {"weight": 0.0, "retriever_weight": 0.0, "kind": "score"}  # a head that is not tuned yet


def _encoder():
    """encoder.py builds on train.py, which may import this module: imported where it is used."""
    from . import encoder

    return encoder


@dataclass
class RerankConfig:
    k_train: int = 8  # candidates per row: the gold fact and k_train - 1 negatives (plus the null column)
    batch: int = 16  # (question, gold fact) rows per step
    folds: int = 5  # cross-fitting folds of the BM25 negatives
    fold_top: int = 12  # how many of a fold index's best wrong facts are candidates for a question
    negatives: str = "folds:4,siblings:2,teacher:1"  # how many negatives come from each source
    null: bool = True  # the null column, and the rows of questions without facts
    pooling: str = "last"
    max_question_tokens: int = 64
    max_fact_tokens: int = 96
    noise_prob: float = 0.3  # share of the questions that get surface noise (case, accents, typos)
    seed: int = 0
    eval_n: int = 400  # validation questions of rerank_val_report


# --------------------------------------------------------------------------------------- sequences
def rerank_prefix(tok: BPETokenizer, question: str, cfg: RerankConfig) -> list[int]:
    """[BOS, Q, question (at most max_question_tokens), SEP]: shared by every candidate of a question."""
    s = tok.special_ids
    return [s[BOS], s[Q], *tok.encode(question)[: cfg.max_question_tokens], s[SEP]]


def rerank_suffix(tok: BPETokenizer, text: str, cfg: RerankConfig) -> list[int]:
    """[fact (at most max_fact_tokens), SEP]."""
    return [*tok.encode(text)[: cfg.max_fact_tokens], tok.special_ids[SEP]]


def rerank_ids(tok: BPETokenizer, question: str, text: str, cfg: RerankConfig) -> list[int]:
    return rerank_prefix(tok, question, cfg) + rerank_suffix(tok, text, cfg)


# --------------------------------------------------------------------------------------- head and loss
class RerankHead(nn.Module):
    """s = w . h + b on the pooled unit vector h. Zero-initialised: every candidate starts at the null logit."""

    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    @property
    def weight(self) -> torch.Tensor:
        return self.linear.weight.view(-1)

    @property
    def bias(self) -> torch.Tensor:
        return self.linear.bias.view(())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h.float()).squeeze(-1)


def rerank_loss(scores: torch.Tensor, positive: torch.Tensor, mask: torch.Tensor, null: bool = True) -> torch.Tensor:
    """Listwise softmax cross-entropy, averaged over the rows.

    scores (B, M): the head's score of every candidate; positive (B,): the column of each row's gold fact, or
    M (the null column) for a row without a fact; mask (B, M) bool: True where a column is not a candidate
    (padding, another gold fact of the row). With `null`, a constant 0 column is appended, so the scores are
    read against "this is not answerable" and the bias means something."""
    logits = scores.float().masked_fill(mask.to(scores.device), _MASKED)
    if null:
        logits = torch.cat([logits, torch.zeros_like(logits[:, :1])], dim=1)
    elif bool((positive >= logits.size(1)).any()):
        raise ValueError("a row without a fact needs the null column (null=True)")
    return F.cross_entropy(logits, positive.to(scores.device))


def score_matrix(flat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(N,) scores of the real candidates, row by row -> (B, M) with 0 where mask is True (differentiable)."""
    return torch.zeros(mask.shape, dtype=flat.dtype, device=flat.device).masked_scatter(~mask.to(flat.device), flat)


def batch_loss(model, head: RerankHead, batch, pad: int, device, pooling: str = "last", null: bool = True,
               frozen: bool = False) -> torch.Tensor:
    """The rerank loss of a make_rerank_batch batch. frozen: the network is a fixed feature extractor."""
    sequences, positive, mask, _ = batch
    with torch.set_grad_enabled(not frozen and torch.is_grad_enabled()):
        h = _encoder().embed(model, sequences, pad, device, pooling)
    return rerank_loss(score_matrix(head(h), mask), positive, mask, null)


# --------------------------------------------------------------------------------------- negatives
def negative_quotas(spec: str) -> list[tuple[str, int]]:
    """'folds:4,siblings:2,teacher:1' -> [("folds", 4), ("siblings", 2), ("teacher", 1)]."""
    out = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, n = part.partition(":")
        if name not in SOURCES or not n.isdigit():
            raise ValueError(f"bad negatives entry {part!r}; expected name:count with name in {SOURCES}")
        out.append((name, int(n)))
    return out


def rerank_rows(dataset: Dataset) -> list[tuple[str, str | None, tuple[str, ...], str]]:
    """(question, gold fact id or None, all gold ids, language): one row per (training question, gold fact)
    (encoder.training_pairs) plus one row per training question without facts (chit-chat, out of scope)."""
    rows: list = list(_encoder().training_pairs(dataset))
    rows += [(r.q, None, (), r.lang) for r in dataset.split("train") if not r.facts]
    return rows


def candidate_pools(dataset: Dataset, cfg: RerankConfig, layout: str, teacher=None,
                    retrievers: Sequence | None = None) -> dict[tuple[str, str], dict[str, list[str]]]:
    """{(question, lang): {"folds": [...], "siblings": [...], "teacher": [...]}} for every training question.

    "folds": the best wrong facts of the BM25 index that never saw the question (index number fold_of(id, n),
    built without that fold's training questions), cfg.fold_top of them, best first: as hard as for a new
    phrasing. "siblings": the other facts of the gold facts' topics. "teacher": the teacher's best facts that
    are not gold (empty without a teacher). Gold facts are in none of them. A training question without facts
    gets the plain top fold_top of its fold's index. retrievers: prebuilt fold indices (train.py reuses its own)."""
    if retrievers is None:
        retrievers = fold_retrievers(dataset, cfg.folds,
                                     lambda skip: Bm25Retriever.from_dataset(dataset, skip=skip, layout=layout))
    siblings = _encoder().same_topic(dataset)
    pools: dict[tuple[str, str], dict[str, list[str]]] = {}
    for r in dataset.split("train"):
        key = (r.q, r.lang)
        if key in pools:
            continue
        gold = set(r.facts)
        hits = retrievers[fold_of(r.id, len(retrievers))].search(r.q, cfg.fold_top + len(gold))
        sib = list(dict.fromkeys(g for f in r.facts for g in siblings[f] if g not in gold))
        entry = teacher.get(r.q, r.lang) if teacher is not None and r.facts else None
        pools[key] = {"folds": [h.id for h in hits if h.id not in gold][: cfg.fold_top], "siblings": sib,
                      "teacher": [f for f in entry.ranked if f not in gold][: cfg.fold_top] if entry else []}
    return pools


def pick_negatives(rng: random.Random, quotas: list[tuple[str, int]], pool: dict[str, list[str]],
                   gold: Sequence[str], all_ids: Sequence[str], want: int) -> list[tuple[str, str]]:
    """`want` (fact id, source) negatives, none gold and none twice: the quota of each source first, then the
    shortfall from the folds, the siblings and finally random facts."""
    chosen: list[tuple[str, str]] = []
    taken = set(gold)

    def take(source: str, candidates: Sequence[str], n: int) -> None:
        free = [f for f in candidates if f not in taken]
        for f in rng.sample(free, min(n, len(free))):
            chosen.append((f, source))
            taken.add(f)

    for name, n in quotas:
        take(name, pool.get(name, []), n)
    for name in ("folds", "siblings"):
        if len(chosen) < want:
            take(name, pool.get(name, []), want - len(chosen))
    if len(chosen) < want:
        take("random", all_ids, want - len(chosen))
    return chosen[:want]


def _batch_rows(rows_source, dataset: Dataset, pools, cfg: RerankConfig, step: int) -> list[dict]:
    """The rows of a step: {"q", "lang", "gold" (the row's fact or None), "golds" (all gold facts of the
    question), "facts" (candidate ids, gold first), "sources"}."""
    rng = random.Random(cfg.seed * 1_000_003 + 7919 + step)  # apart from the encoder's stream (seed * 1_000_003 + step)
    if not cfg.null:
        rows_source = [r for r in rows_source if r[2]]
    quotas, want = negative_quotas(cfg.negatives), cfg.k_train - 1
    all_ids = list(dataset.facts)
    out = []
    for q, fact, gold, lang in rng.sample(rows_source, min(cfg.batch, len(rows_source))):
        shown = add_noise(q, rng) if rng.random() < cfg.noise_prob else q
        negatives = pick_negatives(rng, quotas, pools.get((q, lang), {}), gold, all_ids, want)
        out.append({"q": shown, "lang": lang, "gold": fact, "golds": list(gold),
                    "facts": ([fact] if fact else []) + [f for f, _ in negatives],
                    "sources": (["gold"] if fact else []) + [s for _, s in negatives]})
    return out


def make_rerank_batch(rows_source, dataset: Dataset, pools, tok: BPETokenizer, cfg: RerankConfig, step: int):
    """(sequences, positive, mask, n_cand): a pure function of (cfg.seed, step).

    sequences: the token ids of every candidate of every row, row by row (a row's gold fact first, then its
    negatives, in the language of the question), n_cand[i] of them for row i. mask (B, M) is True where row i
    has no candidate (its candidates are columns 0..n_cand[i]-1). positive[i] = 0, the gold fact, or M, the null
    column, for a question without facts. rows_source: rerank_rows(dataset)."""
    rows = _batch_rows(rows_source, dataset, pools, cfg, step)
    sequences: list[list[int]] = []
    n_cand = []
    for row in rows:
        prefix = rerank_prefix(tok, row["q"], cfg)
        for f in row["facts"]:
            sequences.append(prefix + rerank_suffix(tok, dataset.facts[f].text(row["lang"]), cfg))
        n_cand.append(len(row["facts"]))
    width = max(n_cand)
    mask = torch.arange(width)[None, :] >= torch.tensor(n_cand)[:, None]
    positive = torch.tensor([0 if row["gold"] else width for row in rows])
    return sequences, positive, mask, n_cand


# --------------------------------------------------------------------------------------- the shipped head
def head_to_section(head: RerankHead, cfg: RerankConfig, decoding: dict | None = None, k: int | None = None) -> dict:
    """The retrieval.json "rerank" section of a head (retrieval.pack_rerank). decoding = {"weight",
    "retriever_weight", "kind"} (an untuned head gets weight 0); k: facts scored per question (decoding["k"] or 4)."""
    decoding = {**DEFAULT_DECODING, **(decoding or {})}
    return pack_rerank(head.weight.detach().cpu().double().numpy(), float(head.bias.detach()), pooling=cfg.pooling,
                       max_question_tokens=cfg.max_question_tokens, max_fact_tokens=cfg.max_fact_tokens,
                       k=int(k if k is not None else decoding.get("k", 4)), decoding=decoding)


class Reranker:
    """Scores (question, retrieved fact) pairs with the QUANTISED head, as the browser does.

    dec: retrieval.decode_rerank of a section (head_to_section then decode_rerank, or an index's own)."""

    def __init__(self, model, tok: BPETokenizer, dec: dict, device=None):
        self.model, self.tok, self.dec = model, tok, dec
        self.device = device if device is not None else next(model.parameters()).device
        self.cfg = RerankConfig(pooling=dec["pooling"], max_question_tokens=dec["max_question_tokens"],
                                max_fact_tokens=dec["max_fact_tokens"])
        self.pad = tok.special_ids[PAD]
        self._cache: dict[tuple[str, str], float] = {}

    @classmethod
    def from_head(cls, model, tok: BPETokenizer, head: RerankHead, cfg: RerankConfig, decoding: dict | None = None,
                  device=None) -> Reranker:
        return cls(model, tok, decode_rerank(head_to_section(head, cfg, decoding)), device)

    @torch.no_grad()
    def score_many(self, items: Sequence[tuple[str, Sequence[Hit]]]) -> list[list[float]]:
        """items: [(question, hits)] -> the score of every hit's shown text, per question, in hit order."""
        todo = list(dict.fromkeys((q, h.text) for q, hits in items for h in hits if (q, h.text) not in self._cache))
        if todo:
            was_training = self.model.training
            self.model.eval()
            vectors = _encoder().embed(self.model, [rerank_ids(self.tok, q, t, self.cfg) for q, t in todo], self.pad,
                                       self.device, self.dec["pooling"]).float().cpu().numpy()
            self.model.train(was_training)
            for key, v in zip(todo, vectors, strict=True):
                self._cache[key] = rerank_score(v, self.dec)
        return [[self._cache[(q, h.text)] for h in hits] for q, hits in items]

    def scores(self, question: str, hits: Sequence[Hit]) -> list[float]:
        return self.score_many([(question, hits)])[0]


HEAD_SOURCES = ("auto", "joint", "probe")


def head_sha256(head: RerankHead) -> str:
    """sha256 of the head's weights (every tensor of its state dict, float32, in name order)."""
    import hashlib

    h = hashlib.sha256()
    for name, value in sorted(head.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_rerank_head_info(run_dir: str | Path, checkpoint: str = "last", source: str = "auto") -> dict | None:
    """{"head", "config", "source", "sha256"} of a run's re-ranking head, or None when it has none.

    source "joint": the `rerank_head` of the checkpoint (trained with the model, brasa.train --rerank-weight);
    "probe": <run>/rerank_head.pt (brasa.rerank --probe, a frozen model); "auto" (the default): the joint head
    first, the probe when the checkpoint has none. The returned "source" is the one that was found, never "auto",
    so that a setting tuned with the head can record which head it was."""
    if source not in HEAD_SOURCES:
        raise ValueError(f"unknown re-ranking head source {source!r}; choose from {HEAD_SOURCES}")
    run_dir = Path(run_dir)
    candidates = []
    if source in ("auto", "joint"):
        candidates.append(("joint", run_dir / f"ckpt_{checkpoint}.pt"))
    if source in ("auto", "probe"):
        candidates.append(("probe", run_dir / "rerank_head.pt"))
    for name, path in candidates:
        if not path.exists():
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("rerank_head") is None:
            continue
        state = payload["rerank_head"]
        head = RerankHead(state["linear.weight"].shape[1])
        head.load_state_dict(state)
        return {"head": head, "config": dict(payload.get("rerank_config") or {}), "source": name,
                "sha256": head_sha256(head)}
    return None


def load_rerank_head(run_dir: str | Path, checkpoint: str = "last",
                     source: str = "auto") -> tuple[RerankHead, dict] | None:
    """(head, its config dict) of a run, or None (see load_rerank_head_info for `source`: "joint" | "probe" | "auto",
    the joint head first). The config is the RerankConfig fields the head was trained with ({} when the file does
    not say)."""
    info = load_rerank_head_info(run_dir, checkpoint, source)
    return None if info is None else (info["head"], info["config"])


# --------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def rerank_val_report(model, head: RerankHead, tok: BPETokenizer, dataset: Dataset, retriever, cfg: RerankConfig,
                      device) -> dict:
    """{"n", "cand_hit", "retriever_top1", "rerank_top1"} on up to cfg.eval_n validation questions with ONE fact.

    `retriever` is the run's own (its search is what the shipped site would give); its top cfg.k_train facts
    are the candidates. cand_hit: the gold fact is among them; retriever_top1: it is first; rerank_top1: it has
    the best quantised head score (ties go to the retriever's order). All three are shares of n."""
    records = [r for r in dataset.split("val") if len(r.facts) == 1]
    if len(records) > cfg.eval_n:
        records = random.Random(cfg.seed).sample(records, cfg.eval_n)
    if hasattr(retriever, "encode_queries"):
        retriever.encode_queries([r.q for r in records])
    reranker = Reranker.from_head(model, tok, head, cfg, device=device)
    found = [retriever.search(r.q, cfg.k_train) for r in records]
    scores = reranker.score_many([(r.q, hits) for r, hits in zip(records, found, strict=True)])
    cand = top1 = rr = 0
    for r, hits, s in zip(records, found, scores, strict=True):
        gold = r.facts[0]
        cand += any(h.id == gold for h in hits)
        top1 += bool(hits) and hits[0].id == gold
        rr += bool(hits) and hits[max(range(len(hits)), key=lambda i: (s[i], -i))].id == gold
    n = max(1, len(records))
    return {"n": len(records), "cand_hit": round(cand / n, 4), "retriever_top1": round(top1 / n, 4),
            "rerank_top1": round(rr / n, 4)}


# --------------------------------------------------------------------------------------- the frozen probe
def probe(model, tok: BPETokenizer, dataset: Dataset, pools, cfg: RerankConfig, device, steps: int = 1500,
          lr: float = 1e-2, log=None) -> tuple[RerankHead, list[float]]:
    """Train only the head on a frozen network. Returns (head, loss of every step). Linear warm-up of 5% of the
    steps, then a cosine to 10% of lr; AdamW without weight decay (the scale of w is the temperature)."""
    import math

    model.eval().requires_grad_(False)
    head = RerankHead(model.cfg.d_model).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    rows, pad = rerank_rows(dataset), tok.special_ids[PAD]
    warm, losses = max(1, steps // 20), []
    for step in range(steps):
        t = min(1.0, max(0, step - warm) / max(1, steps - warm))
        scale = (step + 1) / warm if step < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
        for g in opt.param_groups:
            g["lr"] = lr * scale
        batch = make_rerank_batch(rows, dataset, pools, tok, cfg, step)
        loss = batch_loss(model, head, batch, pad, device, cfg.pooling, cfg.null, frozen=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if not math.isfinite(losses[-1]):
            raise FloatingPointError(f"the rerank loss is {losses[-1]} at step {step + 1}; stopping")
        if log and ((step + 1) % 100 == 0 or step + 1 == steps):
            log({"step": step + 1, "rerank_loss": round(sum(losses[-100:]) / len(losses[-100:]), 4),
                 "lr": round(lr * scale, 7)})
    return head, losses


def save_head(path: Path, head: RerankHead, cfg: RerankConfig) -> None:
    from .train import save_checkpoint

    save_checkpoint(path, rerank_head=head.state_dict(), rerank_config=asdict(cfg))


def parse_args(argv=None):
    d = RerankConfig()
    ap = argparse.ArgumentParser(description="Train a re-ranking head on a FROZEN run (the cheap probe).",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--probe", required=True, metavar="RUN", help="run directory written by brasa.train")
    ap.add_argument("--checkpoint", default="last", choices=["last", "best"])
    ap.add_argument("--data-dir", help="defaults to the data directory the run was trained on")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=d.batch)
    ap.add_argument("--k-train", type=int, default=d.k_train)
    ap.add_argument("--folds", type=int, default=d.folds)
    ap.add_argument("--negatives", default=d.negatives)
    ap.add_argument("--no-null", action="store_true", help="no null column and no rows without facts")
    ap.add_argument("--pooling", default=d.pooling, choices=["mean", "last"])
    ap.add_argument("--noise-prob", type=float, default=d.noise_prob)
    ap.add_argument("--eval-n", type=int, default=d.eval_n)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--teacher", metavar="DIR", help="a distill teacher directory: its best facts are negatives")
    ap.add_argument("--force-probe", action="store_true",
                    help="probe a run whose checkpoint already has a joint head (refused otherwise): the probe is "
                         "written to run.json under 'rerank_probe', the joint 'rerank' entry is left alone, and "
                         "evaluate/export use the probe only with --rerank-head probe")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    cfg = RerankConfig(k_train=a.k_train, batch=a.batch, folds=a.folds, negatives=a.negatives, null=not a.no_null,
                       pooling=a.pooling, noise_prob=a.noise_prob, seed=a.seed, eval_n=a.eval_n)
    return a, cfg


def main(argv=None) -> dict:
    from .data import load_dataset
    from .evaluate import load_run, retriever_for
    from .train import pick_device

    a, cfg = parse_args(argv)
    run_dir, device = Path(a.probe), pick_device(a.device)
    torch.manual_seed(cfg.seed)
    joint = load_rerank_head_info(run_dir, a.checkpoint, "joint")
    if joint is not None and not a.force_probe:
        raise ValueError(f"{run_dir / f'ckpt_{a.checkpoint}.pt'} already has a joint re-ranking head (sha256 "
                         f"{joint['sha256'][:12]}): a probe would not be the head that is evaluated and shipped "
                         "(the joint head comes first). Pass --force-probe to train one anyway; it is then "
                         "recorded as run.json 'rerank_probe' and used only with --rerank-head probe")
    model, tok, lexical, run = load_run(run_dir, a.checkpoint, device)
    dataset = load_dataset(a.data_dir or run["train_config"]["data_dir"])
    layout = run["train_config"].get("index", "flat")
    teacher = None
    if a.teacher:
        from .distill import load_teacher

        teacher = load_teacher(a.teacher, dataset)
    t0 = time.time()
    pools = candidate_pools(dataset, cfg, layout, teacher)
    prep = round(time.time() - t0, 1)
    print(json.dumps({"event": "start", "rerank_prep_seconds": prep, "config": asdict(cfg), "steps": a.steps,
                      "lr": a.lr}), flush=True)
    head, losses = probe(model, tok, dataset, pools, cfg, device, a.steps, a.lr,
                         log=lambda r: print(json.dumps(r), flush=True))
    save_head(run_dir / "rerank_head.pt", head, cfg)
    retriever, _ = retriever_for(run, lexical, model, tok, device)
    report = rerank_val_report(model, head, tok, dataset, retriever, cfg, device)
    entry = "rerank_probe" if joint is not None else "rerank"  # never overwrite the joint head's entry
    run[entry] = {"mode": "probe", "config": asdict(cfg), "steps": a.steps, "lr": a.lr, "checkpoint": a.checkpoint,
                     "sha256": head_sha256(head),
                     "final_loss": round(sum(losses[-100:]) / max(1, len(losses[-100:])), 4),
                     "prep_seconds": prep, "val": report,
                     "teacher": {**teacher.provenance(), "shipped": False} if teacher else None}
    (run_dir / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(run[entry]["val"]))
    return run[entry]


if __name__ == "__main__":
    main()

