#!/usr/bin/env python3
"""Turn the question sources of the real knowledge base into the data contract of brasa.data.

    uv run python scripts/build_corpus.py --data-dir data/yan            # writes data/yan/qa/*.jsonl
    uv run python scripts/build_corpus.py --data-dir data/yan --k 4 --out runs/yan-k4    # ablation: 4 paraphrases
    uv run python scripts/build_corpus.py --data-dir data/yan --min-importance 4 --out runs/yan-imp4   # smaller KB
    uv run python scripts/build_corpus.py --data-dir data/yan --extra-dir data/yan/qa-src/extra --out runs/yan-x

Inputs (see scripts/write_questions.py, which produces the qa-src files with an LLM teacher):

    kb/facts.jsonl, kb/topics.json     the curated public knowledge base
    qa-src/facts.jsonl                 {"f": fact id, "pt": [14 questions], "en": [14 questions]}
    qa-src/multi.jsonl                 {"id", "facts": [ids], "pt": [8], "en": [8]}
    qa-src/chitchat.jsonl, oos.jsonl   {"cat", "pt": {"train","val","test"[,"final"]}, "en": {...}}
    qa-src/canonical.json              the fixed answers for chit-chat and for declined questions
    qa-fallback/chitchat.jsonl, oos.jsonl   same format, hand-written (scripts/fallback_questions.py); used for a
                                       category only while its qa-src file is empty, and reported in corpus.json
    extra/facts/<chunk>.json           optional (--extra-dir): {"chunk", "items": [{"f", "pt": [..], "en": [..]}]}
    extra/multi/<chunk>.json           optional: {"chunk", "items": [{"id": multi item id, "pt": [..], "en": [..]}]}
    extra/chitchat.json                {"greeting"|"thanks"|...: {"pt": [..], "en": [..]}}
    extra/drop.txt                     optional, one question per line to drop (scripts/check_extra.py writes it)

Rules:

* The answer to a fact question is the fact sentence itself, in the language of the question; the answer to
  a multi-fact question is its fact sentences joined in order.
* Per fact and language the first 11 questions are training paraphrases (the first --k are used), the 12th
  is the validation question, the 13th the TEST question and the 14th the FINAL question. Their phrasings never
  occur in training: any held-out question that also exists as a training question is dropped and counted.
* The "final" split is the untouched slice: experiments are compared on "test" (so the test numbers are
  optimistic by selection) and "final" is read once, for the released model (brasa.evaluate --splits final).
  Chit-chat and out-of-scope sources without a "final" list give every second test question to it.
* Every training question also appears once wrapped in a greeting or a polite ending (not the chit-chat);
  the extra paraphrases (below) are not wrapped.
* Extra paraphrases (--extra-dir) are TRAINING-ONLY: ids "<fact>-<lang>-xNN" and "<cat>-<lang>-train-xNNN",
  never held out. Each one is filtered and counted in the build statistics under "extra": unknown fact or
  category, wrong type, duplicate item (a fact id that an earlier item already used: files in sorted order, the
  first item wins), length (3..20 words for facts, 1..20 for chit-chat); duplicate of any question of any split
  or of an earlier extra; contamination of a held-out question (val, test or final) of the same fact or category,
  for a fact also the held-out multi-fact questions that need it (same first three words, or word-set Jaccard >= 0.5) or equal to any held-out question of the corpus; answer leak
  (a number or digit-bearing name of the question that is in the fact text but in none of the fact's original
  training questions nor in its topic title and aliases); and the questions listed in drop.txt.
  Multi-fact extras (extra/multi/*.json) are training records of kind "multi" too, ids "<item>-<lang>-xNN",
  with the item's facts and answer, not wrapped; the same filters with the multi item as the group: unknown
  item id, 3..25 words, duplicate item (first in sorted order wins), equality with any held-out question,
  contamination of the val/test questions of the SAME item, answer leak (a digit-bearing token of any of the
  item's fact texts that is in none of the item's original training questions nor in the topic titles and
  aliases of its facts), drop.txt. Counted under "extra" -> "by_kind" -> "multi".
  Without --extra-dir (or without a multi/ folder in it) the output is exactly what it was before.
* A question that maps to two different answers is ambiguous: it is removed everywhere and counted.
* key_spans (the numbers and names an answer must contain) are extracted from the answer text.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

N_TRAIN, VAL_AT, TEST_AT = 11, 11, 12   # positions 0..10 train, 11 validation, 12 test, 13 final
MULTI_TRAIN, MULTI_VAL_AT = 6, 6  # positions 0..5 train, 6 validation, 7 test

PREFIXES = {
    "pt": ["Oi, ", "Olá! ", "Oi, tudo bem? ", "Bom dia. ", "Boa tarde, ", "E aí, ", "Por favor, ", "Uma dúvida: ",
           "Me diz uma coisa: ", "Queria saber: ", "Rapidinho: ", "Pergunta: "],
    "en": ["Hi, ", "Hello! ", "Hey, ", "Good morning. ", "Quick question: ", "Please, ", "One thing: ",
           "I was wondering: ", "Tell me: ", "Question: ", "Hi there, ", "So, "],
}
SUFFIXES = {
    "pt": [" Obrigado!", " Valeu!", " Pode me dizer?", " Por favor.", " Sabe me dizer?", " Obrigada."],
    "en": [" Thanks!", " Thank you.", " Can you tell me?", " Please.", " Do you know?", " Cheers."],
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []


# a number with its unit letters ("100K", "8GB"); not the 8 of "n8n" or the 16 of "VGG16", which are names
NUM = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?:%|[A-Za-z]+)?")
NAME = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[A-Za-z0-9-]*|[A-Za-z]+[0-9]+[A-Za-z0-9-]*|[a-z]+\.[a-z]{2,4})\b")


def key_spans(answer: str, limit: int = 5) -> list[str]:
    """Numbers and code-like names (PyTorch, UFES, VGG16, seer.app, n8n) that the answer must reproduce.

    Every span is a run of whole word tokens of the answer, which is how brasa.evaluate looks for it."""
    out: list[str] = []
    for m in list(NUM.finditer(answer)) + list(NAME.finditer(answer)):
        s = m.group(0).rstrip(".,")
        if s and s not in out and s.lower() not in ("yan",):
            out.append(s)
    return out[:limit]


def wrap(q: str, lang: str, rng: random.Random) -> str:
    if rng.random() < 0.6:
        pre = rng.choice(PREFIXES[lang])
        return pre + (q if pre.rstrip().endswith((":", ".", "!", "?")) else q[:1].lower() + q[1:])
    return q + rng.choice(SUFFIXES[lang])

EXTRA_WORDS = {"single": (3, 20), "meta": (3, 20), "multi": (3, 25), "chitchat": (1, 20)}


def _jaccard_close(a: str, b: str) -> bool:
    """Contamination test on two normalised questions: same opening three words, or word sets that overlap a lot."""
    wa, wb = a.split(), b.split()
    if len(wa) >= 3 and len(wb) >= 3 and wa[:3] == wb[:3]:
        return True
    sa, sb = set(wa), set(wb)
    return bool(sa and sb) and len(sa & sb) / len(sa | sb) >= 0.5


def load_extra(extra_dir: Path) -> list[dict]:
    """The extra questions as candidates: {"file": "facts"|"chitchat", "group": fact id or category, "lang", "n",
    "q", "bad": reason or None, "dup": bool}; file "multi" has the multi item id as group. "bad" covers only the shape of the input (wrong type); n is the
    position in its list. "dup" marks every candidate of an item whose fact id already occurred in an earlier item
    (files in sorted order, items in file order): the first item of a fact wins, so ids never collide."""
    out: list[dict] = []
    first_item: dict[tuple[str, str], int] = {}  # (file, fact or multi item id) -> the item (counter) that claimed it
    counter = 0

    def wrong(file: str, group: object = "") -> None:
        out.append({"file": file, "group": str(group), "lang": "", "n": 0, "q": "", "bad": "wrong_type", "dup": False})

    def take(file: str, group: object, entry: object) -> None:
        nonlocal counter
        if not isinstance(group, str) or not isinstance(entry, dict):
            wrong(file, group)
            return
        counter += 1
        dup = file != "chitchat" and first_item.setdefault((file, group), counter) != counter
        for lang in ("pt", "en"):
            qs = entry.get(lang)
            if not isinstance(qs, list):
                out.append({"file": file, "group": group, "lang": lang, "n": 0, "q": "", "bad": "wrong_type", "dup": dup})
                continue
            for n, q in enumerate(qs):
                ok = isinstance(q, str) and q.strip()
                out.append({"file": file, "group": group, "lang": lang, "n": n, "q": q.strip() if ok else "",
                            "bad": None if ok else "wrong_type", "dup": dup})

    for p in sorted((extra_dir / "facts").glob("*.json")):
        top = json.loads(p.read_text(encoding="utf-8"))
        items = top.get("items", []) if isinstance(top, dict) else None
        if not isinstance(items, list):
            wrong("facts")
            continue
        for it in items:
            take("facts", it.get("f") if isinstance(it, dict) else None, it)
    for p in sorted((extra_dir / "multi").glob("*.json")):
        top = json.loads(p.read_text(encoding="utf-8"))
        items = top.get("items", []) if isinstance(top, dict) else None
        if not isinstance(items, list):
            wrong("multi")
            continue
        for it in items:
            take("multi", it.get("id") if isinstance(it, dict) else None, it)
    cc = extra_dir / "chitchat.json"
    if cc.exists():
        top = json.loads(cc.read_text(encoding="utf-8"))
        if isinstance(top, dict):
            for cat, entry in top.items():
                take("chitchat", cat, entry)
        else:
            wrong("chitchat")
    return out


def load_drop_list(extra_dir: Path) -> set[str]:
    p = extra_dir / "drop.txt"
    return {norm(line) for line in p.read_text(encoding="utf-8").splitlines() if norm(line)} if p.exists() else set()


def build(data_dir: Path, k: int, seed: int, min_importance: int = 0, extra_dir: Path | None = None) -> tuple[dict[str, list[dict]], dict]:
    """(records per qa file, statistics). With min_importance, facts below it leave the knowledge base and
    every question that needs one of them goes with them (the knowledge-base size ablation). With extra_dir, the
    filtered extra paraphrases join the training records (see the module docstring)."""
    facts = {f["id"]: f for f in read_jsonl(data_dir / "kb/facts.jsonl") if f.get("importance", 0) >= min_importance}
    src = data_dir / "qa-src"
    canon = json.loads((src / "canonical.json").read_text(encoding="utf-8"))
    rows: list[dict] = []  # file, id, lang, q, a, facts, kind, split, group (fact id or chit-chat category), extra

    def add(file: str, rid: str, lang: str, q: str, a: str, fids: list[str], kind: str, split: str,
            group: str = "") -> None:
        rows.append({"file": file, "id": rid, "lang": lang, "q": q.strip(), "a": a, "facts": fids, "kind": kind,
                     "split": split, "group": group, "extra": False})

    missing = [fid for fid in facts if fid not in {it["f"] for it in read_jsonl(src / "facts.jsonl")}]
    for it in read_jsonl(src / "facts.jsonl"):
        f = facts.get(it["f"])
        if f is None:
            continue
        kind = "meta" if f["topic"] == "brasa" else "single"
        for lang in ("pt", "en"):
            for n, q in enumerate(it[lang]):
                split = "train" if n < N_TRAIN else "val" if n == VAL_AT else "test" if n == TEST_AT else "final"
                if split == "train" and n >= k:
                    continue
                add("facts", f"{f['id']}-{lang}-{n:02d}", lang, q, f[lang], [f["id"]], kind, split, f["id"])
    for it in read_jsonl(src / "multi.jsonl"):
        if not all(fid in facts for fid in it["facts"]):
            continue
        for lang in ("pt", "en"):
            answer = " ".join(facts[fid][lang] for fid in it["facts"])
            for n, q in enumerate(it[lang]):
                split = "train" if n < MULTI_TRAIN else "val" if n == MULTI_VAL_AT else "test"
                add("multi", f"{it['id']}-{lang}-{n:02d}", lang, q, answer, list(it["facts"]), "multi", split, it["id"])
    sources = {}
    for file, kind in (("chitchat", "chitchat"), ("oos", "oos")):
        cats = read_jsonl(src / f"{file}.jsonl")
        sources[file] = "qa-src" if cats else "qa-fallback"
        for c in cats or read_jsonl(data_dir / "qa-fallback" / f"{file}.jsonl"):
            for lang in ("pt", "en"):
                lists = dict(c[lang])
                if "final" not in lists:  # no untouched slice in the source: every second test question
                    lists["test"], lists["final"] = lists.get("test", [])[::2], lists.get("test", [])[1::2]
                for split in ("train", "val", "test", "final"):
                    for n, q in enumerate(lists.get(split, [])):
                        add(file, f"{c['cat']}-{lang}-{split}-{n:03d}", lang, q, canon[c["cat"]][lang], [], kind, split,
                            c["cat"])
    extra_stats = None
    if extra_dir is not None:
        extra_stats = add_extras(rows, facts, data_dir, extra_dir, canon, k)

    # one question, one answer: ambiguous questions go; held-out questions never repeat a training phrasing
    answers = defaultdict(set)
    for r in rows:
        answers[(r["lang"], norm(r["q"]))].add(r["a"])
    ambiguous = {key for key, a in answers.items() if len(a) > 1}
    train_keys = {(r["lang"], norm(r["q"])) for r in rows if r["split"] == "train"}
    kept, seen, dropped = [], set(), Counter()
    for r in rows:
        key = (r["lang"], norm(r["q"]))
        if key in ambiguous:
            dropped["ambiguous"] += 1
        elif r["split"] != "train" and key in train_keys:
            dropped["held_out_seen_in_train"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            kept.append(r)

    rng = random.Random(seed)
    files: dict[str, list[dict]] = defaultdict(list)
    for r in kept:
        rec = {"id": r["id"], "lang": r["lang"], "q": r["q"], "a": r["a"], "facts": r["facts"], "kind": r["kind"],
               "split": r["split"], "key_spans": key_spans(r["a"]) if r["facts"] else []}
        files[r["file"]].append(rec)
        if r["split"] == "train" and r["kind"] != "chitchat" and not r["extra"]:  # "Hi, hello" teaches nothing
            w = wrap(r["q"], r["lang"], rng)
            if (r["lang"], norm(w)) not in seen:
                seen.add((r["lang"], norm(w)))
                files[r["file"]].append({**rec, "id": r["id"] + "-w", "q": w})
    stats = {
        "facts_in_kb": len(facts), "min_importance": min_importance,
        "facts_without_questions": len(missing), "first_missing": missing[:10],
        "k": k, "dropped": dict(dropped), "chat_sources": sources,
        "records": {f: len(v) for f, v in files.items()},
        "splits": dict(Counter(r["split"] for v in files.values() for r in v)),
        "by_kind": dict(Counter(r["kind"] for v in files.values() for r in v)),
    }
    if extra_stats is not None:
        extra_stats["train_paraphrases_median"] = _median_per_fact_and_language(files.get("facts", []))
        stats["extra"] = extra_stats
    return files, stats


def _median_per_fact_and_language(recs: list[dict]) -> int | float:
    """Median over (fact, language) of the training questions, wrapped copies not counted."""
    counts = Counter((r["facts"][0], r["lang"]) for r in recs if r["split"] == "train" and not r["id"].endswith("-w"))
    m = statistics.median(counts.values()) if counts else 0
    return int(m) if m == int(m) else m


def add_extras(rows: list[dict], facts: dict[str, dict], data_dir: Path, extra_dir: Path, canon: dict,
               k: int = N_TRAIN) -> dict:
    """Filter the extra paraphrases and append the survivors to rows as training records.
    Returns {"kept", "dropped": {reason: n}, "by_kind": {kind: {"kept", "dropped"}}}."""
    topics = {t["slug"]: t for t in json.loads((data_dir / "kb" / "topics.json").read_text(encoding="utf-8"))}
    originals: dict[str, list[str]] = defaultdict(list)  # fact id -> its original training questions in this build
    for it in read_jsonl(data_dir / "qa-src" / "facts.jsonl"):  # (the first k per language, as in build)
        for lang in ("pt", "en"):
            originals[it["f"]] += it[lang][:min(N_TRAIN, k)]
    # the multi items of this build (all their facts are in the knowledge base) and their original training questions
    multi_items = {it["id"]: it for it in read_jsonl(data_dir / "qa-src" / "multi.jsonl")
                   if all(fid in facts for fid in it["facts"])}
    multi_originals = {mid: it["pt"][:MULTI_TRAIN] + it["en"][:MULTI_TRAIN] for mid, it in multi_items.items()}
    chat_cats = {r["group"] for r in rows if r["file"] == "chitchat"}
    held = defaultdict(list)  # (file, group) -> normalised held-out questions of the same fact or category;
    # a held-out multi-fact question also counts for each fact it needs, under ("facts", fact id)
    held_all: set[str] = set()
    seen: set[str] = set()
    for r in rows:
        nq = norm(r["q"])
        seen.add(nq)
        if r["split"] != "train":
            held_all.add(nq)
            if r["file"] == "multi":
                held[("multi", r["group"])].append(nq)
                for fid in r["facts"]:
                    held[("facts", fid)].append(nq)
            else:
                held[(r["file"], r["group"])].append(nq)
    drop_list = load_drop_list(extra_dir)

    kept_n, dropped = 0, Counter()
    by_kind: dict[str, dict] = {}

    def count(kind: str, reason: str | None) -> None:
        d = by_kind.setdefault(kind, {"kept": 0, "dropped": Counter()})
        if reason is None:
            d["kept"] += 1
        else:
            d["dropped"][reason] += 1

    for c in load_extra(extra_dir):
        file, group, lang, q = c["file"], c["group"], c["lang"], c["q"]
        f = facts.get(group) if file == "facts" else None
        kind = ("meta" if f and f["topic"] == "brasa" else "single") if file == "facts" else file
        item = multi_items.get(group) if file == "multi" else None
        nq, reason = norm(q), None
        if c["dup"]:
            reason = "duplicate_item"
        elif c["bad"]:
            reason = c["bad"]
        elif ((file == "facts" and (f is None or group not in originals)) or (file == "chitchat" and group not in chat_cats)
              or (file == "multi" and item is None)):
            reason = "unknown_fact_or_category"
        elif not EXTRA_WORDS[kind][0] <= len(q.split()) <= EXTRA_WORDS[kind][1]:
            reason = "length"
        elif nq in held_all:
            reason = "contamination_equal_held_out"
        elif nq in seen:
            reason = "duplicate"
        elif any(_jaccard_close(nq, h) for h in held[(file, group)]):
            reason = "contamination_similar_held_out"
        elif _leaks_answer(nq, *(_leak_context(file, group, f, item, facts, topics, originals, multi_originals))):
            reason = "answer_leak"
        elif nq in drop_list:
            reason = "drop_list"
        count(kind, reason)
        if reason:
            dropped[reason] += 1
            continue
        seen.add(nq)
        kept_n += 1
        if file == "facts":
            rows.append({"file": "facts", "id": f"{group}-{lang}-x{c['n']:02d}", "lang": lang, "q": q, "a": f[lang],
                         "facts": [group], "kind": kind, "split": "train", "group": group, "extra": True})
        elif file == "multi":
            rows.append({"file": "multi", "id": f"{group}-{lang}-x{c['n']:02d}", "lang": lang, "q": q,
                         "a": " ".join(facts[fid][lang] for fid in item["facts"]), "facts": list(item["facts"]),
                         "kind": "multi", "split": "train", "group": group, "extra": True})
        else:
            rows.append({"file": "chitchat", "id": f"{group}-{lang}-train-x{c['n']:03d}", "lang": lang, "q": q,
                         "a": canon[group][lang], "facts": [], "kind": kind, "split": "train", "group": group,
                         "extra": True})
    return {"kept": kept_n, "dropped": dict(dropped),
            "by_kind": {k_: {"kept": v["kept"], "dropped": dict(v["dropped"])} for k_, v in sorted(by_kind.items())}}


def _leak_context(file: str, group: str, f: dict | None, item: dict | None, facts: dict, topics: dict,
                  originals: dict, multi_originals: dict) -> tuple[list[dict], list[dict], list[str]]:
    """What the answer-leak test compares a question with: the fact texts, their topics and the original training
    questions of the group (a fact, or a multi item with all its facts). Nothing for chit-chat."""
    if file == "facts":
        return [f], [topics.get(f["topic"], {})], originals[group]
    if file == "multi":
        return ([facts[fid] for fid in item["facts"]], [topics.get(facts[fid]["topic"], {}) for fid in item["facts"]],
                multi_originals[group])
    return [], [], []


def _leaks_answer(nq: str, facts: list[dict], topics: list[dict], original_questions: list[str]) -> bool:
    """A digit-bearing token of the question that is in the text of one of the facts (either language) but not in
    the original questions or the topic titles and aliases: the question would hand over part of the answer."""
    digit = {t for t in nq.split() if any(ch.isdigit() for ch in t)}
    if not digit:
        return False
    answer = {t for fact in facts for lang in ("pt", "en") for t in norm(fact[lang]).split()}
    known = {t for q in original_questions for t in norm(q).split()}
    for topic in topics:
        for field in ("title_pt", "title_en"):
            known |= set(norm(str(topic.get(field, ""))).split())
        for alias in topic.get("aliases", []):
            known |= set(norm(str(alias)).split())
    return bool((digit & answer) - known)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="data/yan")
    ap.add_argument("--out", default=None, help="write a complete data directory here instead of <data-dir>/qa")
    ap.add_argument("--k", type=int, default=N_TRAIN, help="training paraphrases per fact and language (1 to 11)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--min-importance", type=int, default=0,
                    help="keep only the facts of at least this importance (needs --out: the knowledge base shrinks)")
    ap.add_argument("--extra-dir", default=None,
                    help="training-only extra paraphrases (extra/facts/*.json, extra/multi/*.json, extra/chitchat.json, extra/drop.txt)")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    if args.min_importance and not args.out:
        ap.error("--min-importance writes a smaller knowledge base: give it its own directory with --out")
    files, stats = build(data_dir, max(1, min(N_TRAIN, args.k)), args.seed, args.min_importance,
                          Path(args.extra_dir) if args.extra_dir else None)
    out = Path(args.out) if args.out else data_dir
    if args.out:
        (out / "kb").mkdir(parents=True, exist_ok=True)
        shutil.copy(data_dir / "kb" / "topics.json", out / "kb" / "topics.json")
        kept_facts = [f for f in read_jsonl(data_dir / "kb/facts.jsonl") if f.get("importance", 0) >= args.min_importance]
        (out / "kb" / "facts.jsonl").write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in kept_facts),
                                                encoding="utf-8")
    qa = out / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    for old in qa.glob("*.jsonl"):
        old.unlink()
    for name, recs in files.items():
        (qa / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    corpus = {
        "name": ("yan" if args.k >= N_TRAIN else f"yan-k{args.k}") + (f"-imp{args.min_importance}" if args.min_importance else "")
                + ("-x" if args.extra_dir else ""),
        "fictional": False,
        "description": "Questions about Yan Simmer written by an LLM teacher from a curated public knowledge base; "
                       "answers are the curated facts. Held-out validation, test and final questions use phrasings "
                       "that never occur in training; the final split is read once, for the released model.",
        "training_paraphrases_per_fact_and_language": (stats["extra"]["train_paraphrases_median"] if "extra" in stats
                                                       else min(N_TRAIN, args.k)),
        "build": stats,
    }
    (out / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
