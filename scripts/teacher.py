#!/usr/bin/env python3
"""Teacher for the distillation of Brasa's learned ranking (brasa.train --distill-from; see src/brasa/distill.py).

    uv run --with sentence-transformers --with accelerate --with datasets python scripts/teacher.py train \\
        --data-dir runs/data-full4 --out runs/teacher-full4
    uv run --with sentence-transformers --with accelerate --with datasets python scripts/teacher.py score \\
        --data-dir runs/data-full4 --model runs/teacher-full4 --out runs/teacher-full4

train   fine-tunes intfloat/multilingual-e5-base with MultipleNegativesRankingLoss on the TRAINING split only:
        query "query: <question>", positive "passage: <fact text in the question's language>". Every training
        question that has facts is used. A multi-fact question gives ONE PAIR PER GOLD FACT (the same query with
        each of its facts as positive); the batch sampler is NO_DUPLICATES, so that the other gold facts of a
        query, or the same fact asked twice, never sit in one batch as in-batch negatives of each other.
        2 epochs, batch 64, seed 0 by default. Writes the model and <out>/teacher_train.json.
score   for every TRAINING question with facts: cosine to every fact (the larger of its pt and en text, with the
        "passage: " prefix), top-K (default 32) fact ids and scores, plus the cosine of each gold fact, into
        <out>/scores.jsonl; <out>/teacher.json with the provenance and the teacher's own recall@1/2/4/8 on the
        validation and test single and meta questions (a reference row for the model card, never a training
        signal). Held-out question text is encoded for that recall only and never written anywhere.

--folds K  (train, default 4; 1 = a single teacher that has seen every training question) cross-fits the teacher:
        the training questions are split into K folds, K teachers are trained on the other K-1 folds
        (<out>/fold-k) and `score` scores each training question ONLY with the teacher that never saw it, so the
        soft targets are no longer the near one-hot scores of a model that memorised its answer. The split is
        stratified per (fact or multi-fact item, language) and deterministic (seed); a question, its "-w" wrapped
        copy and any variant with the same text are one group and share a fold; an "-xNN" extra is its own group.
        <out>/folds.json records {record id: fold}; every scores.jsonl row records the fold that scored it.

The teacher only provides soft targets while Brasa trains; it is never shipped. sentence-transformers is not a
project dependency: it is imported inside train() and score() only, so the test suite does not need it.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from brasa.data import Dataset, load_dataset
from brasa.distill import norm_question

MODEL = "intfloat/multilingual-e5-base"
GOLD_MASS_TEMPERATURE = 0.05  # the diagnostic: softmax mass the teacher puts on gold at this temperature
HELD_OUT_KINDS = ("single", "meta")
RECALL_KS = (1, 2, 4, 8)


# --------------------------------------------------------------------------------------- pure parts
def training_pairs(dataset: Dataset, fold_of: dict[str, int] | None = None,
                   hold: int | None = None) -> list[tuple[str, str]]:
    """("query: <q>", "passage: <fact text in the question's language>"): one pair per gold fact of every
    training question that has facts (so a multi-fact question gives one pair per fact; no-fact kinds give none).
    With fold_of and hold, the questions of fold `hold` are left out (the cross-fitted teacher of that fold)."""
    return [("query: " + r.q, "passage: " + dataset.facts[f].text(r.lang))
            for r in dataset.split("train") for f in r.facts
            if hold is None or (fold_of or {}).get(r.id) != hold]


def source_id(record_id: str) -> str:
    """A '-w' wrapped copy ('... Por favor.' / '... please') belongs to its source question."""
    return re.sub(r"-w$", "", record_id)


def _text_key(q: str) -> str:
    return re.sub(r"[\W_]+", " ", norm_question(q)).strip()


def assign_folds(dataset: Dataset, folds: int, seed: int = 0) -> dict[str, int]:
    """{record id: fold} for every TRAINING question that has facts: deterministic in (dataset, folds, seed).

    Groups (never split across folds): records with the same source id (strip '-w') or the same text up to case,
    accents-as-written, punctuation and spacing; an '-xNN' extra is grouped by its own id. Groups are dealt per
    stratum, (gold facts, language), largest first, always to the fold that holds the fewest questions of that
    stratum, so that every fact keeps about (folds-1)/folds of its questions in each teacher's training set."""
    records = [r for r in dataset.split("train") if r.facts]
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[str, str], int] = {}
    for i, r in enumerate(records):
        for key in (("id", source_id(r.id)), ("text", r.lang + _text_key(r.q))):
            j = seen.setdefault(key, i)
            parent[find(i)] = find(j)
    strata: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        strata[(r.facts, r.lang)].append(i)
    rng = random.Random(seed)
    fold_of_group: dict[int, int] = {}
    for key in sorted(strata):
        members: dict[int, int] = defaultdict(int)  # group -> its records in this stratum
        for i in strata[key]:
            members[find(i)] += 1
        counts, offset = [0] * folds, rng.randrange(folds)
        groups = sorted(members, key=lambda g: records[g].id)
        rng.shuffle(groups)
        for g in sorted(groups, key=lambda g: -members[g]):  # stable: the shuffle breaks ties
            if g not in fold_of_group:
                fold_of_group[g] = min(range(folds), key=lambda f: (counts[f], (f - offset) % folds))
            counts[fold_of_group[g]] += members[g]
    return {r.id: fold_of_group[find(i)] for i, r in enumerate(records)}


def fact_ids_and_texts(dataset: Dataset) -> tuple[list[str], list[str], list[str]]:
    ids = sorted(dataset.facts)
    return ids, ["passage: " + dataset.facts[f].pt for f in ids], ["passage: " + dataset.facts[f].en for f in ids]


def similarity(q_vecs: np.ndarray, pt_vecs: np.ndarray, en_vecs: np.ndarray) -> np.ndarray:
    """(questions, facts) cosine of unit vectors: the larger of the match with the pt and the en text of a fact."""
    return np.maximum(q_vecs @ pt_vecs.T, q_vecs @ en_vecs.T)


def score_rows(dataset: Dataset, encode, k: int = 32, batch: int = 2048, records=None) -> list[dict]:
    """One row per TRAINING question with facts (or per given record): {"id", "lang", "q" (normalised), "facts":
    top-k ids, "scores": their cosines, "gold": {gold id: cosine}, "gold_mass": the softmax mass of all facts at
    T=0.05 that sits on the gold facts, "gold_first": whether the best fact is gold}.
    encode(list[str]) -> unit vectors (n, dim)."""
    ids, pt_texts, en_texts = fact_ids_and_texts(dataset)
    pt_vecs, en_vecs = np.asarray(encode(pt_texts)), np.asarray(encode(en_texts))
    if records is None:
        records = [r for r in dataset.split("train") if r.facts]
    texts = list(dict.fromkeys(r.q for r in records))
    q_vecs = np.asarray(encode(["query: " + t for t in texts]))
    row_of = {t: i for i, t in enumerate(texts)}
    index = {f: i for i, f in enumerate(ids)}
    top = min(k, len(ids))
    rows = []
    for start in range(0, len(records), batch):
        chunk = records[start:start + batch]
        sims = similarity(q_vecs[[row_of[r.q] for r in chunk]], pt_vecs, en_vecs)
        for r, s in zip(chunk, sims, strict=True):
            order = np.lexsort((np.arange(len(ids)), -s))[:top]  # best first, ties by fact order
            soft = np.exp((s - s.max()) / GOLD_MASS_TEMPERATURE)
            soft /= soft.sum()
            rows.append({"id": r.id, "lang": r.lang, "q": norm_question(r.q),
                         "facts": [ids[j] for j in order], "scores": [round(float(s[j]), 5) for j in order],
                         "gold": {f: round(float(s[index[f]]), 5) for f in r.facts},
                         "gold_mass": round(float(sum(soft[index[f]] for f in r.facts)), 5),
                         "gold_first": ids[order[0]] in r.facts})
    return rows


def score_cross_fitted(dataset: Dataset, encoders: list, fold_of: dict[str, int], k: int = 32) -> list[dict]:
    """Every training question with facts is scored by encoders[fold_of[id]] only, the teacher that did not train
    on it. Rows come in the order of the training split and carry "fold"."""
    records = [r for r in dataset.split("train") if r.facts]
    done: dict[str, dict] = {}
    for fold, encode in enumerate(encoders):
        mine = [r for r in records if fold_of[r.id] == fold]
        for row in score_rows(dataset, encode, k, records=mine) if mine else []:
            done[row["id"]] = {**row, "fold": fold}
    return [done[r.id] for r in records]


def gold_diagnostic(rows: list[dict]) -> dict:
    """How far the targets are from one-hot: the mean softmax mass (T=0.05, all facts) on the gold facts and the
    share of questions whose best fact is gold, over the scored rows."""
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "temperature": GOLD_MASS_TEMPERATURE,
            "mean_gold_mass": round(float(np.mean([r["gold_mass"] for r in rows])), 4),
            "gold_first": round(float(np.mean([r["gold_first"] for r in rows])), 4)}


def mean_recall(per_fold: list[dict]) -> dict:
    """Mean over teachers of held_out_recall results (n is the same for all); numbers only."""
    out = {}
    for split in per_fold[0]:
        out[split] = {key: (per_fold[0][split][key] if key == "n"
                            else round(float(np.mean([f[split][key] for f in per_fold])), 4))
                      for key in per_fold[0][split]}
    return out


def held_out_recall(dataset: Dataset, encode, ks=RECALL_KS) -> dict:
    """Teacher recall@k (ALL gold facts among the first k) on the validation and test single/meta questions,
    ranking all facts by the pt/en maximum. Only numbers come back."""
    ids, pt_texts, en_texts = fact_ids_and_texts(dataset)
    pt_vecs, en_vecs = np.asarray(encode(pt_texts)), np.asarray(encode(en_texts))
    out = {}
    for split in ("val", "test"):
        records = [r for r in dataset.split(split) if r.facts and r.kind in HELD_OUT_KINDS]
        hits = dict.fromkeys(ks, 0)
        if records:
            sims = similarity(np.asarray(encode(["query: " + r.q for r in records])), pt_vecs, en_vecs)
            for r, s in zip(records, sims, strict=True):
                order = np.lexsort((np.arange(len(ids)), -s))
                for k in ks:
                    hits[k] += set(r.facts) <= {ids[j] for j in order[:k]}
        out[split] = {"n": len(records), **{f"recall@{k}": round(hits[k] / max(1, len(records)), 4) for k in ks}}
    return out


def write_scores(out: Path, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------- sentence-transformers
def _revision(model) -> str | None:
    """The Hub commit of the loaded base model: the config's _commit_hash, else the snapshot folder it was read from
    (…/snapshots/<40 hex>/); None for a local folder that is neither (a fine-tuned fold reads its own record)."""
    try:
        config = model[0].auto_model.config
        commit = getattr(config, "_commit_hash", None)
        if commit:
            return commit
        found = re.search(r"/snapshots/([0-9a-f]{40})(?:/|$)", str(getattr(config, "name_or_path", "")))
        return found.group(1) if found else None
    except Exception:  # noqa: BLE001 - provenance only
        return None


def fit(dataset: Dataset, pairs: list[tuple[str, str]], out: Path, args, extra: dict) -> dict:
    """Fine-tune the base model on `pairs`, save it to `out` and write out/teacher_train.json."""
    import torch
    from datasets import Dataset as HFDataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    try:
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:  # sentence-transformers < 6
        from sentence_transformers.losses import MultipleNegativesRankingLoss
        from sentence_transformers.training_args import BatchSamplers

    model = SentenceTransformer(args.base)
    ds = HFDataset.from_dict({"anchor": [a for a, _ in pairs], "positive": [p for _, p in pairs]})
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(out / "trainer"), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch,
        learning_rate=args.lr, warmup_ratio=0.1, seed=args.seed, data_seed=args.seed, bf16=bf16,
        batch_sampler=BatchSamplers.NO_DUPLICATES, save_strategy="no", report_to="none", logging_steps=50)
    SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds,
                               loss=MultipleNegativesRankingLoss(model)).train()
    model.save(str(out))
    info = {"base_model": args.base, "revision": _revision(model), "data_dir": str(args.data_dir),
            "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "seed": args.seed, "train_pairs": len(pairs),
            "loss": "MultipleNegativesRankingLoss", "batch_sampler": "NO_DUPLICATES",
            "pairs": "one per (training question, gold fact): query: <q>, passage: <fact text in the question's "
                     "language>", **extra}
    (out / "teacher_train.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def train(args) -> None:
    dataset = load_dataset(args.data_dir)
    out = Path(args.out)
    n_questions = sum(1 for r in dataset.split("train") if r.facts)
    if args.folds <= 1:
        print(json.dumps(fit(dataset, training_pairs(dataset), out, args,
                             {"folds": 1, "train_questions": n_questions})))
        return
    out.mkdir(parents=True, exist_ok=True)
    fold_of = assign_folds(dataset, args.folds, args.seed)
    (out / "folds.json").write_text(json.dumps({"folds": args.folds, "seed": args.seed, "assignment": fold_of}),
                                    encoding="utf-8")
    for fold in range(args.folds):
        pairs = training_pairs(dataset, fold_of, fold)
        held = sum(1 for v in fold_of.values() if v == fold)
        print(json.dumps(fit(dataset, pairs, out / f"fold-{fold}", args,
                             {"folds": args.folds, "fold": fold, "held_out_questions": held,
                              "train_questions": n_questions - held})))


def score(args) -> None:
    from sentence_transformers import SentenceTransformer

    model_dir = Path(args.model)
    dataset = load_dataset(args.data_dir)
    folds_file = model_dir / "folds.json"
    spec = json.loads(folds_file.read_text(encoding="utf-8")) if folds_file.exists() else None
    fold_of = spec["assignment"] if spec else None
    dirs = [model_dir / f"fold-{k}" for k in range(spec["folds"])] if spec else [model_dir]
    models = [SentenceTransformer(str(d)) for d in dirs]
    trains = [json.loads((d / "teacher_train.json").read_text(encoding="utf-8")) if (d / "teacher_train.json").exists()
              else {} for d in dirs]

    def encoder(model):
        return lambda texts: model.encode(texts, batch_size=args.batch, normalize_embeddings=True,
                                          show_progress_bar=False, convert_to_numpy=True)

    encoders = [encoder(m) for m in models]
    out = Path(args.out)
    if fold_of:
        rows = score_cross_fitted(dataset, encoders, fold_of, args.k)
    else:
        rows = score_rows(dataset, encoders[0], args.k)
    write_scores(out, rows)
    per_fold = []
    for k, (enc, tr, m) in enumerate(zip(encoders, trains, models, strict=True)):
        mine = [r for r in rows if r.get("fold", k) == k]
        per_fold.append({"fold": k if fold_of else None, "revision": tr.get("revision") or _revision(m),
                         "train_pairs": tr.get("train_pairs"), "train_questions": tr.get("train_questions"),
                         "questions_scored": len(mine), "gold": gold_diagnostic(mine),
                         "recall": held_out_recall(dataset, enc)})
    first = trains[0]
    info = {
        "model": first.get("base_model", MODEL), "revision": per_fold[0]["revision"],
        "folds": len(models), "cross_fitted": bool(fold_of),
        "fine_tuned_on": first.get("data_dir"), "scored_data_dir": str(args.data_dir),
        "epochs": first.get("epochs"), "seed": first.get("seed"), "lr": first.get("lr"), "batch": first.get("batch"),
        "train_pairs": round(float(np.mean([t["train_pairs"] for t in trains]))) if first.get("train_pairs") else None,
        "top_k": args.k, "questions_scored": len(rows),
        "scored_by": "the teacher that did not see the question (cross-fitting)" if fold_of else "the single teacher",
        "similarity": "cosine, the larger of the pt and en text of a fact, 'passage: ' / 'query: ' prefixes",
        "per_fold": per_fold,
        "gold_diagnostic": gold_diagnostic(rows),
        "gold_diagnostic_note": "mean softmax mass at T=0.05 over ALL facts on the gold facts, and the share of "
                                "questions whose best fact is gold, over the scored training rows (1.0 = one-hot "
                                "targets, what a teacher that saw its own question gives)",
        "recall": mean_recall([f["recall"] for f in per_fold]),
        "recall_note": "validation and test single+meta questions, all gold facts within the first k, mean over "
                       "the teachers (per fold in per_fold); a reference row for the model card, never a training "
                       "signal",
    }
    (out / "teacher.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))
    by_lang: dict[str, int] = defaultdict(int)
    for row in rows:
        by_lang[row["lang"]] += 1
    print(f"wrote {len(rows)} rows to {out / 'scores.jsonl'} ({dict(by_lang)})", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fine-tune the teacher on the training pairs")
    t.add_argument("--data-dir", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--base", default=MODEL)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--folds", type=int, default=4,
                   help="cross-fitting: K teachers, each trained without one fold of the training questions "
                        "(1 = one teacher on all of them)")
    s = sub.add_parser("score", help="score every training question against every fact")
    s.add_argument("--data-dir", required=True)
    s.add_argument("--model", required=True, help="the directory written by `train` (with fold-k/ and folds.json "
                                                  "when it was cross-fitted)")
    s.add_argument("--out", required=True, help="where scores.jsonl and teacher.json go")
    s.add_argument("--k", type=int, default=32)
    s.add_argument("--batch", type=int, default=128, help="encoding batch size")
    a = ap.parse_args()
    {"train": train, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
