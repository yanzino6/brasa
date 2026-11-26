#!/usr/bin/env python3
"""Near-duplicate check of the extra training paraphrases against the held-out questions, with embeddings.

    uv run --with sentence-transformers python scripts/check_extra.py \\
        --data-dir data/yan --extra-dir data/yan/qa-src/extra

An extra question whose cosine similarity to any held-out question (val, test or final) of the same fact (the
held-out multi-fact questions that need it included), of the same multi-fact item (extra/multi) or the same
chit-chat category is >= 0.92 is written to
<extra-dir>/drop.txt (one question per line, rewritten on every run), which
scripts/build_corpus.py --extra-dir then drops. Model: intfloat/multilingual-e5-base with the "query: " prefix.
Only counts are printed, never the held-out text.
sentence-transformers is not a project dependency: it is imported inside main() and only here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

MODEL = "intfloat/multilingual-e5-base"
THRESHOLD = 0.92


def _load_build_corpus():
    spec = importlib.util.spec_from_file_location("build_corpus", Path(__file__).resolve().parent / "build_corpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flag_near_duplicates(extra_groups: list, extra_vecs, held_groups: list, held_vecs,
                         threshold: float = THRESHOLD) -> list[int]:
    """Indices of the extra questions whose cosine similarity to a held-out question of the SAME group (fact id or
    chit-chat category) is >= threshold. Vectors are normalised here, so any embedding works. One small matrix
    product per group: the maximum cosine of each extra is taken against its own group's held-out vectors only."""
    if not len(extra_groups) or not len(held_groups):
        return []
    ev = np.asarray(extra_vecs, dtype=np.float64).reshape(len(extra_groups), -1)
    hv = np.asarray(held_vecs, dtype=np.float64).reshape(len(held_groups), -1)
    ev = ev / np.maximum(np.linalg.norm(ev, axis=1, keepdims=True), 1e-12)
    hv = hv / np.maximum(np.linalg.norm(hv, axis=1, keepdims=True), 1e-12)
    held_idx: dict = {}
    for j, g in enumerate(held_groups):
        held_idx.setdefault(g, []).append(j)
    extra_idx: dict = {}
    for i, g in enumerate(extra_groups):
        if g in held_idx:
            extra_idx.setdefault(g, []).append(i)
    flagged: list[int] = []
    for g, rows in extra_idx.items():
        best = (ev[rows] @ hv[held_idx[g]].T).max(axis=1)
        flagged += [i for i, m in zip(rows, best, strict=True) if m >= threshold]
    return sorted(flagged)


def collect(data_dir: Path, extra_dir: Path):
    """(extra candidates that are well-formed, {(file, group): [held-out questions]}) from the real sources.
    A held-out multi-fact question is listed under ("multi", item id) and under ("facts", fact id) for each fact
    it needs."""
    bc = _load_build_corpus()
    files, _ = bc.build(data_dir, bc.N_TRAIN, 0)
    held: dict[tuple[str, str], list[str]] = {}
    for name in ("facts", "chitchat"):
        for r in files.get(name, []):
            if r["split"] != "train":
                group = r["facts"][0] if name == "facts" else r["id"].rsplit("-", 3)[0]  # "<cat>-<lang>-<split>-<n>"
                held.setdefault((name, group), []).append(r["q"])
    for r in files.get("multi", []):
        if r["split"] != "train":
            held.setdefault(("multi", r["id"].rsplit("-", 2)[0]), []).append(r["q"])  # "<item>-<lang>-<n>"
            for fid in r["facts"]:
                held.setdefault(("facts", fid), []).append(r["q"])
    extras = [c for c in bc.load_extra(extra_dir) if not c["bad"] and not c["dup"]]
    return extras, held


def run(extras: list[dict], held: dict, embed, threshold: float = THRESHOLD) -> list[dict]:
    """The extra candidates flagged as near-duplicates; embed maps a list of strings to a matrix of vectors."""
    held_keys = [(key, q) for key, qs in held.items() for q in qs]
    unique = list(dict.fromkeys(q for _, q in held_keys))  # a multi-fact question sits in several groups: embed once
    ex_vecs = embed([c["q"] for c in extras]) if extras else []
    vec = dict(zip(unique, embed(unique), strict=True)) if unique else {}
    held_vecs = [vec[q] for _, q in held_keys]
    flagged = flag_near_duplicates([(c["file"], c["group"]) for c in extras], ex_vecs,
                                   [k for k, _ in held_keys], held_vecs, threshold)
    return [extras[i] for i in flagged]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="data/yan")
    ap.add_argument("--extra-dir", default="data/yan/qa-src/extra")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL)

    def embed(texts: list[str]):
        return model.encode([f"query: {t}" for t in texts], normalize_embeddings=True, batch_size=64)

    extra_dir = Path(args.extra_dir)
    extras, held = collect(Path(args.data_dir), extra_dir)
    flagged = run(extras, held, embed, args.threshold)
    lines = list(dict.fromkeys(" ".join(c["q"].split()) for c in flagged))
    (extra_dir / "drop.txt").write_text("".join(q + "\n" for q in lines), encoding="utf-8")
    kinds = Counter(c["file"] for c in flagged)
    print(json.dumps({"model": MODEL, "threshold": args.threshold, "extra_questions": len(extras),
                      "held_out_questions": len({q for v in held.values() for q in v}), "flagged": len(flagged),
                      "flagged_by_file": dict(kinds), "written_to": str(extra_dir / "drop.txt")}, indent=1))


if __name__ == "__main__":
    main()
