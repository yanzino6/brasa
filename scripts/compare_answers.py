"""End-to-end check of an export: does the browser engine give the answers the Python reference gives?

    uv run python scripts/compare_answers.py runs/final/export --data-dir runs/data-full2 [--n 200] [--split test]
        [--format i8] [--wasm web/wasm/kernel.wasm] [--no-rerank] [--out answers_parity.json]

Takes n held-out questions (an even stride over the split), asks each of them twice with the SAME exported
weights and retrieval index: through web/engine/session.js in Node (tools/ask.mjs: what the site runs) and
through brasa.sample.answer in Python (the code the evaluation is built on), both with the default decoding
(open-book, constrained to the retrieved facts, the prior stored in the index). Reports how many answers and
how many retrieved fact lists are identical.

When the index carries a learned reranker (retrieval.json "rerank"), both sides use it as the site does: the
retriever's best k candidates are scored by the model with the head, fused (constrain.rerank_select), and the
facts shown and their priors come from the fusion. --no-rerank compares the plain ranking instead.

The pieces are compared exactly elsewhere (web/engine/tools/parity.mjs: logits, tokenizer, retrieval, trie).
This is the whole chain on real questions; a difference here is a rounding tie between two facts (the engine
computes in float32 with its own summation order), which the report shows.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def answer_reranked(model, tok, retriever, section, reranker, question, prompt_cfg):
    """The Python side of a re-ranked `ask` in the session: candidates, scores, fusion, prompt, constrained answer."""
    import torch

    from brasa.constrain import AnswerTrie, constrained_answers, rerank_select
    from brasa.data import build_prompt

    decoding = section["decoding"]
    k = section["k"]
    found = retriever.search(question, max(prompt_cfg.max_facts, k))
    scores = reranker.scores(question, found[:k])
    shown, priors = rerank_select(found, scores, k=k, weight=decoding["weight"],
                                  retriever_weight=decoding["retriever_weight"], kind=decoding["kind"],
                                  max_facts=prompt_cfg.max_facts)
    ids, used = build_prompt(tok, question, [h.text for h in shown], model.cfg.block_size, prompt_cfg)
    kept = shown[:used]
    only = {h.id for h in kept}
    fixed = float(((retriever.index.get("answers") or {}).get("prior") or {}).get("fixed", 0.0))
    trie = AnswerTrie.from_index(retriever.index, tok, None, only=only,
                                 priors={h.id: priors[h.id] for h in kept if h.id in priors}, fixed_prior=fixed)
    with torch.no_grad():
        texts = constrained_answers(model, tok, [ids], trie, prompt_cfg.answer_reserve,
                                    next(model.parameters()).device)
    return {"answer": texts[0], "facts": [h.id for h in kept], "scores": scores}


def main() -> None:
    from brasa.data import load_dataset
    from brasa.encoder import DenseRetriever
    from brasa.rerank import Reranker
    from brasa.sample import answer, load_export

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export", help="export directory (model.<fmt>.bin, retrieval.json)")
    ap.add_argument("--data-dir", required=True, help="where the questions come from")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--format", default="i8", choices=["i8", "f16"])
    ap.add_argument("--wasm", default=str(ROOT / "web" / "wasm" / "kernel.wasm"))
    ap.add_argument("--no-rerank", action="store_true", help="ignore the reranker of the index on both sides")
    ap.add_argument("--out", help="write the report here as JSON")
    args = ap.parse_args()

    records = load_dataset(args.data_dir).split(args.split)
    step = max(1, len(records) // args.n)
    questions = list(dict.fromkeys(r.q for r in records[::step]))[: args.n]

    model, tok, lexical, prompt_cfg = load_export(args.export, args.format)
    retriever = DenseRetriever.from_index(model, tok, lexical) if lexical.dense is not None else lexical
    use_rerank = lexical.rerank is not None and not args.no_rerank
    reranker = Reranker(model, tok, lexical.rerank) if use_rerank else None
    python = []
    for q in questions:
        if use_rerank:
            python.append(answer_reranked(model, tok, retriever, lexical.rerank, reranker, q, prompt_cfg))
            continue
        out = answer(model, tok, retriever, q, prompt_cfg, constrain="retrieved")
        python.append({"answer": out["answer"], "facts": [h.id for h in out["hits"]]})

    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as f:
        f.write("\n".join(questions) + "\n")
    cmd = ["node", str(ROOT / "web" / "engine" / "tools" / "ask.mjs"), args.export, "--questions", f.name,
           "--format", args.format, "--wasm", args.wasm]
    if args.no_rerank:
        cmd.append("--no-rerank")
    done = subprocess.run(cmd, capture_output=True, text=True, check=True)
    Path(f.name).unlink()
    engine = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    if len(engine) != len(questions):
        raise SystemExit(f"the engine answered {len(engine)} of {len(questions)} questions")

    same_answer = sum(e["answer"] == p["answer"] for e, p in zip(engine, python, strict=True))
    same_facts = sum(e["facts"] == p["facts"] for e, p in zip(engine, python, strict=True))
    differences = [{"question": q, "engine": e["answer"], "python": p["answer"], "same_facts": e["facts"] == p["facts"]}
                   for q, e, p in zip(questions, engine, python, strict=True) if e["answer"] != p["answer"]]
    report = {"export": args.export, "format": args.format, "split": args.split, "questions": len(questions),
              "identical_answers": same_answer, "identical_retrieved_facts": same_facts,
              "decoding": {"constraint": engine[0]["constraint"], "prior": engine[0]["prior"],
                           "retriever": engine[0]["retriever"],
                           "rerank": ({k: engine[0]["rerank"][k] for k in ("k", "weight", "retrieverWeight", "kind")}
                                      if engine[0]["rerank"] else None)},
              "differences": differences[:10]}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
