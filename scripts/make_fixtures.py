"""Regenerate tests/fixtures/tiny: a tiny random model exported the normal way.

    uv run python scripts/make_fixtures.py

The directory is a complete export (model.f16.bin, model.i8.bin, tokenizer.json, retrieval.json,
testvec.*.json, parity.json, manifest.json) small enough to commit (under 1 MB). The JavaScript tests in
web/engine/test read it, so they run without Python; tests/test_fixtures.py checks that the committed
files still match what the Python code produces.

The weights are random: this fixture is about numerical agreement between PyTorch and the JavaScript
engine, not about answering questions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from brasa.config import GPTConfig, PromptConfig
from brasa.data import load_dataset, tokenizer_texts
from brasa.export import default_prompts, export_model
from brasa.fixtures import random_model
from brasa.retrieval import Bm25Retriever
from brasa.tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "tiny"

VOCAB_SIZE = 512
MODEL = dict(block_size=128, n_layer=2, n_head=4, d_model=48)
PROMPT = PromptConfig(max_question_tokens=24, answer_reserve=16, max_facts=3)
# the re-ranking head: random, like the weights (this fixture is about agreement, not about ranking well).
# k = 4 > max_facts = 3, so the fusion that lets a fourth candidate in is exercised.
RERANK_CONFIG = dict(pooling="last", max_question_tokens=24, max_fact_tokens=48)
RERANK_DECODING = dict(k=4, weight=4.0, retriever_weight=6.0, kind="score")
RERANK_BIAS = 0.1


def rerank_head(d_model: int = MODEL["d_model"]) -> tuple[np.ndarray, float]:
    """(w, b) of the fixture's head: w ~ N(0, 4 / sqrt(d)) from a seeded generator, b = 0.1."""
    g = torch.Generator().manual_seed(3)
    return (torch.randn(d_model, generator=g, dtype=torch.float64) * (4.0 / d_model**0.5)).numpy(), RERANK_BIAS


def build(out: Path = OUT) -> dict:
    dataset = load_dataset(ROOT / "data" / "rehearsal")
    tok = BPETokenizer.train(tokenizer_texts(dataset), VOCAB_SIZE)
    # no question expansion keeps the index small; the "fields" layout is the one the released model uses
    retriever = Bm25Retriever.from_dataset(dataset, expand_with_questions=False, layout="fields")
    model = random_model(GPTConfig(vocab_size=tok.vocab_size, **MODEL), seed=0)
    prompts, texts = default_prompts(tok, dataset, retriever, model.cfg.block_size, PROMPT, n=6)
    # dense: the index also carries one vector per fact (the model read as an encoder), fused with BM25;
    # prior: the retriever's ranking counts in the choice among the retrieved facts (the session's default)
    return export_model(model, tok, out, prompts, texts, PROMPT, "brasa-tiny", ("f16", "i8"), retriever, dataset,
                        dense={"weight": 1.0, "pooling": "mean"}, prior={"kind": "score", "weight": 6.0, "fixed": 0.0},
                        rerank={"head": rerank_head(), "config": RERANK_CONFIG, "decoding": RERANK_DECODING})


if __name__ == "__main__":
    manifest = build()
    for name, f in manifest["files"].items():
        print(f"{name:18s} {f['bytes']:>9,} bytes")
    print(f"wrote {OUT}")
