"""Train Brasa on a data directory.

    uv run python -m brasa.train --preset brasa-12m --data-dir data --out runs/brasa-12m --steps 30000
    uv run python -m brasa.train --preset brasa-12m --data-dir data --out runs/brasa-12m --steps 30000 --resume

--resume continues from <out>/ckpt_last.pt (written every --ckpt-every steps, on Ctrl-C and at the end); a
run can also be split on purpose with --stop-at N.

What it does, in order: validate the data, train the BPE tokenizer, build the retrieval index, turn every
QA record into open-book and closed-book examples, then optimise with AdamW (cosine schedule with warm-up,
gradient clipping). The loss covers the answer span only unless --prompt-loss-weight says otherwise.

Files written to --out:
    tokenizer.json, retrieval.json   needed again by evaluate.py, export.py and sample.py
    train_log.jsonl                  one JSON object per log line: step, loss, lr, tok_s, val loss and exact match
    ckpt_last.pt                     everything needed to continue (--resume)
    ckpt_best.pt                     weights with the best validation score so far (--select: exact match by
                                     default; the validation LOSS bottoms out long before the answers stop
                                     improving, so it picks a worse model)
    run.json                         configuration, data statistics and timing of the run

Reproducibility: batch(step) is a pure function of (seed, step) and the optimiser state is checkpointed,
so with dropout 0 a resumed run reproduces an uninterrupted one exactly (tests/test_train.py). With
dropout the masks are re-seeded at the resume point.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import DEFAULT_BLOCK_SIZE, DEFAULT_VOCAB_SIZE, PAD, PRESETS, DataConfig, GPTConfig, PromptConfig, preset
from .data import (
    KINDS,
    BatchSampler,
    Example,
    build_examples,
    fold_retrievers,
    load_dataset,
    parse_kind_weights,
    tokenizer_texts,
)
from .distill import load_teacher
from .model import GPT
from .retrieval import LAYOUTS, Bm25Retriever
from .tokenizer import BPETokenizer

DEFAULT_LR = {"brasa-4m": 1e-3, "brasa-12m": 6e-4, "brasa-27m": 4e-4}


@dataclass
class TrainConfig:
    preset: str = "brasa-12m"
    data_dir: str = "data"
    out: str = "runs/brasa"
    steps: int = 30000
    batch_tokens: int = 64 * DEFAULT_BLOCK_SIZE  # positions per step (rows x width of the chosen bucket)
    lr: float | None = None  # default depends on the preset (DEFAULT_LR)
    min_lr_ratio: float = 0.1
    warmup: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dropout: float = 0.1
    label_smoothing: float = 0.0
    index: str = "flat"  # layout of the BM25 index: "flat" or "fields" (retrieval.py)
    select: str = "em"  # what ckpt_best.pt maximises: "em" (validation exact match) or "loss" (lowest loss)
    # a run directory of brasa.pretrain (or of this module): start from its weights and USE ITS TOKENIZER
    init_from: str | None = None
    tokenizer: str | None = None  # a tokenizer.json to use instead of training one on the data directory
    # The same network as a retriever (encoder.py): weight of a contrastive (question, fact) loss added to
    # every step (0 = off), the questions per contrastive batch, its temperature and how hidden states are pooled.
    retrieval_weight: float = 0.0
    retrieval_batch: int = 128
    retrieval_temperature: float = 0.05
    retrieval_pooling: str = "mean"
    retrieval_mined_negatives: int = 0  # per question, facts mined for it with the BM25 index (encoder.mine_negatives)
    # Teacher distillation of the learned ranking (distill.py, scripts/teacher.py; needs retrieval_weight > 0): a
    # teacher directory with soft scores for the training questions. Each contrastive question gets its
    # `distill_k` best teacher facts (not gold) as extra documents and distill_weight x KL(teacher softmax at
    # `distill_teacher_temp` || student softmax at `distill_temp`, default the retrieval temperature) over {its gold
    # document, those facts}, inside the retrieval term. Questions without teacher scores keep the plain loss.
    distill_from: str | None = None
    distill_weight: float = 1.0
    distill_temp: float | None = None
    distill_k: int = 8
    distill_teacher_temp: float = 0.05
    # A re-ranking head on the same network (rerank.py): the cross-encoder score of "question <sep> fact", trained
    # jointly (weight of its listwise loss added to every step, 0 = off) on `rerank_batch` (question, gold fact)
    # rows of `rerank_k` candidates each: the negatives come from `rerank_negatives` (cross-fitted BM25 top facts
    # of `rerank_folds` folds, same-topic siblings, a teacher's best facts), plus a null column when `rerank_null`.
    # The teacher is `rerank_teacher`, else the one of --distill-from; none = no teacher negatives.
    rerank_weight: float = 0.0
    rerank_batch: int = 16
    rerank_k: int = 8
    rerank_negatives: str = "folds:4,siblings:2,teacher:1"
    rerank_folds: int = 5
    rerank_null: bool = True
    rerank_pooling: str = "last"
    rerank_teacher: str | None = None
    # Training (and validation) contexts ranked by the fused retriever of ANOTHER run: a brasa.train run with
    # --retrieval-weight or a brasa.encoder run. A model that will be asked with facts ranked by BM25 + its own
    # hidden states should not be trained on BM25 contexts only: the facts that come with an out-of-scope
    # question look different (they are about the right subject), and it learns to decline on the wrong cue.
    contexts_from: str | None = None
    vocab_size: int = DEFAULT_VOCAB_SIZE
    block_size: int = DEFAULT_BLOCK_SIZE
    seed: int = 0
    device: str = "auto"  # auto | mps | cuda | cpu
    compile: str = "auto"  # auto | on | off      (auto: on for mps and cuda)
    amp: str = "auto"  # auto | off | fp16 | bf16  (auto: fp16 on mps and cuda)
    log_every: int = 50
    eval_every: int = 250
    ckpt_every: int = 500
    resume: bool = False
    stop_at: int | None = None  # stop (and checkpoint) at this step without changing the schedule of `steps`
    data: DataConfig = field(default_factory=DataConfig)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lr_at(step: int, cfg: TrainConfig, base_lr: float) -> float:
    """Linear warm-up, then a cosine from base_lr down to base_lr * min_lr_ratio at the last step."""
    if step < cfg.warmup:
        return base_lr * (step + 1) / cfg.warmup
    t = min(1.0, (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup))
    return base_lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


def make_optimizer(model: GPT, cfg: TrainConfig, lr: float, extra=None) -> torch.optim.AdamW:
    """AdamW with weight decay on the matrices only (not on the RMSNorm gains). `extra`: parameters outside the
    network (the re-ranking head) as a third group, without weight decay: the scale of its weights is the
    temperature of its softmax."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if extra is not None:
        groups.append({"params": list(extra), "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(cfg.beta1, cfg.beta2))


@torch.no_grad()
def answer_metrics(model: GPT, examples: list[Example], pad_id: int, device: torch.device,
                   max_tokens: int = 32768) -> tuple[float, float]:
    """(mean cross-entropy per answer token, exact match) over a list of examples, teacher forced.

    Exact match is the share of examples whose every answer token, <|eos|> included, is the model's most
    likely token given the gold prefix. That is exactly the share greedy decoding gets right (it follows
    the gold answer for as long as each argmax is the gold token), at the price of one forward pass."""
    was_training = model.training
    model.eval()
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].ids))
    total, count, exact, i = 0.0, 0, 0, 0
    while i < len(order):
        width = len(examples[order[i]].ids)
        rows = [order[i]]
        while i + len(rows) < len(order):
            nxt = len(examples[order[i + len(rows)]].ids)
            if (len(rows) + 1) * nxt > max_tokens:
                break
            rows.append(order[i + len(rows)])
            width = nxt
        ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
        targets = torch.full((len(rows), width - 1), -100, dtype=torch.long)
        for r, j in enumerate(rows):
            ex = examples[j]
            ids[r, : len(ex.ids)] = torch.tensor(ex.ids)
            targets[r, ex.answer_start - 1 : len(ex.ids) - 1] = torch.tensor(ex.ids[ex.answer_start :])
        n = int((targets != -100).sum())
        targets = targets.to(device)
        logits, loss, _ = model(ids[:, :-1].to(device), targets)
        total += float(loss) * n
        count += n
        exact += int(((logits.argmax(-1) == targets) | (targets == -100)).all(dim=1).sum())
        i += len(rows)
    model.train(was_training)
    return total / max(1, count), exact / max(1, len(examples))


def answer_loss(model: GPT, examples: list[Example], pad_id: int, device: torch.device,
                max_tokens: int = 32768) -> float:
    """Mean cross-entropy per answer token (teacher forced), in float32, over a list of examples."""
    return answer_metrics(model, examples, pad_id, device, max_tokens)[0]


def make_scaler(device: torch.device, amp: str) -> torch.amp.GradScaler:
    """Loss scaling for float16 autocast (a pass-through for float32 and bfloat16).

    Under float16 the backward pass carries d loss / d logits = (softmax - one_hot) / n_tokens in half precision,
    whose smallest positive value is 6e-8. With thousands of tokens in a batch most of those terms are smaller
    and are flushed to zero: the model then trains on a fraction of its gradient, or not at all (plain text,
    where every token counts: the loss stays at ln(vocab) and ends in NaN). The scaler multiplies the loss by a
    large power of two before the backward pass and divides the float32 gradients back before the update."""
    return torch.amp.GradScaler(device.type, enabled=amp == "fp16")


def optimizer_step(model: GPT, opt: torch.optim.Optimizer, scaler: torch.amp.GradScaler, loss: torch.Tensor,
                   grad_clip: float, params=None) -> None:
    """One update: scaled backward pass, gradients unscaled and clipped, step (skipped if they overflowed).
    `params`: what the clip covers (default the model's; the re-ranking head's are added by the caller)."""
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters() if params is None else params, grad_clip)
    scaler.step(opt)
    scaler.update()


def require_finite(value: float, what: str, step: int) -> None:
    """Stop a run whose loss is NaN or infinite instead of training on for hours."""
    if not math.isfinite(value):
        raise FloatingPointError(f"{what} is {value} at step {step}: the run has diverged; stopping")


def finite_state(state: dict, where: str | Path) -> dict:
    """The state dict, after checking that every weight is finite (a diverged run must not seed another)."""
    for name, tensor in state.items():
        if torch.is_floating_point(tensor) and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{where}: weights are not finite ({name}); the run that wrote it diverged")
    return state


def resume_mismatches(saved: dict, cfg: TrainConfig, saved_teachers: dict | None = None,
                      teachers: dict | None = None) -> list[str]:
    """What differs, for the settings that shape the loss or the data a resumed run goes on with: every distill_*
    and rerank_* key of the config, data.kind_weights, and the sha256 of each teacher's scores when the checkpoint
    recorded it ("distill", "rerank"). A key the checkpoint does not have counts as the TrainConfig default (an
    older checkpoint). Empty when the resume is consistent."""
    now = asdict(cfg)
    default = asdict(TrainConfig())
    bad = []
    for key in sorted(k for k in now if k.startswith(("distill_", "rerank_"))):
        before = saved.get(key, default[key])
        if before != now[key]:
            bad.append(f"{key} ({before!r} -> {now[key]!r})")
    before = (saved.get("data") or {}).get("kind_weights", default["data"]["kind_weights"])
    if before != now["data"]["kind_weights"]:
        bad.append(f"data.kind_weights ({before!r} -> {now['data']['kind_weights']!r})")
    for name, sha in (saved_teachers or {}).items():
        current = (teachers or {}).get(name)
        if sha is not None and current != sha:
            bad.append(f"{name} teacher scores_sha256 ({sha} -> {current})")
    return bad


def save_checkpoint(path: Path, **payload) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic: an interrupted save never corrupts the previous checkpoint


def load_weights(path: str | Path, device: str | torch.device = "cpu") -> tuple[GPT, dict]:
    """Load a checkpoint written by this module into a model in eval mode (dropout off)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = {k: v for k, v in ckpt["config"].items() if k != "params"}
    model = GPT(GPTConfig(**{**cfg, "dropout": 0.0}))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def init_info(run_dir: str | Path) -> dict:
    """What a run started from (--init-from): the checkpoint and, for a brasa.pretrain run, its provenance."""
    run_dir = Path(run_dir)
    out: dict = {"dir": str(run_dir), "checkpoint": str(run_dir / "ckpt_last.pt")}
    run_json = run_dir / "run.json"
    if run_json.exists():
        run = json.loads(run_json.read_text(encoding="utf-8"))
        keys = ("objective", "steps", "tokens_seen", "epochs_equivalent", "train_seconds", "final_val", "corpus")
        out.update({k: run[k] for k in keys if k in run})
    return out


def context_retriever(source: str | Path, lexical: Bm25Retriever, device) -> tuple[object, dict]:
    """(retriever, description) for --contexts-from: the learned ranking of another run, fused with `lexical`
    (the BM25 index of THIS run, so the documents are the ones this run is trained on)."""
    from .evaluate import load_run, retriever_for

    source = Path(source)
    if (source / "encoder_best.pt").exists():  # a stand-alone dual encoder (brasa.encoder)
        retriever, info = retriever_for({}, lexical, None, None, device, encoder=source)
        return retriever, {**info, "run": str(source)}
    model, tok, _, run = load_run(source, "last", device)
    retriever, info = retriever_for(run, lexical, model, tok, device)
    if info["kind"] == "bm25":
        raise ValueError(f"{source} has no learned ranking: give a run trained with --retrieval-weight, "
                         "or a brasa.encoder run")
    return retriever, {**info, "run": str(source)}


def rerank_config(cfg: TrainConfig, prompt: PromptConfig):
    """The rerank.RerankConfig of a run, after checking the flags. The sequence is [BOS, Q, question (<= 64 tokens),
    SEP, fact (<= 96 tokens), SEP]; a context too short for that shrinks the question and then the fact."""
    from .encoder import POOLINGS
    from .rerank import RerankConfig, negative_quotas

    if cfg.rerank_weight < 0 or cfg.rerank_batch < 1 or cfg.rerank_k < 2 or cfg.rerank_folds < 2:
        raise ValueError("--rerank-weight must not be negative, --rerank-batch at least 1, --rerank-k at least 2 "
                         "and --rerank-folds at least 2")
    if cfg.rerank_pooling not in POOLINGS:
        raise ValueError(f"unknown --rerank-pooling {cfg.rerank_pooling!r}; choose from {POOLINGS}")
    negative_quotas(cfg.rerank_negatives)  # a bad spec fails now, not at step 0
    rr = RerankConfig(k_train=cfg.rerank_k, batch=cfg.rerank_batch, folds=cfg.rerank_folds,
                      negatives=cfg.rerank_negatives, null=cfg.rerank_null, pooling=cfg.rerank_pooling, seed=cfg.seed)
    if 3 + rr.max_question_tokens + rr.max_fact_tokens > cfg.block_size:
        rr.max_question_tokens = min(rr.max_question_tokens, prompt.max_question_tokens)
        rr.max_fact_tokens = min(rr.max_fact_tokens, cfg.block_size - 3 - rr.max_question_tokens)
        if rr.max_fact_tokens < 8:
            raise ValueError(f"block_size {cfg.block_size} is too short for a re-ranking sequence")
    return rr


def rerank_teacher_info(teacher, cfg: TrainConfig) -> dict | None:
    """The teacher of the rerank negatives as run.json and the model card disclose it (never shipped)."""
    if teacher is None:
        return None
    source = "--rerank-teacher" if cfg.rerank_teacher else "--distill-from"
    return {**teacher.provenance(), "source": source, "shipped": False}


def train(cfg: TrainConfig) -> dict:
    prompt = cfg.data.prompt
    if cfg.block_size < prompt.max_question_tokens + prompt.answer_reserve + 3:
        raise ValueError(f"block_size {cfg.block_size} cannot hold a question of {prompt.max_question_tokens} tokens, "
                         f"an answer of {prompt.answer_reserve} and the 3 control tokens: no fact would ever fit")
    if cfg.rerank_weight < 0:
        raise ValueError("--rerank-weight must not be negative")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)
    base_lr = cfg.lr if cfg.lr is not None else DEFAULT_LR.get(cfg.preset, 6e-4)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # ---- data, tokenizer, retriever
    t0 = time.time()
    dataset = load_dataset(cfg.data_dir)
    last = out / "ckpt_last.pt"
    resuming = cfg.resume and last.exists()
    if resuming and (out / "tokenizer.json").exists():
        tok = BPETokenizer.load(out / "tokenizer.json")
    elif cfg.init_from or cfg.tokenizer:  # pretrained weights only make sense with their own vocabulary
        tok = BPETokenizer.load(cfg.tokenizer or Path(cfg.init_from) / "tokenizer.json")
        tok.save(out / "tokenizer.json")
    else:
        tok = BPETokenizer.train(tokenizer_texts(dataset), cfg.vocab_size)
        tok.save(out / "tokenizer.json")
    retriever = Bm25Retriever.from_dataset(dataset, layout=cfg.index)
    retriever.save(out / "retrieval.json")
    folds = None
    if cfg.data.context_folds > 1:  # training contexts from indices that have not seen the question
        folds = fold_retrievers(dataset, cfg.data.context_folds,
                                lambda skip: Bm25Retriever.from_dataset(dataset, skip=skip, layout=cfg.index))
    contexts, contexts_info = retriever, None
    if cfg.contexts_from:
        if folds:
            raise ValueError("--contexts-from and --context-folds are two ways of building the contexts: choose one")
        contexts, contexts_info = context_retriever(cfg.contexts_from, retriever, device)
    examples, data_stats = build_examples(dataset, "train", tok, contexts, cfg.data, cfg.block_size, cfg.seed, folds)
    val_cfg = DataConfig(variants=2, prompt=cfg.data.prompt)  # clean closed-book + clean open-book
    val_examples, _ = build_examples(dataset, "val", tok, contexts, val_cfg, cfg.block_size, cfg.seed)
    del contexts  # the other run's network is not needed after this point
    val_open = [e for e in val_examples if e.open_book]
    val_closed = [e for e in val_examples if not e.open_book]
    pad_id = tok.special_ids[PAD]
    sampler = BatchSampler(examples, cfg.block_size, cfg.batch_tokens, pad_id, cfg.seed, cfg.data.prompt_loss_weight)
    dense = teacher = None
    if cfg.retrieval_weight > 0:  # imported here: encoder.py builds on this module
        from . import encoder as enc
        dense = enc.EncoderConfig(batch=cfg.retrieval_batch, seed=cfg.seed, temperature=cfg.retrieval_temperature,
                                  pooling=cfg.retrieval_pooling, mined_negatives=cfg.retrieval_mined_negatives,
                                  distill_k=cfg.distill_k if cfg.distill_from else 0)
        if dense.pooling not in enc.POOLINGS:
            raise ValueError(f"unknown --retrieval-pooling {dense.pooling!r}; choose from {enc.POOLINGS}")
        pairs, siblings = enc.training_pairs(dataset), enc.same_topic(dataset)
        mined = enc.mine_negatives(dataset, retriever, dense.mined_top) if dense.mined_negatives > 0 else None
        if cfg.distill_from:
            if cfg.distill_k < 1 or cfg.distill_weight < 0:
                raise ValueError("--distill-k must be at least 1 and --distill-weight not negative")
            if cfg.distill_teacher_temp <= 0 or (cfg.distill_temp is not None and cfg.distill_temp <= 0):
                raise ValueError("--distill-temp and --distill-teacher-temp must be positive")
            teacher = load_teacher(cfg.distill_from, dataset)
            if not teacher.coverage["questions"]:
                raise ValueError(f"{cfg.distill_from} has scores for none of the training questions of {cfg.data_dir}")
    elif cfg.distill_from:
        raise ValueError("--distill-from needs --retrieval-weight > 0: it distils the learned ranking")
    prep_seconds = time.time() - t0

    # ---- the re-ranking head: candidate pools (cross-fitted BM25, siblings, teacher), built once
    rr_cfg = rr_rows = rr_pools = rr_teacher = None
    rr_prep_seconds = 0.0
    if cfg.rerank_weight > 0:  # imported here: rerank.py builds on encoder.py, which builds on this module
        from . import rerank as rr

        rr_cfg = rerank_config(cfg, prompt)
        t1 = time.time()
        if cfg.rerank_teacher and cfg.rerank_teacher != cfg.distill_from:
            rr_teacher = load_teacher(cfg.rerank_teacher, dataset)
            if not rr_teacher.coverage["questions"]:
                raise ValueError(f"{cfg.rerank_teacher} has scores for none of the training questions "
                                 f"of {cfg.data_dir}")
        else:
            rr_teacher = teacher  # --distill-from's, or None
        reuse = folds if folds is not None and cfg.data.context_folds == cfg.rerank_folds else None
        rr_pools = rr.candidate_pools(dataset, rr_cfg, cfg.index, rr_teacher, reuse)
        rr_rows = rr.rerank_rows(dataset)
        rr_prep_seconds = round(time.time() - t1, 1)

    # ---- model, optimiser
    model = GPT(preset(cfg.preset, vocab_size=tok.vocab_size, block_size=cfg.block_size, dropout=cfg.dropout))
    model.to(device)
    head = rr.RerankHead(model.cfg.d_model).to(device) if rr_cfg else None
    opt = make_optimizer(model, cfg, base_lr, extra=head.parameters() if head else None)
    clip_params = list(model.parameters()) + (list(head.parameters()) if head else [])
    if cfg.select not in ("em", "loss"):
        raise ValueError(f"unknown --select {cfg.select!r}; choose em or loss")
    teacher_sha256 = {name: t.scores_sha256 for name, t in (("distill", teacher), ("rerank", rr_teacher)) if t}
    start_step, best_val, elapsed, tokens_seen = 0, float("inf"), 0.0, 0
    best_score = (-1.0, float("-inf"))  # (validation exact match, -loss); "loss" only compares the second
    init = None
    if cfg.init_from and not resuming:
        init = init_info(cfg.init_from)
        state = torch.load(init["checkpoint"], map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(finite_state(state, init["checkpoint"]))
    if resuming:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        had_head = float((ckpt.get("train_config") or {}).get("rerank_weight", 0.0)) > 0
        if had_head != (head is not None):
            raise ValueError(f"{last} was written {'with' if had_head else 'without'} a re-ranking head "
                             f"(--rerank-weight {'> 0' if had_head else '0'}) and this run is not: "
                             "resume with the same --rerank-weight setting")
        differs = resume_mismatches(ckpt.get("train_config") or {}, cfg, ckpt.get("teacher_sha256"), teacher_sha256)
        if differs:
            raise ValueError(f"{last} was written with other settings than this run: {'; '.join(differs)}. Resume "
                             "with the same distill_*/rerank_* settings, kind weights and teacher scores (or start "
                             "a new run directory)")
        model.load_state_dict(ckpt["model"])
        if head is not None:
            head.load_state_dict(ckpt["rerank_head"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step, best_val = ckpt["step"], ckpt["best_val"]
        best_score = tuple(ckpt.get("best_score", best_score))
        elapsed, tokens_seen = ckpt["elapsed"], ckpt["tokens_seen"]
        torch.manual_seed(cfg.seed + start_step)

    use_compile = cfg.compile == "on" or (cfg.compile == "auto" and device.type in ("mps", "cuda"))
    amp = cfg.amp if cfg.amp != "auto" else ("fp16" if device.type in ("mps", "cuda") else "off")
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    forward = torch.compile(model) if use_compile else model  # evaluation always uses the plain module
    scaler = make_scaler(device, amp)
    if resuming and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])

    info = {
        "event": "start", "preset": cfg.preset, "model": model.describe(), "device": str(device),
        "compile": use_compile, "amp": amp, "lr": base_lr, "resumed_from_step": start_step if resuming else None,
        "init_from": init if init is not None else (cfg.init_from and init_info(cfg.init_from)),
        "contexts_from": contexts_info,
        **({"rerank": {"weight": cfg.rerank_weight, "config": asdict(rr_cfg), "prep_seconds": rr_prep_seconds,
                       "teacher": rerank_teacher_info(rr_teacher, cfg)}} if rr_cfg else {}),
        **({"distillation": {
            "weight": cfg.distill_weight, "k": cfg.distill_k, "teacher_temperature": cfg.distill_teacher_temp,
            "student_temperature": cfg.distill_temp or cfg.retrieval_temperature,
            "candidates": "gold document + the question's own teacher top-k facts (never gold), per question",
            "teacher": teacher.provenance(), "shipped": False,
            "note": "soft targets only; the teacher's weights are not used, copied or shipped"}} if teacher else {}),
        "tokenizer": {"vocab_size": tok.vocab_size, "merges": len(tok.merges), "requested": cfg.vocab_size},
        "data": {"dir": cfg.data_dir, **dataset.stats()}, "examples": data_stats,
        "buckets": [{"width": b["width"], "examples": len(b["ids"]), "rows": b["rows"]} for b in sampler.buckets],
        "prep_seconds": round(prep_seconds, 1), "torch": torch.__version__,
    }
    log_path = out / "train_log.jsonl"
    log_file = open(log_path, "a" if resuming else "w", encoding="utf-8")  # noqa: SIM115

    def log(record: dict) -> None:
        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_file.flush()
        print(json.dumps(record, ensure_ascii=False), flush=True)

    log(info)

    def head_payload() -> dict:
        return {"rerank_head": head.state_dict(), "rerank_config": asdict(rr_cfg)} if head is not None else {}

    def checkpoint(step: int) -> None:
        save_checkpoint(last, model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                        step=step, best_val=best_val,
                        best_score=best_score, elapsed=elapsed, tokens_seen=tokens_seen, config=model.describe(),
                        train_config=asdict(cfg), **head_payload(),
                        **({"teacher_sha256": teacher_sha256} if teacher_sha256 else {}))

    def sync() -> None:
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    # ---- loop
    model.train()
    window_loss, window_tokens, window_steps, window_retrieval, window_distill = 0.0, 0, 0, 0.0, 0.0
    window_rerank, last_rerank_val = 0.0, None
    t_window = time.time()
    val_history: list[dict] = []
    step = start_step
    end = min(cfg.steps, cfg.stop_at) if cfg.stop_at else cfg.steps
    try:
        for step in range(start_step, end):
            lr = lr_at(step, cfg, base_lr)
            for group in opt.param_groups:
                group["lr"] = lr
            x, y, w = sampler.batch(step)
            x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            w = None if w is None else torch.from_numpy(w).to(device)
            contrast = enc.make_batch(pairs, dataset, siblings, tok, dense, step, mined, teacher) if dense else None
            rr_batch = rr.make_rerank_batch(rr_rows, dataset, rr_pools, tok, rr_cfg, step) if head is not None else None

            def losses(x=x, y=y, w=w, contrast=contrast, rr_batch=rr_batch):
                """{"total": what is optimised, "lm", "retrieval", "distill", "rerank"}: None for a term that is off."""
                _, lm, _ = forward(x, y, loss_weights=w, label_smoothing=cfg.label_smoothing)
                out = {"total": lm, "lm": lm, "retrieval": None, "distill": None, "rerank": None}
                if contrast is not None:
                    questions, documents, positive, false_negative, *targets = contrast
                    q_vec = enc.embed(model, questions, pad_id, device, dense.pooling)
                    d_vec = enc.embed(model, documents, pad_id, device, dense.pooling)
                    r = enc.contrastive_loss(q_vec, d_vec, positive.to(device), false_negative.to(device),
                                             dense.temperature)
                    out["retrieval"] = r
                    if not targets:
                        out["total"] = lm + cfg.retrieval_weight * r
                    else:
                        kl = enc.distillation_loss(q_vec, d_vec, targets[0], cfg.distill_temp or dense.temperature,
                                                   cfg.distill_teacher_temp)
                        out["distill"] = kl
                        out["total"] = lm + cfg.retrieval_weight * (r + cfg.distill_weight * kl)
                if rr_batch is not None:
                    rr_loss = rr.batch_loss(model, head, rr_batch, pad_id, device, cfg.rerank_pooling, cfg.rerank_null)
                    out["rerank"] = rr_loss
                    out["total"] = out["total"] + cfg.rerank_weight * rr_loss
                return out

            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    terms = losses()
            else:
                terms = losses()
            total, loss, r_loss, kl_loss, rr_loss = (
                terms[k] for k in ("total", "lm", "retrieval", "distill", "rerank"))
            optimizer_step(model, opt, scaler, total, cfg.grad_clip, clip_params if head is not None else None)
            if r_loss is not None:
                window_retrieval += float(r_loss.detach())
            if kl_loss is not None:
                window_distill += float(kl_loss.detach())
            if rr_loss is not None:
                window_rerank += float(rr_loss.detach())
            window_loss += float(loss.detach())
            window_tokens += x.numel()
            window_steps += 1
            tokens_seen += x.numel()

            done = step + 1
            if done % cfg.log_every == 0 or done == end:
                sync()
                dt = time.time() - t_window
                elapsed += dt
                require_finite(window_loss, "the training loss", done)
                rec = {"step": done, "loss": round(window_loss / window_steps, 4), "lr": round(lr, 7),
                       "tok_s": round(window_tokens / dt), "elapsed_s": round(elapsed, 1)}
                if dense:
                    require_finite(window_retrieval, "the contrastive loss", done)
                    rec["retrieval_loss"] = round(window_retrieval / window_steps, 4)
                if teacher:
                    require_finite(window_distill, "the distillation loss", done)
                    rec["distill_loss"] = round(window_distill / window_steps, 4)
                if head is not None:
                    require_finite(window_rerank, "the rerank loss", done)
                    rec["rerank_loss"] = round(window_rerank / window_steps, 4)
                log(rec)
                window_loss, window_tokens, window_steps, window_retrieval = 0.0, 0, 0, 0.0
                window_distill = window_rerank = 0.0
                t_window = time.time()
            if done % cfg.eval_every == 0 or done == end:
                v_open, em_open = answer_metrics(model, val_open, pad_id, device) if val_open else (None, None)
                v_closed, em_closed = answer_metrics(model, val_closed, pad_id, device) if val_closed else (None, None)
                parts = [v for v in (v_open, v_closed) if v is not None]
                ems = [v for v in (em_open, em_closed) if v is not None]
                val = sum(parts) / len(parts) if parts else float("nan")
                val_em = sum(ems) / len(ems) if ems else 0.0
                rec = {"step": done, "val_loss": round(val, 4), "val_loss_open": v_open and round(v_open, 4),
                       "val_loss_closed": v_closed and round(v_closed, 4), "val_em": round(val_em, 4),
                       "val_em_open": em_open and round(em_open, 4), "val_em_closed": em_closed and round(em_closed, 4)}
                if dense:  # the network read as a retriever, alone: gold facts among its first hits
                    found = enc.recall(dataset, enc.DenseRetriever(model, tok, retriever.docs, dense.pooling,
                                                                   device=device), "val", ks=(1, 4))
                    model.train()
                    rec.update({"val_dense_recall@1": found["recall@1"], "val_dense_recall@4": found["recall@4"]})
                if head is not None:  # the head on the validation questions, next to the retriever's own order
                    last_rerank_val = rr.rerank_val_report(model, head, tok, dataset, retriever, rr_cfg, device)
                    model.train()
                    rec.update({"val_rerank_top1": last_rerank_val["rerank_top1"],
                                "val_retriever_top1": last_rerank_val["retriever_top1"],
                                "val_rerank_cand_hit": last_rerank_val["cand_hit"]})
                val_history.append(rec)
                log(rec)
                best_val = min(best_val, val)
                score = (val_em if cfg.select == "em" else 0.0, -val)
                if parts and score > best_score:
                    best_score = score
                    save_checkpoint(out / "ckpt_best.pt", model=model.state_dict(), step=done, best_val=val,
                                    val_em=val_em, config=model.describe(), train_config=asdict(cfg),
                                    **head_payload())
                t_window = time.time()
            if done % cfg.ckpt_every == 0 or done == end:
                checkpoint(done)
                t_window = time.time()
    except KeyboardInterrupt:
        checkpoint(step)
        log({"event": "interrupted", "step": step})
        raise
    finally:
        log_file.close()

    summary = {
        **{k: v for k, v in info.items() if k != "event"},
        "train_config": asdict(cfg), "steps": max(start_step, end), "planned_steps": cfg.steps,
        "train_seconds": round(elapsed, 1),
        "tokens_seen": tokens_seen, "tokens_per_second": round(tokens_seen / max(elapsed, 1e-9)),
        "epochs_equivalent": round(tokens_seen / max(1, data_stats["tokens"]), 1),
        "best_val_loss": None if math.isinf(best_val) else round(best_val, 4),
        "best_val_em": None if best_score[0] < 0 else round(best_score[0], 4), "select": cfg.select,
        "final_val": val_history[-1] if val_history else None,
    }
    if dense:  # how much the learned ranking weighs next to BM25: chosen on the validation questions
        summary["retrieval"] = {"pooling": dense.pooling, "temperature": dense.temperature,
                                **enc.fusion_report(model, tok, dataset, retriever, dense.pooling, device)}
    if head is not None:
        report = last_rerank_val
        if dense:  # the candidates a site would score: the fused ranking, now that its weight is known
            fused = enc.DenseRetriever(model, tok, retriever.docs, dense.pooling, retriever,
                                       summary["retrieval"]["weight"], device)
            report = None
        if report is None:
            report = rr.rerank_val_report(model, head, tok, dataset, fused if dense else retriever, rr_cfg, device)
        summary["rerank"] = {**info["rerank"], "mode": "joint", "val": report,
                             "retriever": "bm25+own" if dense else "bm25"}
    (out / "run.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def parse_args(argv=None) -> TrainConfig:
    d, dd, pd = TrainConfig(), DataConfig(), PromptConfig()
    ap = argparse.ArgumentParser(description="Train Brasa.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--preset", default=d.preset, choices=sorted(PRESETS))
    ap.add_argument("--data-dir", default=d.data_dir, help="directory with kb/ and qa/")
    ap.add_argument("--out", default=d.out, help="run directory")
    ap.add_argument("--steps", type=int, default=d.steps)
    ap.add_argument("--batch-tokens", type=int, default=d.batch_tokens, help="positions per optimisation step")
    ap.add_argument("--lr", type=float, default=None, help=f"peak learning rate (default per preset: {DEFAULT_LR})")
    ap.add_argument("--min-lr-ratio", type=float, default=d.min_lr_ratio)
    ap.add_argument("--warmup", type=int, default=d.warmup)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--grad-clip", type=float, default=d.grad_clip)
    ap.add_argument("--dropout", type=float, default=d.dropout)
    ap.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    ap.add_argument("--index", default=d.index, choices=LAYOUTS,
                    help="BM25 index layout: one document per fact, or fact / topic / questions as three fields")
    ap.add_argument("--select", default=d.select, choices=["em", "loss"],
                    help="ckpt_best.pt keeps the highest validation exact match, or the lowest validation loss")
    ap.add_argument("--init-from", default=None,
                    help="run directory of brasa.pretrain: start from its weights and use its tokenizer")
    ap.add_argument("--tokenizer", default=None,
                    help="use this tokenizer.json instead of training one (default with --init-from: its tokenizer)")
    ap.add_argument("--retrieval-weight", type=float, default=d.retrieval_weight,
                    help="weight of a contrastive (question, fact) loss on the pooled hidden states, added to every "
                         "step: the same network then also ranks the facts (0 = language model only)")
    ap.add_argument("--contexts-from", default=None,
                    help="rank the training contexts with the learned retriever of this run (brasa.train with "
                         "--retrieval-weight, or brasa.encoder) fused with BM25, instead of BM25 alone")
    ap.add_argument("--retrieval-batch", type=int, default=d.retrieval_batch,
                    help="questions per contrastive batch (each with its gold fact and a same-topic negative)")
    ap.add_argument("--retrieval-temperature", type=float, default=d.retrieval_temperature)
    ap.add_argument("--retrieval-mined-negatives", type=int, default=d.retrieval_mined_negatives,
                    help="per contrastive question, add this many of the BM25 index's best wrong facts for it")
    ap.add_argument("--retrieval-pooling", default=d.retrieval_pooling, choices=["mean", "last"])
    ap.add_argument("--distill-from", default=d.distill_from, metavar="TEACHER_DIR",
                    help="teacher directory (scripts/teacher.py score): soft targets for the learned ranking of "
                         "--retrieval-weight; the teacher is only read during training and never shipped")
    ap.add_argument("--distill-weight", type=float, default=d.distill_weight,
                    help="weight of KL(teacher || student) inside the retrieval term")
    ap.add_argument("--distill-temp", type=float, default=d.distill_temp,
                    help="student softmax temperature of the KL (default: --retrieval-temperature)")
    ap.add_argument("--distill-k", type=int, default=d.distill_k,
                    help="teacher facts (not gold) added per contrastive question as documents and KL candidates")
    ap.add_argument("--distill-teacher-temp", type=float, default=d.distill_teacher_temp,
                    help="temperature of the teacher's softmax over its cosines")
    ap.add_argument("--rerank-weight", type=float, default=d.rerank_weight,
                    help="weight of a listwise re-ranking loss (cross-encoder head on the same network) added to "
                         "every step (0 = off; brasa.rerank has the frozen probe)")
    ap.add_argument("--rerank-batch", type=int, default=d.rerank_batch, help="(question, gold fact) rows per step")
    ap.add_argument("--rerank-k", type=int, default=d.rerank_k, help="candidates per row: gold + negatives")
    ap.add_argument("--rerank-negatives", default=d.rerank_negatives, metavar="SRC:N,...",
                    help="negatives per row: cross-fitted BM25 top facts (folds), same-topic siblings, teacher facts")
    ap.add_argument("--rerank-folds", type=int, default=d.rerank_folds,
                    help="folds of the BM25 negatives (reuses --context-folds' indices when equal)")
    ap.add_argument("--no-rerank-null", dest="rerank_null", action="store_false",
                    help="no null column and no rows without facts")
    ap.add_argument("--rerank-pooling", default=d.rerank_pooling, choices=["mean", "last"])
    ap.add_argument("--rerank-teacher", default=d.rerank_teacher, metavar="TEACHER_DIR",
                    help="teacher whose best facts are negatives (default: --distill-from's teacher, if any); "
                         "only read during training and never shipped")
    ap.add_argument("--vocab-size", type=int, default=d.vocab_size)
    ap.add_argument("--block-size", type=int, default=d.block_size, help="context length")
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--device", default=d.device, choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--compile", default=d.compile, choices=["auto", "on", "off"], help="torch.compile")
    ap.add_argument("--amp", default=d.amp, choices=["auto", "off", "fp16", "bf16"], help="autocast dtype")
    ap.add_argument("--log-every", type=int, default=d.log_every)
    ap.add_argument("--eval-every", type=int, default=d.eval_every)
    ap.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    ap.add_argument("--resume", action="store_true", help="continue from --out/ckpt_last.pt if it exists")
    ap.add_argument("--stop-at", type=int, default=None,
                    help="stop and checkpoint at this step, keeping the schedule of --steps (continue with --resume)")
    ap.add_argument("--variants", type=int, default=dd.variants, help="training examples per QA record")
    ap.add_argument("--open-book-prob", type=float, default=dd.open_book_prob)
    ap.add_argument("--noise-prob", type=float, default=dd.noise_prob)
    ap.add_argument("--word-dropout-prob", type=float, default=dd.word_dropout_prob,
                    help="share of the training variants whose question loses some of its words")
    ap.add_argument("--word-dropout-rate", type=float, default=dd.word_dropout_rate,
                    help="probability of dropping each word of such a question")
    ap.add_argument("--prompt-loss-weight", type=float, default=dd.prompt_loss_weight,
                    help="loss weight of the non-answer tokens: 0 = answer span only, 1 = every token")
    ap.add_argument("--max-facts", type=int, default=pd.max_facts, help="facts shown in open-book mode")
    ap.add_argument("--oracle-prob", type=float, default=dd.oracle_prob,
                    help="open-book variants in which the gold facts are forced into the context")
    ap.add_argument("--drop-gold-prob", type=float, default=dd.drop_gold_prob,
                    help="open-book variants in which the gold facts are removed from the context")
    ap.add_argument("--shuffle-prob", type=float, default=dd.shuffle_prob,
                    help="open-book variants whose facts are shuffled (0 keeps the retriever's ranking)")
    ap.add_argument("--random-distractor-prob", type=float, default=dd.random_distractor_prob,
                    help="open-book variants in which one retrieved fact is swapped for a random one")
    ap.add_argument("--counterfactual-prob", type=float, default=dd.counterfactual_prob,
                    help="open-book examples whose gold fact gets other numbers and names, in context and answer")
    ap.add_argument("--context-folds", type=int, default=dd.context_folds,
                    help="cross-fitted training contexts: retrieve for a training question with an index built "
                         "without the questions of its fold (0 = one index that holds every training question)")
    ap.add_argument("--importance-power", type=float, default=dd.importance_power,
                    help="sample an example in proportion to (importance of its fact / 5) ** this; 0 = uniform")
    ap.add_argument("--kind-weights", default="", metavar="K=W,...",
                    help="extra sampling weight per QA kind, e.g. multi=2.2,oos=2.2 (kinds: "
                         + ", ".join(KINDS) + "; others stay 1.0); composes with --importance-power")
    a = ap.parse_args(argv)
    try:
        kind_weights = parse_kind_weights(a.kind_weights)
    except ValueError as e:
        ap.error(f"--kind-weights: {e}")
    data = DataConfig(variants=a.variants, open_book_prob=a.open_book_prob, noise_prob=a.noise_prob,
                      word_dropout_prob=a.word_dropout_prob, word_dropout_rate=a.word_dropout_rate,
                      oracle_prob=a.oracle_prob, drop_gold_prob=a.drop_gold_prob, shuffle_prob=a.shuffle_prob,
                      random_distractor_prob=a.random_distractor_prob, counterfactual_prob=a.counterfactual_prob,
                      context_folds=a.context_folds,
                      importance_power=a.importance_power, kind_weights=kind_weights,
                      prompt_loss_weight=a.prompt_loss_weight, prompt=PromptConfig(max_facts=a.max_facts))
    fields = {k: v for k, v in vars(a).items() if k in TrainConfig.__dataclass_fields__}
    return TrainConfig(**fields, data=data)


def main(argv=None) -> None:
    summary = train(parse_args(argv))
    print(json.dumps({"event": "end", "train_seconds": summary["train_seconds"],
                      "tokens_per_second": summary["tokens_per_second"], "final_val": summary["final_val"]}))


if __name__ == "__main__":
    main()
