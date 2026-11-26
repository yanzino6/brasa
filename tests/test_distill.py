"""Teacher distillation of the learned ranking: scripts/teacher.py (pure parts), distill.py, the KL term, the batch and
brasa.train --distill-from. No sentence-transformers: a fake encoder stands in for the teacher."""

from __future__ import annotations

import importlib.util
import json
import random
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import small_dataset

from brasa.config import DataConfig, PromptConfig
from brasa.data import load_dataset
from brasa.distill import load_teacher, norm_question
from brasa.encoder import (
    DistillTargets,
    EncoderConfig,
    distillation_loss,
    fact_ids,
    make_batch,
    same_topic,
    training_pairs,
)
from brasa.tokenizer import BPETokenizer
from brasa.train import TrainConfig, parse_args
from brasa.train import train as train_lm

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("teacher_script", ROOT / "scripts" / "teacher.py")
teacher_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(teacher_script)


def fake_encode(texts: list[str]) -> np.ndarray:
    """Unit vectors of hashed character trigrams: similar texts are close, which is all a stand-in needs."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        t = t.casefold()
        for j in range(len(t) - 2):
            out[i, zlib.crc32(t[j:j + 3].encode()) % 64] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture()
def data(tmp_path):
    return load_dataset(small_dataset(tmp_path / "data"))


@pytest.fixture()
def teacher_dir(tmp_path, data):
    out = tmp_path / "teacher"
    teacher_script.write_scores(out, teacher_script.score_rows(data, fake_encode, k=4))
    info = {"model": "fake/e5", "revision": "abc123", "epochs": 2, "seed": 0, "train_pairs": 24,
            "recall": teacher_script.held_out_recall(data, fake_encode)}
    (out / "teacher.json").write_text(json.dumps(info))
    return out


# ------------------------------------------------------------------------------------ scripts/teacher.py
def test_teacher_pairs_are_the_training_questions_with_their_fact_in_their_language(data):
    pairs = teacher_script.training_pairs(data)
    train = [r for r in data.split("train") if r.facts]
    assert len(pairs) == len(train) == 24  # no pair for the out-of-scope questions
    assert ("query: Onde a Lia mora?", "passage: Lia mora em Vitória.") in pairs
    assert ("query: Oi! What is Lia's job?", "passage: Lia is a data engineer.") in pairs
    assert not any("Por favor" in a or "Me diga" in a for a, _ in pairs), "no held-out question"


def test_a_multi_fact_question_gives_one_pair_per_gold_fact(tmp_path):
    from conftest import write_dataset

    facts = [{"id": f, "topic": "t", "subtopic": f, "kind": "statement", "pt": f"pt {f}", "en": f"en {f}",
              "importance": 1, "caveat": None} for f in ("a", "b")]
    qa = [{"id": "m1", "lang": "en", "q": "Both?", "a": "x", "facts": ["a", "b"], "kind": "multi", "split": "train",
           "key_spans": []}]
    qa += [{"id": f"{f}-{s}", "lang": "pt", "q": f"{s} {f}?", "a": "x", "facts": [f], "kind": "single", "split": s,
            "key_spans": []} for f in ("a", "b") for s in ("train", "val", "test")]
    pairs = teacher_script.training_pairs(load_dataset(write_dataset(tmp_path / "d", facts, qa)))
    assert pairs[:2] == [("query: Both?", "passage: en a"), ("query: Both?", "passage: en b")]


def test_scores_are_top_k_of_the_best_language_text_with_the_gold_scores(data):
    rows = teacher_script.score_rows(data, fake_encode, k=4)
    train = [r for r in data.split("train") if r.facts]
    assert [row["id"] for row in rows] == [r.id for r in train]
    row = rows[0]
    assert len(row["facts"]) == len(row["scores"]) == 4 and row["scores"] == sorted(row["scores"], reverse=True)
    assert row["q"] == norm_question(train[0].q) and set(row["gold"]) == set(train[0].facts)
    ids, pt, en = teacher_script.fact_ids_and_texts(data)
    sims = teacher_script.similarity(fake_encode(["query: " + train[0].q]), fake_encode(pt), fake_encode(en))[0]
    assert row["facts"][0] == ids[int(np.argmax(sims))]
    assert row["gold"][train[0].facts[0]] == pytest.approx(float(sims[ids.index(train[0].facts[0])]), abs=1e-5)
    assert (np.maximum(fake_encode(["query: " + train[0].q]) @ fake_encode(pt).T,
                       fake_encode(["query: " + train[0].q]) @ fake_encode(en).T)[0] == sims).all()


def test_held_out_text_is_never_written_and_recall_is_a_reference_row(tmp_path, data, teacher_dir):
    written = (teacher_dir / "scores.jsonl").read_text() + (teacher_dir / "teacher.json").read_text()
    for r in data.split("val") + data.split("test") + data.split("final"):
        assert norm_question(r.q) not in written.casefold()
    info = json.loads((teacher_dir / "teacher.json").read_text())
    assert info["recall"]["val"]["n"] == 12 and info["recall"]["test"]["n"] == 12
    assert set(info["recall"]["test"]) == {"n", "recall@1", "recall@2", "recall@4", "recall@8"}
    assert info["recall"]["test"]["recall@8"] == 1.0, "six facts: the first eight are all of them"


# ------------------------------------------------------------------------------------ distill.py
def test_the_teacher_is_matched_by_id_and_by_text(tmp_path, data, teacher_dir):
    t = load_teacher(teacher_dir, data)
    assert t.coverage == {"questions": 24, "of": 24} and len(t.scores_sha256) == 64
    entry = t.get("Onde a Lia mora?", "pt")
    assert entry is not None and entry.ranked and "city" in entry.scores
    assert t.provenance()["model"] == "fake/e5" and t.provenance()["coverage"] == t.coverage
    # ids renumbered (a rebuilt data directory): the normalised text still finds the row
    rows = [json.loads(line) for line in (teacher_dir / "scores.jsonl").read_text().splitlines()]
    for i, row in enumerate(rows):
        row["id"] = f"other-{i}"
    other = tmp_path / "renumbered"
    teacher_script.write_scores(other, rows)
    assert load_teacher(other, data).coverage["questions"] == 24
    # a stale id pointing at other text must not give a wrong row
    rows[0]["q"], rows[0]["id"] = "something else", "city-pt-0"
    stale = tmp_path / "stale"
    teacher_script.write_scores(stale, rows)
    assert load_teacher(stale, data).coverage["questions"] == 23
    with pytest.raises(FileNotFoundError):
        load_teacher(tmp_path / "nope", data)


# ------------------------------------------------------------------------------------ the KL term
def targets(cand, scores) -> DistillTargets:
    return DistillTargets(torch.tensor(cand), torch.tensor(scores, dtype=torch.float32))


def test_the_kl_is_zero_when_teacher_and_student_agree_and_positive_otherwise():
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    d = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    cand = [[True, True, True, False, False], [False, True, True, True, True], [True, False, False, True, True]]
    student_t, teacher_t = 0.05, 0.1
    agree = (q @ d.T) * teacher_t / student_t  # teacher / teacher_t == student / student_t on every candidate
    assert distillation_loss(q, d, targets(cand, agree.tolist()), student_t, teacher_t).abs() < 1e-5
    # a constant shift of the teacher's scores changes nothing (softmax)
    assert distillation_loss(q, d, targets(cand, (agree + 0.3).tolist()), student_t, teacher_t).abs() < 1e-5
    other = torch.randn(3, 5) * 0.2
    assert distillation_loss(q, d, targets(cand, other.tolist()), student_t, teacher_t) > 1e-3


def test_the_kl_matches_a_hand_computation_and_sees_only_the_candidates():
    q = torch.tensor([[1.0, 0.0]])
    d = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])  # student logits at T=1: 1, 0, 1
    t = targets([[True, True, False]], [[0.0, 0.0, 9.0]])  # teacher: uniform over the two candidates
    p = torch.tensor([0.5, 0.5])
    s = torch.softmax(torch.tensor([1.0, 0.0]), 0)
    expected = (p * (p.log() - s.log())).sum()
    assert distillation_loss(q, d, t, 1.0, 1.0) == pytest.approx(float(expected), abs=1e-6)


def test_gradients_flow_into_questions_and_documents_and_empty_rows_are_skipped():
    q = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1).requires_grad_()
    d = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1).requires_grad_()
    cand = [[True, True, True, False, False, False], [False] * 6, [False, False, True, True, True, False]]
    loss = distillation_loss(q, d, targets(cand, torch.rand(3, 6).tolist()), 0.05, 0.05)
    loss.backward()
    assert loss > 0 and q.grad is not None and d.grad is not None
    assert q.grad.abs().sum() > 0 and d.grad.abs().sum() > 0
    assert q.grad[1].abs().sum() == 0, "a row without a teacher gets no gradient from the KL"
    assert d.grad[5].abs().sum() == 0, "a document that is nobody's candidate neither"
    none = distillation_loss(q, d, targets([[False] * 6] * 3, torch.zeros(3, 6).tolist()), 0.05, 0.05)
    assert none == 0 and torch.isfinite(none)


# ------------------------------------------------------------------------------------ the batch
def batch_setup(tmp_path, data, **over):
    tok = BPETokenizer.train([r.q for r in data.qa] + [f.pt for f in data.facts.values()], 320)
    cfg = EncoderConfig(batch=3, hard_negatives=1, noise_prob=0.0, seed=1, **over)
    return tok, cfg, training_pairs(data), same_topic(data)


def test_teacher_facts_are_added_as_documents_and_never_gold(tmp_path, data, teacher_dir):
    teacher = load_teacher(teacher_dir, data)
    tok, cfg, pairs, siblings = batch_setup(tmp_path, data, distill_k=2)
    plain = make_batch(pairs, data, siblings, tok, cfg, step=5)
    assert len(plain) == 4, "without a teacher the batch keeps its shape"
    questions, docs, positive, false_negative, targ = make_batch(pairs, data, siblings, tok, cfg, 5, teacher=teacher)
    assert questions == plain[0] and docs[: len(plain[1])] == plain[1], "the same batch, more documents"
    assert positive.tolist() == plain[2].tolist() and false_negative.shape == (3, len(docs))
    assert len(docs) > len(plain[1]) and not false_negative.diagonal().any()
    assert targ.candidates.shape == targ.scores.shape == (3, len(docs))
    again = make_batch(pairs, data, siblings, tok, cfg, 5, teacher=teacher)
    assert again[1] == docs and torch.equal(again[4].candidates, targ.candidates), "deterministic"
    rows = random.Random(cfg.seed * 1_000_003 + 5).sample(pairs, 3)
    texts = {tuple(fact_ids(tok, f.text(lang))): f.id
             for f in data.facts.values() for lang in ("pt", "en")}
    for i, (q, _, gold, lang) in enumerate(rows):
        entry = teacher.get(q, lang)
        cols = targ.candidates[i].nonzero().flatten().tolist()
        assert cols[0] == i and targ.candidates[i, i], "the gold document is a candidate"
        wanted = [f for f in entry.ranked if f not in gold][:2]
        assert {texts[tuple(docs[c])] for c in cols[1:]} == set(wanted), "the teacher's best non-gold facts"
        assert len(cols) == 1 + len(wanted) and all(texts[tuple(docs[c])] not in gold for c in cols[1:])
        for c in cols:  # scores are the teacher's
            assert targ.scores[i, c] == pytest.approx(entry.scores[texts[tuple(docs[c])]], abs=1e-6)


def test_a_question_without_teacher_scores_falls_back_to_the_plain_loss(tmp_path, data, teacher_dir):
    rows = [json.loads(line) for line in (teacher_dir / "scores.jsonl").read_text().splitlines()]
    half = tmp_path / "half"
    teacher_script.write_scores(half, [r for r in rows if r["lang"] == "pt"])
    teacher = load_teacher(half, data)
    assert teacher.coverage == {"questions": 12, "of": 24}
    tok, cfg, pairs, siblings = batch_setup(tmp_path, data, distill_k=3)
    _, docs, _, _, targ = make_batch(pairs, data, siblings, tok, cfg, 2, teacher=teacher)
    langs = [lang for _, _, _, lang in random.Random(cfg.seed * 1_000_003 + 2).sample(pairs, 3)]
    for i, lang in enumerate(langs):
        assert bool(targ.candidates[i].any()) == (lang == "pt")
    empty = tmp_path / "empty"
    teacher_script.write_scores(empty, [])
    nothing = load_teacher(empty, data)
    base = make_batch(pairs, data, siblings, tok, cfg, 2)
    got = make_batch(pairs, data, siblings, tok, cfg, 2, teacher=nothing)
    assert got[1] == base[1] and not got[4].candidates.any(), "no scores at all: exactly the plain batch"
    assert len(docs) >= len(base[1])


# ------------------------------------------------------------------------------------ brasa.train
def lm_config(tmp_path, name, **over) -> TrainConfig:
    base = dict(preset="brasa-4m", data_dir=str(tmp_path / "data"), out=str(tmp_path / name), steps=2, batch_tokens=512,
                lr=3e-3, warmup=1, dropout=0.0, vocab_size=320, block_size=96, device="cpu", compile="off",
                amp="off", log_every=1, eval_every=2, ckpt_every=2, index="fields", retrieval_weight=1.0,
                retrieval_batch=8, data=DataConfig(variants=3, prompt=PromptConfig(max_question_tokens=32,
                                                                                  answer_reserve=24)))
    return TrainConfig(**{**base, **over})


def test_the_command_line_flags(tmp_path):
    a = parse_args(["--retrieval-weight", "1", "--distill-from", "t", "--distill-weight", "0.5", "--distill-temp",
                    "0.1", "--distill-k", "4", "--distill-teacher-temp", "0.02"])
    assert (a.distill_from, a.distill_weight, a.distill_temp, a.distill_k, a.distill_teacher_temp) == \
        ("t", 0.5, 0.1, 4, 0.02)
    d = parse_args([])
    assert (d.distill_from, d.distill_weight, d.distill_temp, d.distill_k, d.distill_teacher_temp) == \
        (None, 1.0, None, 8, 0.05)


def test_a_distilled_run_records_its_teacher_and_logs_the_kl(tmp_path, data, teacher_dir):
    summary = train_lm(lm_config(tmp_path, "d", distill_from=str(teacher_dir), distill_k=2, distill_weight=0.7))
    run = json.loads((tmp_path / "d" / "run.json").read_text())
    dist = run["distillation"]
    assert dist["weight"] == 0.7 and dist["k"] == 2 and dist["teacher_temperature"] == 0.05
    assert dist["student_temperature"] == 0.05 and dist["shipped"] is False
    assert dist["teacher"]["model"] == "fake/e5" and dist["teacher"]["revision"] == "abc123"
    assert dist["teacher"]["coverage"] == {"questions": 24, "of": 24} and dist["teacher"]["recall"]["test"]["n"] == 12
    assert run["train_config"]["distill_from"] == str(teacher_dir) and summary["distillation"] == dist
    log = [json.loads(line) for line in (tmp_path / "d" / "train_log.jsonl").read_text().splitlines()]
    kl = [r["distill_loss"] for r in log if "distill_loss" in r]
    assert kl and all(np.isfinite(kl)) and all(v >= 0 for v in kl)
    assert "retrieval" in run, "the fused ranking is still chosen on validation"
    # the card gets it, and the rendered card discloses it
    from brasa.evaluate import card_sections_from_run

    sections = card_sections_from_run(tmp_path / "d")
    assert sections["training"]["distillation"] == dist
    spec = importlib.util.spec_from_file_location("render_model_card", ROOT / "scripts" / "render_model_card.py")
    render = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(render)
    note = render.distillation_note({"distillation": {**dist, "teacher": {**dist["teacher"], "model": "fake/e5"}}})
    assert "teacher (`fake/e5`" in note and "not shipped" in note and "weights still start random" in note
    assert render.distillation_note({}) == ""


def test_the_template_card_has_the_distillation_fields():
    card = json.loads((ROOT / "model-card.template.json").read_text())["training"]["distillation"]
    assert {"weight", "k", "teacher_temperature", "student_temperature", "candidates", "shipped",
            "teacher"} <= set(card)
    assert {"model", "revision", "data_dir", "epochs", "seed", "train_pairs", "recall"} <= set(card["teacher"])


def test_without_a_teacher_nothing_changes_and_misuse_is_refused(tmp_path, data, teacher_dir):
    plain = train_lm(lm_config(tmp_path, "plain"))
    again = train_lm(lm_config(tmp_path, "plain2"))
    assert "distillation" not in plain
    assert "distill_loss" not in (tmp_path / "plain" / "train_log.jsonl").read_text()
    losses = lambda name: [(r["loss"], r["retrieval_loss"]) for r in  # noqa: E731
                           map(json.loads, (tmp_path / name / "train_log.jsonl").read_text().splitlines())
                           if "retrieval_loss" in r]
    assert losses("plain") == losses("plain2")
    with pytest.raises(ValueError, match="needs --retrieval-weight"):
        train_lm(lm_config(tmp_path, "bad", retrieval_weight=0.0, distill_from=str(teacher_dir)))
    with pytest.raises(ValueError, match="distill-k"):
        train_lm(lm_config(tmp_path, "bad2", distill_from=str(teacher_dir), distill_k=0))
    assert again is not None


# ------------------------------------------------------------------------------------ cross-fitting
@pytest.fixture()
def big(tmp_path):
    """3 facts x 2 languages x (8 source questions each with a '-w' copy, 4 '-x' extras) + val/test questions."""
    from conftest import write_dataset

    facts = [{"id": f, "topic": "t", "subtopic": f, "kind": "statement", "pt": f"pt {f}", "en": f"en {f}",
              "importance": 1, "caveat": None} for f in ("a", "b", "c")]
    qa = []
    for f in ("a", "b", "c"):
        for lang in ("pt", "en"):
            for n in range(8):
                base = f"{f} {lang} source question number {n} about things"
                qa.append({"id": f"{f}-{lang}-{n:02d}", "lang": lang, "q": base, "a": "x", "facts": [f],
                           "kind": "single", "split": "train", "key_spans": []})
                qa.append({"id": f"{f}-{lang}-{n:02d}-w", "lang": lang, "q": base + " please", "a": "x",
                           "facts": [f], "kind": "single", "split": "train", "key_spans": []})
            for n in range(4):
                qa.append({"id": f"{f}-{lang}-x{n:02d}", "lang": lang, "q": f"{f} {lang} extra wording {n} here",
                           "a": "x", "facts": [f], "kind": "single", "split": "train", "key_spans": []})
            for split in ("val", "test"):
                qa.append({"id": f"{f}-{lang}-{split}", "lang": lang, "q": f"{split} {f} {lang} held out", "a": "x",
                           "facts": [f], "kind": "single", "split": split, "key_spans": []})
    # the same text under another id (a near-identical variant), and a multi-fact item
    qa.append({"id": "a-pt-dup", "lang": "pt", "q": "A pt source question number 3 about things!", "a": "x",
               "facts": ["a"], "kind": "single", "split": "train", "key_spans": []})
    for n in range(8):
        qa.append({"id": f"multi-ab-en-{n:02d}", "lang": "en", "q": f"both a and b question {n}", "a": "x",
                   "facts": ["a", "b"], "kind": "multi", "split": "train", "key_spans": []})
    return load_dataset(write_dataset(tmp_path / "big", facts, qa))


def test_folds_are_deterministic_grouped_and_stratified(big):
    folds = teacher_script.assign_folds(big, 4, seed=0)
    records = [r for r in big.split("train") if r.facts]
    assert set(folds) == {r.id for r in records} and set(folds.values()) == {0, 1, 2, 3}
    assert folds == teacher_script.assign_folds(big, 4, seed=0), "deterministic"
    assert folds != teacher_script.assign_folds(big, 4, seed=1), "seeded"
    for r in records:  # a question and its '-w' copy share a fold
        if r.id.endswith("-w"):
            assert folds[r.id] == folds[r.id[:-2]]
    assert folds["a-pt-dup"] == folds["a-pt-03"], "the same text (up to case and punctuation) shares a fold"
    for fact in ("a", "b", "c"):
        for lang in ("pt", "en"):
            ids = [r.id for r in records if r.facts == (fact,) and r.lang == lang]
            per_fold = [sum(folds[i] == k for i in ids) for k in range(4)]
            n = len(ids)
            assert all(c >= 1 for c in per_fold), "every teacher is unseen on part of every fact"
            assert max(per_fold) - min(per_fold) <= 2, (fact, lang, per_fold)
            for k in range(4):  # each teacher still trains on about 3/4 of the questions of the fact
                assert (n - per_fold[k]) / n >= 0.7
    extras = [i for i in folds if "-x" in i and i.startswith("a-pt")]
    assert sorted(folds[i] for i in extras) == [0, 1, 2, 3], "'-xNN' extras are their own groups, spread out"
    multi = [folds[r.id] for r in records if r.kind == "multi"]
    assert len(set(multi)) == 4, "a multi-fact item is stratified too"
    assert set(teacher_script.assign_folds(big, 1).values()) == {0}


def test_each_teacher_trains_without_its_fold(big):
    folds = teacher_script.assign_folds(big, 4, seed=0)
    full = teacher_script.training_pairs(big)
    assert teacher_script.training_pairs(big, folds, None) == full, "no hold: today's pairs"
    texts = {r.id: "query: " + r.q for r in big.split("train") if r.facts}
    for k in range(4):
        pairs = teacher_script.training_pairs(big, folds, k)
        queries = {a for a, _ in pairs}
        held = {texts[i] for i, f in folds.items() if f == k}
        assert held and not held & queries and len(pairs) < len(full)
        assert queries == {texts[i] for i, f in folds.items() if f != k}


def test_every_row_is_scored_once_by_a_teacher_that_did_not_see_it(big):
    folds = teacher_script.assign_folds(big, 4, seed=0)
    asked: list[set[str]] = [set() for _ in range(4)]

    def encoder(k):
        def encode(texts):
            asked[k].update(t for t in texts if t.startswith("query: "))
            return fake_encode(texts)
        return encode

    rows = teacher_script.score_cross_fitted(big, [encoder(k) for k in range(4)], folds, k=3)
    records = [r for r in big.split("train") if r.facts]
    assert [row["id"] for row in rows] == [r.id for r in records], "once each, in the order of the split"
    for row, r in zip(rows, records, strict=True):
        k = row["fold"]
        assert k == folds[r.id]
        assert "query: " + r.q in asked[k]
        assert all("query: " + r.q not in asked[o] for o in range(4) if o != k), "no other teacher scored it"
        seen_by_teacher = {a for a, _ in teacher_script.training_pairs(big, folds, k)}
        assert "query: " + r.q not in seen_by_teacher, "the scoring teacher never trained on the question"
    # the rows load like any other teacher directory
    out = Path(big.path).parent / "cf"
    teacher_script.write_scores(out, rows)
    assert load_teacher(out, big).coverage == {"questions": len(records), "of": len(records)}


def test_the_gold_mass_diagnostic_shows_whether_targets_are_one_hot(big):
    def memoriser(texts):  # puts every question exactly on its gold fact: one-hot targets
        vecs = np.zeros((len(texts), 8), dtype=np.float32)
        for i, t in enumerate(texts):
            key = next((j for j, f in enumerate(("a", "b", "c")) if f" {f} " in " " + t.casefold() + " "), 0)
            vecs[i, key] = 1.0
        return vecs

    sharp = teacher_script.gold_diagnostic(teacher_script.score_rows(big, memoriser, k=3))
    blurred = teacher_script.gold_diagnostic(teacher_script.score_rows(big, fake_encode, k=3))
    assert sharp["temperature"] == 0.05 and sharp["mean_gold_mass"] > 0.99
    assert 0 < blurred["mean_gold_mass"] < sharp["mean_gold_mass"] and 0 <= blurred["gold_first"] <= 1
    assert teacher_script.gold_diagnostic([]) == {"n": 0}
    per_fold = [{"val": {"n": 6, "recall@1": 0.5}}, {"val": {"n": 6, "recall@1": 0.7}}]
    assert teacher_script.mean_recall(per_fold) == {"val": {"n": 6, "recall@1": 0.6}}


def test_the_kl_averages_only_over_rows_with_a_gold_and_a_teacher_negative():
    q = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    d = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    t = targets([[True, True, False], [True, False, False]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    two = distillation_loss(q[:1], d, targets([[True, True, False]], [[0.0, 0.0, 0.0]]), 1.0, 1.0)
    assert two > 0
    # the second row has only the gold document: its KL is 0 by construction and it must not dilute the mean
    assert distillation_loss(q, d, t, 1.0, 1.0) == pytest.approx(float(two), abs=1e-6)
    only_gold = targets([[True, False, False]], [[0.0, 0.0, 0.0]])
    assert distillation_loss(q[:1], d, only_gold, 1.0, 1.0) == 0


def test_the_teacher_revision_comes_from_the_config_or_the_snapshot_folder():
    from types import SimpleNamespace

    def model(**config):
        return [SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(**config)))]

    commit = "d128750597153bb5987e10b1c3493a34e5a4502a"
    assert teacher_script._revision(model(_commit_hash=commit, name_or_path="x")) == commit
    snapshot = f"/cache/hub/models--intfloat--multilingual-e5-base/snapshots/{commit}/"
    assert teacher_script._revision(model(_commit_hash=None, name_or_path=snapshot)) == commit
    assert teacher_script._revision(model(_commit_hash=None, name_or_path="runs/teacher/fold-0")) is None
    assert teacher_script._revision(None) is None
