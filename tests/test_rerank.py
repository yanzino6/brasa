"""The re-ranking head (brasa.rerank): sequences, loss, negatives, the quantised scorer and the frozen probe."""

from __future__ import annotations

import json
import random

import pytest
import torch
from conftest import small_dataset

from brasa.config import BOS, PAD, SEP, GPTConfig, Q
from brasa.data import fold_of, fold_retrievers, load_dataset, tokenizer_texts
from brasa.distill import TeacherEntry
from brasa.encoder import embed
from brasa.fixtures import random_model
from brasa.rerank import (
    RerankConfig,
    Reranker,
    RerankHead,
    _batch_rows,
    batch_loss,
    candidate_pools,
    head_to_section,
    load_rerank_head,
    make_rerank_batch,
    negative_quotas,
    pick_negatives,
    probe,
    rerank_ids,
    rerank_loss,
    rerank_prefix,
    rerank_rows,
    rerank_suffix,
    rerank_val_report,
    save_head,
    score_matrix,
)
from brasa.retrieval import Bm25Retriever, decode_rerank
from brasa.tokenizer import BPETokenizer


@pytest.fixture()
def data(tmp_path):
    return load_dataset(small_dataset(tmp_path / "data"))


@pytest.fixture()
def tok(data):
    return BPETokenizer.train(tokenizer_texts(data), 320)


@pytest.fixture()
def model(tok):
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=96, n_layer=2, n_head=4, d_model=32)
    return random_model(cfg, seed=1)


def rr_config(**over) -> RerankConfig:
    base = dict(k_train=5, batch=8, folds=2, fold_top=4, negatives="folds:2,siblings:1,teacher:1",
                max_question_tokens=12, max_fact_tokens=20, noise_prob=0.3)
    return RerankConfig(**{**base, **over})


class StubTeacher:
    """What load_teacher gives the reranker: .get(q, lang).ranked."""

    def __init__(self, ranked: dict[str, list[str]]):
        self.ranked = ranked

    def get(self, q, lang):
        return TeacherEntry(tuple(self.ranked[q]), {}) if q in self.ranked else None


def test_the_sequence_is_question_first_and_truncated(tok):
    cfg = rr_config(max_question_tokens=5, max_fact_tokens=6)
    s = tok.special_ids
    long_q, long_f = "word " * 30, "other " * 30
    prefix, suffix = rerank_prefix(tok, long_q, cfg), rerank_suffix(tok, long_f, cfg)
    assert prefix[:2] == [s[BOS], s[Q]] and prefix[-1] == s[SEP] and len(prefix) == 2 + 5 + 1
    assert suffix[-1] == s[SEP] and len(suffix) == 6 + 1
    assert prefix[2:-1] == tok.encode(long_q)[:5]
    assert rerank_ids(tok, long_q, long_f, cfg) == prefix + suffix
    short = rerank_ids(tok, "Onde?", "Aqui.", cfg)
    assert short == [s[BOS], s[Q], *tok.encode("Onde?"), s[SEP], *tok.encode("Aqui."), s[SEP]]
    # the candidates of a question share the prefix
    prefix = rerank_prefix(tok, "Onde?", cfg)
    assert rerank_ids(tok, "Onde?", "a", cfg)[: len(prefix)] == prefix


def test_the_head_starts_at_zero_and_the_loss_has_a_null_column():
    head = RerankHead(8)
    assert torch.all(head.weight == 0) and float(head.bias.detach()) == 0.0
    assert head(torch.randn(5, 8)).shape == (5,)
    scores = torch.zeros(2, 4)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    loss = rerank_loss(scores, torch.tensor([0, 4]), mask, null=True)  # 4 = the null column
    assert float(loss) == pytest.approx(torch.log(torch.tensor(5.0)).item())  # uniform over 4 + null
    assert float(rerank_loss(scores, torch.tensor([0, 3]), mask, null=False)) == pytest.approx(
        torch.log(torch.tensor(4.0)).item())
    with pytest.raises(ValueError, match="null"):
        rerank_loss(scores, torch.tensor([0, 4]), mask, null=False)


def test_the_loss_masks_other_gold_facts_and_trains_the_head():
    head = RerankHead(6)
    h = torch.randn(2, 3, 6)
    mask = torch.tensor([[False, False, True], [False, False, False]])  # row 0's third column is another gold fact
    scores = head(h.view(-1, 6)).view(2, 3)
    loss = rerank_loss(scores, torch.tensor([0, 3]), mask, null=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert head.linear.weight.grad is not None and float(head.linear.weight.grad.abs().sum()) > 0
    # a masked column does not move the loss, in value or in gradient (a finite mask, so no nan)
    a = torch.tensor([[1.0, 0.5, 9.0]], requires_grad=True)
    b = torch.tensor([[1.0, 0.5, -9.0]], requires_grad=True)
    m = torch.tensor([[False, False, True]])
    la, lb = rerank_loss(a, torch.tensor([0]), m), rerank_loss(b, torch.tensor([0]), m)
    assert float(la.detach()) == pytest.approx(float(lb.detach()))
    la.backward()
    assert torch.isfinite(a.grad).all() and float(a.grad[0, 2]) == 0.0
    # a confident right score gives a small loss, a confident wrong one a large loss
    good = rerank_loss(torch.tensor([[8.0, -8.0]]), torch.tensor([0]), torch.zeros(1, 2, dtype=torch.bool))
    bad = rerank_loss(torch.tensor([[-8.0, 8.0]]), torch.tensor([0]), torch.zeros(1, 2, dtype=torch.bool))
    assert float(good) < 0.01 < 1 < float(bad)


def test_score_matrix_puts_the_scores_in_their_rows():
    mask = torch.tensor([[False, False, False], [False, True, True]])
    flat = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    m = score_matrix(flat, mask)
    assert m.tolist() == [[1.0, 2.0, 3.0], [4.0, 0.0, 0.0]]
    m.sum().backward()
    assert flat.grad.tolist() == [1.0] * 4


def test_negative_quotas_are_parsed_strictly():
    assert negative_quotas("folds:4,siblings:2,teacher:1") == [("folds", 4), ("siblings", 2), ("teacher", 1)]
    assert negative_quotas("") == []
    for bad in ("folds", "bm25:2", "folds:x"):
        with pytest.raises(ValueError):
            negative_quotas(bad)


def test_picking_negatives_draws_every_source_and_never_gold():
    pool = {"folds": ["f1", "f2", "f3", "g"], "siblings": ["s1", "s2", "g"], "teacher": ["t1", "g"]}
    quotas = negative_quotas("folds:2,siblings:1,teacher:1")
    seen = set()
    for seed in range(40):
        got = pick_negatives(random.Random(seed), quotas, pool, ("g",), ["g", "r1", "r2"], 4)
        ids = [f for f, _ in got]
        assert len(ids) == 4 == len(set(ids)) and "g" not in ids
        assert [src for _, src in got].count("teacher") == 1
        seen |= {src for _, src in got}
    assert seen == {"folds", "siblings", "teacher"}
    # a shortfall is filled from the folds, then the siblings, then random facts
    got = pick_negatives(random.Random(0), quotas, {"folds": ["f1"]}, ("g",), ["g", "r1", "r2", "r3"], 4)
    assert [s for _, s in got] == ["folds", "random", "random", "random"] and "g" not in [f for f, _ in got]
    # more quota than rows wanted is cut, never exceeded
    assert len(pick_negatives(random.Random(0), negative_quotas("folds:9"), pool, ("g",), ["g"], 2)) == 2


def test_a_batch_is_a_pure_function_of_seed_and_step_and_never_has_gold_as_negative(data, tok):
    cfg = rr_config()
    teacher = StubTeacher({r.q: [f for f in data.facts if f not in r.facts][:3] for r in data.split("train")})
    pools = candidate_pools(data, cfg, "flat", teacher)
    rows = rerank_rows(data)
    assert sum(1 for r in rows if r[1] is None) == 2  # the two training out-of-scope questions
    a = make_rerank_batch(rows, data, pools, tok, cfg, 3)
    b = make_rerank_batch(rows, data, pools, tok, cfg, 3)
    assert a[0] == b[0] and a[1].tolist() == b[1].tolist() and a[2].equal(b[2]) and a[3] == b[3]
    assert a[0] != make_rerank_batch(rows, data, pools, tok, cfg, 4)[0]
    assert a[0] != make_rerank_batch(rows, data, pools, tok, rr_config(seed=1), 3)[0]
    sequences, positive, mask, n_cand = a
    assert len(sequences) == sum(n_cand) and mask.shape == (len(n_cand), max(n_cand))
    assert (~mask).sum(1).tolist() == n_cand
    # the same texts as the rows say: gold first, never a gold fact among the negatives
    sources = set()
    for step in range(60):
        for row in _batch_rows(rows, data, pools, cfg, step):
            negatives = row["facts"][1:] if row["gold"] else row["facts"]
            assert not set(row["golds"]) & set(negatives) and len(set(row["facts"])) == len(row["facts"])
            sources |= set(row["sources"][1:] if row["gold"] else row["sources"])
    assert sources >= {"folds", "siblings", "teacher"}
    # the sequence of the first candidate of a row with a fact is its gold fact's text
    for i, row in enumerate(_batch_rows(rows, data, pools, cfg, 3)):
        if row["gold"]:
            first = sum(n_cand[:i])
            assert sequences[first] == rerank_ids(tok, row["q"], data.facts[row["gold"]].text(row["lang"]), cfg)
            assert positive[i] == 0
        else:
            assert positive[i] == mask.shape[1]


def test_gold_never_enters_a_row_as_a_negative_for_multi_fact_questions(tmp_path):
    from conftest import write_dataset

    facts = [{"id": f"f{i}", "topic": "t", "subtopic": "", "kind": "statement", "pt": f"fato {i}", "en": f"fact {i}",
              "importance": 1, "caveat": None} for i in range(6)]
    qa = [{"id": f"m{n}", "lang": "en", "q": f"What about one and two ({n})?", "a": "x", "facts": ["f0", "f1"],
           "kind": "multi", "split": "train", "key_spans": []} for n in range(6)]
    data = load_dataset(write_dataset(tmp_path / "d", facts, qa))
    cfg = rr_config(k_train=5, folds=2)
    pools = candidate_pools(data, cfg, "flat")
    for key, pool in pools.items():
        assert not ({"f0", "f1"} & {f for ids in pool.values() for f in ids}), key
    rows = rerank_rows(data)
    assert len(rows) == 12  # one row per (question, gold fact)
    for step in range(30):
        for row in _batch_rows(rows, data, pools, cfg, step):
            assert not ({"f0", "f1"} & set(row["facts"][1:])) and row["golds"] == ["f0", "f1"]


def test_the_pool_of_a_question_comes_from_an_index_that_never_saw_it(data):
    cfg = rr_config(folds=3)
    trained: list[set[str]] = []  # per fold index: the training questions it was built from
    calls: list[tuple[int, str]] = []

    class Spy:
        def __init__(self, i, inner):
            self.i, self.inner = i, inner

        def search(self, q, k=4, lang=None):
            calls.append((self.i, q))
            return self.inner.search(q, k, lang)

    def make(skip):
        trained.append({r.q for r in data.split("train") if not skip(r)})
        return Bm25Retriever.from_dataset(data, skip=skip, layout="flat")

    spies = [Spy(i, r) for i, r in enumerate(fold_retrievers(data, cfg.folds, make))]
    pools = candidate_pools(data, cfg, "flat", retrievers=spies)
    assert {(r.q, r.lang) for r in data.split("train")} == set(pools)
    assert len(calls) == len(pools)
    by_q = {r.q: r for r in data.split("train")}
    for i, q in calls:
        assert i == fold_of(by_q[q].id, cfg.folds), "searched in the index of its own fold"
        assert q not in trained[i], "and that index never saw the question"
    # no validation or test question is ever looked up or indexed
    held_out = {r.q for r in data.split("val") + data.split("test")} - {r.q for r in data.split("train")}
    assert not held_out & {q for _, q in calls} and not held_out & set().union(*trained)


def test_teacher_pools_use_the_teachers_ranking_without_gold(data):
    cfg = rr_config()
    train = [r for r in data.split("train") if r.facts]
    teacher = StubTeacher({r.q: ["pet", r.facts[0], "mail", "study"] for r in train})
    pools = candidate_pools(data, cfg, "flat", teacher)
    for r in train:
        got = pools[(r.q, r.lang)]["teacher"]
        assert r.facts[0] not in got and got == [f for f in ["pet", "mail", "study"] if f != r.facts[0]]
    assert all(p["teacher"] == [] for p in candidate_pools(data, cfg, "flat").values())
    # questions without facts have the plain top of their fold and nothing else
    oos = next(r for r in data.split("train") if not r.facts)
    pool = candidate_pools(data, cfg, "flat", teacher)[(oos.q, oos.lang)]
    assert pool["siblings"] == [] and pool["teacher"] == []


def test_the_reranker_scores_with_the_quantised_head_close_to_the_float_one(data, tok, model):
    cfg = rr_config()
    torch.manual_seed(2)
    head = RerankHead(32)
    with torch.no_grad():
        head.linear.weight.copy_(torch.randn(1, 32))
        head.linear.bias.fill_(0.3)
    retriever = Bm25Retriever.from_dataset(data)
    reranker = Reranker.from_head(model, tok, head, cfg, {"weight": 2.0, "retriever_weight": 1.0, "kind": "score"},
                                  device="cpu")
    items = [(r.q, retriever.search(r.q, 4)) for r in data.split("val")[:6]]
    got = reranker.score_many(items)
    for (q, hits), scores in zip(items, got, strict=True):
        ids = [rerank_ids(tok, q, h.text, reranker.cfg) for h in hits]
        with torch.no_grad():
            expected = head(embed(model, ids, tok.special_ids[PAD], "cpu", "last")).tolist()
        assert len(scores) == len(hits)
        assert scores == pytest.approx(expected, abs=1e-4)
    assert reranker.scores(*items[0]) == got[0]  # cached, and the same answer
    assert len(reranker._cache) == len({(q, h.text) for q, hits in items for h in hits})
    dec = decode_rerank(head_to_section(head, cfg, {"weight": 2.0}))
    assert dec["decoding"]["weight"] == 2.0 and dec["pooling"] == "last" and dec["dim"] == 32
    assert dec["max_question_tokens"] == 12 and dec["max_fact_tokens"] == 20


def test_the_probe_lowers_the_loss_and_the_head_round_trips(data, tok, model, tmp_path):
    cfg = rr_config(k_train=5, batch=12, noise_prob=0.3)
    pools = candidate_pools(data, cfg, "flat")
    head, losses = probe(model, tok, data, pools, cfg, "cpu", steps=120, lr=3e-2)
    assert len(losses) == 120 and all(torch.isfinite(torch.tensor(losses)))
    first, last = sum(losses[:20]) / 20, sum(losses[-20:]) / 20
    assert last < first - 0.1, (first, last)
    assert all(not p.requires_grad for p in model.parameters()), "the network stays frozen"
    assert float(head.weight.detach().abs().sum()) > 0
    # saved next to a run, found again; absent otherwise
    assert load_rerank_head(tmp_path, "last") is None
    save_head(tmp_path / "rerank_head.pt", head, cfg)
    loaded, saved_cfg = load_rerank_head(tmp_path, "last")
    assert torch.equal(loaded.weight, head.weight) and saved_cfg["k_train"] == 5
    # a checkpoint's own head wins over the probe file
    other = RerankHead(32)
    torch.save({"rerank_head": other.state_dict()}, tmp_path / "ckpt_last.pt")
    assert float(load_rerank_head(tmp_path, "last")[0].weight.detach().abs().sum()) == 0.0
    # a checkpoint without a head falls back to the probe file
    torch.save({"model": {}}, tmp_path / "ckpt_best.pt")
    assert torch.equal(load_rerank_head(tmp_path, "best")[0].weight, head.weight)
    # an explicit source never falls back to the other one, and says which head it found
    from brasa.rerank import head_sha256, load_rerank_head_info

    assert float(load_rerank_head(tmp_path, "last", "joint")[0].weight.detach().abs().sum()) == 0.0
    assert torch.equal(load_rerank_head(tmp_path, "last", "probe")[0].weight, head.weight)
    assert load_rerank_head(tmp_path, "best", "joint") is None
    info = load_rerank_head_info(tmp_path, "last")
    assert info["source"] == "joint" and info["sha256"] == head_sha256(other)
    assert load_rerank_head_info(tmp_path, "best")["source"] == "probe"
    assert load_rerank_head_info(tmp_path, "last", "probe")["sha256"] == head_sha256(head) != info["sha256"]
    with pytest.raises(ValueError, match="unknown re-ranking head source"):
        load_rerank_head(tmp_path, "last", "both")


def test_batch_loss_trains_the_network_unless_it_is_frozen(data, tok):
    cfg = rr_config()
    model = random_model(GPTConfig(vocab_size=tok.vocab_size, block_size=96, n_layer=1, n_head=2, d_model=16), seed=3)
    head = RerankHead(16)
    with torch.no_grad():
        head.linear.weight.normal_()
    batch = make_rerank_batch(rerank_rows(data), data, candidate_pools(data, cfg, "flat"), tok, cfg, 0)
    batch_loss(model, head, batch, tok.special_ids[PAD], "cpu", "last", True).backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.parameters())
    model.zero_grad()
    batch_loss(model, head, batch, tok.special_ids[PAD], "cpu", "last", True, frozen=True).backward()
    assert all(p.grad is None for p in model.parameters())


def test_the_validation_report_counts_the_golds_found_and_ranked_first(data, tok, model):
    cfg = rr_config(k_train=4, eval_n=5)
    retriever = Bm25Retriever.from_dataset(data)
    head = RerankHead(32)  # all candidates tie: the retriever's order stays
    report = rerank_val_report(model, head, tok, data, retriever, cfg, "cpu")
    assert report["n"] == 5 and set(report) == {"n", "cand_hit", "retriever_top1", "rerank_top1"}
    assert report["rerank_top1"] == report["retriever_top1"] <= report["cand_hit"] <= 1.0
    full = rerank_val_report(model, head, tok, data, retriever, rr_config(eval_n=400), "cpu")
    assert full["n"] == len([r for r in data.split("val") if len(r.facts) == 1])


def test_the_probe_command_writes_the_head_and_the_run_json(data, tok, tmp_path):
    from brasa import rerank
    from brasa.train import save_checkpoint

    run = tmp_path / "run"
    run.mkdir()
    model = random_model(GPTConfig(vocab_size=tok.vocab_size, block_size=96, n_layer=1, n_head=2, d_model=16), seed=4)
    save_checkpoint(run / "ckpt_last.pt", model=model.state_dict(), config=model.describe())
    tok.save(run / "tokenizer.json")
    lexical = Bm25Retriever.from_dataset(data)
    lexical.save(run / "retrieval.json")
    (run / "run.json").write_text(json.dumps({"train_config": {"data_dir": str(tmp_path / "data"), "index": "flat",
                                                                "seed": 0}}), encoding="utf-8")
    out = rerank.main(["--probe", str(run), "--steps", "6", "--batch", "4", "--k-train", "4", "--folds", "2",
                       "--negatives", "folds:2,siblings:1", "--device", "cpu", "--eval-n", "6"])
    assert out["mode"] == "probe" and out["val"]["n"] == 6 and out["teacher"] is None
    saved = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert saved["rerank"]["config"]["k_train"] == 4 and saved["train_config"]["index"] == "flat"
    assert load_rerank_head(run, "last") is not None
