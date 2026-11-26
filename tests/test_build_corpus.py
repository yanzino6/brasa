"""scripts/build_corpus.py: the split of the teacher's questions and the knowledge-base size ablation."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_corpus.py"
spec = importlib.util.spec_from_file_location("build_corpus", SCRIPT)
build_corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_corpus)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture()
def source(tmp_path) -> Path:
    """Three facts of importance 3, 4 and 5; 14 questions each per language; one two-fact question; one refusal."""
    root = tmp_path / "src"
    facts = [{"id": f"f{i}", "topic": "t", "subtopic": "s", "kind": "fact", "importance": imp,
              "pt": f"O fato {i} usa n8n e tem {i}0 itens.", "en": f"Fact {i} uses n8n and has {i}0 items."}
             for i, imp in ((1, 3), (2, 4), (3, 5))]
    write_jsonl(root / "kb" / "facts.jsonl", facts)
    topics = [{"slug": "t", "title_pt": "T", "title_en": "T", "aliases": []}]
    (root / "kb" / "topics.json").write_text(json.dumps(topics))
    write_jsonl(root / "qa-src" / "facts.jsonl", [
        {"f": f["id"], "pt": [f"pergunta {n} sobre {f['id']}?" for n in range(14)],
         "en": [f"question {n} about {f['id']}?" for n in range(14)]} for f in facts])
    write_jsonl(root / "qa-src" / "multi.jsonl", [
        {"id": "m1", "facts": ["f1", "f2"], "pt": [f"junta {n}?" for n in range(8)],
         "en": [f"both {n}?" for n in range(8)]},
        {"id": "m2", "facts": ["f2", "f3"], "pt": [f"soma {n}?" for n in range(8)],
         "en": [f"sum {n}?" for n in range(8)]}])
    write_jsonl(root / "qa-src" / "oos.jsonl", [
        {"cat": "oos", **{lang: {"train": [f"{lang} off {n}" for n in range(3)], "val": [f"{lang} off v"],
                                 "test": [f"{lang} off t1", f"{lang} off t2"]} for lang in ("pt", "en")}}])
    write_jsonl(root / "qa-src" / "chitchat.jsonl", [
        {"cat": "greeting", **{lang: {"train": [f"{lang} hi {n}" for n in range(3)], "val": [f"{lang} hi v"],
                                      "test": [f"{lang} hi t"], "final": [f"{lang} hi f"]} for lang in ("pt", "en")}}])
    (root / "qa-src" / "canonical.json").write_text(json.dumps(
        {"greeting": {"pt": "Oi!", "en": "Hi!"}, "oos": {"pt": "Não sei.", "en": "I do not know."}}))
    return root


def test_positions_decide_the_split_and_held_out_phrasings_are_new(source):
    files, stats = build_corpus.build(source, 11, seed=1)
    facts = files["facts"]
    by_split = {s: [r for r in facts if r["split"] == s] for s in ("train", "val", "test", "final")}
    assert len(by_split["val"]) == len(by_split["test"]) == len(by_split["final"]) == 3 * 2
    plain = [r for r in by_split["train"] if not r["id"].endswith("-w")]
    assert len(plain) == 3 * 2 * 11 and len(by_split["train"]) == 2 * len(plain), "every training question once wrapped"
    assert {r["id"][-2:] for r in by_split["final"]} == {"13"} and {r["id"][-2:] for r in by_split["test"]} == {"12"}
    train_q = {build_corpus.norm(r["q"]) for r in by_split["train"]}
    assert not any(build_corpus.norm(r["q"]) in train_q for s in ("val", "test", "final") for r in by_split[s])
    assert all(r["a"] in (r["q"], *[f"O fato {i} usa n8n e tem {i}0 itens." for i in (1, 2, 3)],
                          *[f"Fact {i} uses n8n and has {i}0 items." for i in (1, 2, 3)]) for r in facts)
    # the out-of-scope source has no "final" list: every second test question becomes the untouched slice
    oos = files["oos"]
    assert sorted(r["q"] for r in oos if r["split"] == "test") == ["en off t1", "pt off t1"]
    assert sorted(r["q"] for r in oos if r["split"] == "final") == ["en off t2", "pt off t2"]
    assert stats["facts_in_kb"] == 3 and stats["min_importance"] == 0


def test_key_spans_keep_names_with_digits_whole():
    assert build_corpus.key_spans("O fato usa n8n e tem 10 itens.") == ["10", "n8n"]
    assert "8" not in build_corpus.key_spans("Automations run on n8n.")


def test_a_smaller_knowledge_base_drops_the_facts_and_every_question_that_needs_them(source, tmp_path, monkeypatch):
    files, stats = build_corpus.build(source, 11, seed=1, min_importance=4)
    assert stats["facts_in_kb"] == 2 and stats["min_importance"] == 4
    assert {fid for r in files["facts"] for fid in r["facts"]} == {"f2", "f3"}
    assert {r["id"].split("-")[0] for r in files["multi"]} == {"m2"}, "m1 needs the dropped fact f1"
    assert len(files["oos"]) == len(build_corpus.build(source, 11, seed=1)[0]["oos"]), "refusals do not depend on it"

    out = tmp_path / "small"
    monkeypatch.setattr(sys, "argv", ["build_corpus.py", "--data-dir", str(source), "--min-importance", "4",
                                      "--out", str(out)])
    build_corpus.main()
    kept = [json.loads(line) for line in (out / "kb" / "facts.jsonl").read_text().splitlines()]
    assert [f["id"] for f in kept] == ["f2", "f3"]
    assert json.loads((out / "corpus.json").read_text())["name"] == "yan-imp4"
    monkeypatch.setattr(sys, "argv", ["build_corpus.py", "--data-dir", str(source), "--min-importance", "4"])
    with pytest.raises(SystemExit):
        build_corpus.main()  # refuses to shrink the knowledge base in place


# ---- extra training paraphrases (--extra-dir) ------------------------------------------------------------------

CHECK = Path(__file__).resolve().parents[1] / "scripts" / "check_extra.py"
spec2 = importlib.util.spec_from_file_location("check_extra", CHECK)
check_extra = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(check_extra)

W = "alpha beta gamma delta"  # filler so an extra has enough words


def write_extra(root: Path, facts: list[dict] | None = None, chitchat: dict | None = None,
                drop: list[str] | None = None):
    extra = root / "qa-src" / "extra"
    (extra / "facts").mkdir(parents=True, exist_ok=True)
    if facts is not None:
        (extra / "facts" / "c1.json").write_text(json.dumps({"chunk": "c1", "items": facts}))
    if chitchat is not None:
        (extra / "chitchat.json").write_text(json.dumps(chitchat))
    if drop is not None:
        (extra / "drop.txt").write_text("".join(q + "\n" for q in drop))
    return extra


def one(source, pt=(), en=(), fact="f1"):
    """Build with a single fact's extras and return (records, stats['extra'])."""
    extra = write_extra(source, facts=[{"f": fact, "pt": list(pt), "en": list(en)}])
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    return files, stats["extra"]


def test_without_the_flag_nothing_changes(source, tmp_path, monkeypatch):
    write_extra(source, facts=[{"f": "f1", "pt": [f"{W} um {n}?" for n in range(3)], "en": []}])
    plain, with_extra = tmp_path / "plain", tmp_path / "with"
    for out, flags in ((plain, []), (with_extra, ["--extra-dir", str(source / "qa-src" / "extra")])):
        monkeypatch.setattr(sys, "argv", ["build_corpus.py", "--data-dir", str(source), "--out", str(out), *flags])
        # the second run needs the knowledge base of the first: --out copies it
        build_corpus.main()
    # a third build without the flag, to a different directory, is byte-identical to the first
    again = tmp_path / "again"
    monkeypatch.setattr(sys, "argv", ["build_corpus.py", "--data-dir", str(source), "--out", str(again)])
    build_corpus.main()
    for name in ("facts", "multi", "chitchat", "oos"):
        assert (plain / "qa" / f"{name}.jsonl").read_bytes() == (again / "qa" / f"{name}.jsonl").read_bytes()
    assert (plain / "corpus.json").read_bytes() == (again / "corpus.json").read_bytes()
    assert "extra" not in json.loads((plain / "corpus.json").read_text())["build"]
    assert json.loads((plain / "corpus.json").read_text())["training_paraphrases_per_fact_and_language"] == 11
    assert json.loads((with_extra / "corpus.json").read_text())["name"] == "yan-x"
    # the same flag-less call also matches build() with extra_dir=None
    files_a, stats_a = build_corpus.build(source, 11, seed=1)
    files_b, stats_b = build_corpus.build(source, 11, seed=1, extra_dir=None)
    assert files_a == files_b and stats_a == stats_b


def test_extras_are_unwrapped_training_records_with_the_facts_answer(source):
    files, ex = one(source, pt=[f"{W} um?", f"{W} dois?"], en=[f"{W} one?"])
    new = [r for r in files["facts"] if "-x" in r["id"]]
    assert sorted(r["id"] for r in new) == ["f1-en-x00", "f1-pt-x00", "f1-pt-x01"]
    assert all(r["split"] == "train" and r["kind"] == "single" and r["facts"] == ["f1"] for r in new)
    assert {r["a"] for r in new if r["lang"] == "pt"} == {"O fato 1 usa n8n e tem 10 itens."}
    assert all(r["key_spans"] == ["1", "10", "n8n"] for r in new)
    assert not any(r["id"].endswith("-w") and "-x" in r["id"] for r in files["facts"]), "extras are not wrapped"
    assert ex["kept"] == 3 and ex["dropped"] == {} and ex["by_kind"]["single"]["kept"] == 3
    # f1: 11 originals per language, the wrapped copies are not counted; extras make 13 pt, 12 en; f2/f3 have 11
    assert ex["train_paraphrases_median"] == 11


def test_median_counts_the_extras(source):
    extra = write_extra(source, facts=[
        {"f": f, "pt": [f"{W} {f} p{n}?" for n in range(4)], "en": [f"{W} {f} e{n}?" for n in range(2)]}
        for f in ("f1", "f2", "f3")])
    _, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["train_paraphrases_median"] == 14  # pt 15 and en 13 for every fact: median of six counts


def test_extras_ignore_k_for_the_originals_but_stay(source):
    extra = write_extra(source, facts=[{"f": "f1", "pt": [f"{W} um?"], "en": []}])
    files, stats = build_corpus.build(source, 4, seed=1, extra_dir=extra)
    assert stats["extra"]["kept"] == 1 and any(r["id"] == "f1-pt-x00" for r in files["facts"])


def test_filter_unknown_fact_wrong_type_and_length(source):
    extra = write_extra(source, facts=[
        {"f": "nope", "pt": [f"{W} um?"], "en": []},
        {"f": "f1", "pt": [f"{W} ok?", 7, "", "dois curtos", " ".join(["w"] * 21), " ".join(["w"] * 19) + " z"],
         "en": "not a list"}])
    _, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    ex = stats["extra"]
    assert ex["kept"] == 2  # "alpha beta gamma delta ok?" and the 20-word one
    assert ex["dropped"] == {"unknown_fact_or_category": 1, "wrong_type": 3, "length": 2}


def test_unknown_fact_includes_facts_below_min_importance(source):
    extra = write_extra(source, facts=[{"f": "f1", "pt": [f"{W} um?"], "en": []}])
    _, stats = build_corpus.build(source, 11, seed=1, min_importance=4, extra_dir=extra)
    assert stats["extra"]["dropped"] == {"unknown_fact_or_category": 1}


def test_filter_duplicates_of_any_split_and_of_earlier_extras(source):
    # "pergunta 3 sobre f2?" is a training question of f2, "question 12 about f1?" the test question of f1,
    # and the second one of a pair is an earlier-extra duplicate (norm ignores case and punctuation)
    _, ex = one(source, pt=["Pergunta 3 sobre f2!", f"{W} unica?", f"{W.upper()} unica"], en=["Question 12 ABOUT f1"])
    assert ex["kept"] == 1
    assert ex["dropped"] == {"duplicate": 2, "contamination_equal_held_out": 1}


def test_filter_equal_to_any_held_out_question_of_the_corpus(source):
    # a question of ANOTHER fact's validation position (f3 pos 11), and a chit-chat test question, both held out
    _, ex = one(source, pt=["pergunta 11 sobre f3?", "pt hi t"])
    assert ex["kept"] == 0 and ex["dropped"] == {"contamination_equal_held_out": 2}


def test_filter_contamination_by_opening_words_or_jaccard_within_the_same_fact(source):
    held_pt = "Qual era a linguagem usada pelo pipeline antigo"
    root = source / "qa-src" / "facts.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[0]["pt"][12] = held_pt + "?"  # f1's test question
    write_jsonl(root, rows)
    _, ex = one(source, pt=[
        "Qual era a coisa totalmente diferente de tudo?",   # same first three words as the test question
        "pipeline antigo usado pelo linguagem era Qual?",    # Jaccard 1.0 (same word set)
        "me diga a linguagem do pipeline antigo agora",     # Jaccard 5/(8+... ) = below 0.5 -> kept
        "Quem escreveu todo o código deste sistema?",       # unrelated
    ])
    assert ex["dropped"] == {"contamination_similar_held_out": 2} and ex["kept"] == 2
    # the same wording is fine for a different fact: contamination is per fact
    _, other = one(source, pt=["Qual era a coisa totalmente diferente de tudo?"], fact="f2")
    assert other["kept"] == 1


def test_contamination_needs_three_words_for_the_opening_rule(source):
    root = source / "qa-src" / "facts.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[0]["pt"][13] = "Oi tudo?"  # two words
    write_jsonl(root, rows)
    # shares both words but Jaccard is 2/7 and there is no three-word opening to compare
    _, ex = one(source, pt=["Oi tudo mais esse mundo todo ok?"])
    assert ex["kept"] == 1


def test_filter_answer_leak(source):
    # the f2 text says 20 and n8n; no f2 question (positions 0..10) mentions 20 or n8n
    _, ex = one(source, pt=[f"{W} e 20 itens?", f"{W} com n8n?", f"{W} com 77 itens?"],
                en=[f"{W} item 1?"], fact="f2")
    assert ex["dropped"] == {"answer_leak": 2}  # 20 and n8n leak; 77 is not in the fact; "1" is not in the fact text
    assert ex["kept"] == 2


def test_a_number_the_original_questions_or_the_topic_already_give_is_not_a_leak(source):
    root = source / "qa-src" / "facts.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[1]["pt"][0] = "Quantos itens tem 20 aqui?"  # an original training question of f2 already says 20
    write_jsonl(root, rows)
    topics = source / "kb" / "topics.json"
    topics.write_text(json.dumps([{"slug": "t", "title_pt": "T", "title_en": "T", "aliases": ["n8n"]}]))
    _, ex = one(source, pt=[f"{W} e 20 itens?", f"{W} com n8n?"], fact="f2")
    assert ex["kept"] == 2 and ex["dropped"] == {}


def test_filter_drop_list(source):
    extra = write_extra(source, facts=[{"f": "f1", "pt": [f"{W} um?", f"{W} dois?"], "en": []}],
                        drop=["ALPHA beta gamma delta, um!", ""])
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["dropped"] == {"drop_list": 1} and stats["extra"]["kept"] == 1
    assert [r["id"] for r in files["facts"] if "-x" in r["id"]] == ["f1-pt-x01"], "ids keep the list position"


def write_chunk(source: Path, name: str, items: list) -> Path:
    extra = source / "qa-src" / "extra"
    (extra / "facts").mkdir(parents=True, exist_ok=True)
    (extra / "facts" / name).write_text(json.dumps({"chunk": name, "items": items}))
    return extra


def test_a_fact_in_two_items_keeps_only_the_first_item_and_ids_stay_unique(source):
    # two chunk files (sorted: a.json before b.json) and a repeat inside one file
    write_chunk(source, "b.json", [{"f": "f1", "pt": [f"{W} bravo?"], "en": []}])
    extra = write_chunk(source, "a.json", [{"f": "f1", "pt": [f"{W} alfa?", f"{W} alfa dois?"], "en": []},
                                           {"f": "f1", "pt": [f"{W} repetido?"], "en": [f"{W} again?"]},
                                           {"f": "f2", "pt": [f"{W} f2?"], "en": []}])
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    ex = stats["extra"]
    assert ex["kept"] == 3 and ex["dropped"] == {"duplicate_item": 3}  # repeat in a.json (2) and b.json (1)
    ids = [r["id"] for recs in files.values() for r in recs]
    assert len(ids) == len(set(ids))
    assert sorted(r["id"] for r in files["facts"] if "-x" in r["id"]) == ["f1-pt-x00", "f1-pt-x01", "f2-pt-x00"]


def test_load_extra_marks_later_items_of_the_same_fact(source):
    write_chunk(source, "b.json", [{"f": "f1", "pt": ["x"], "en": []}])
    extra = write_chunk(source, "a.json", [{"f": "f1", "pt": [f"{W} alfa?"], "en": []}])
    cands = build_corpus.load_extra(extra)
    assert [(c["lang"], c["dup"]) for c in cands if c["q"]] == [("pt", False), ("pt", True)]


def test_load_extra_counts_files_of_the_wrong_shape_as_wrong_type(source):
    extra = write_extra(source, facts=[{"f": "f1", "pt": [f"{W} um?"], "en": []}], chitchat={"greeting": 5})
    (extra / "facts" / "list.json").write_text(json.dumps([1, 2]))       # top level is not an object
    (extra / "facts" / "noitems.json").write_text(json.dumps({"items": "x"}))
    _, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["kept"] == 1 and stats["extra"]["dropped"] == {"wrong_type": 3}
    (extra / "chitchat.json").write_text(json.dumps(["greeting"]))
    _, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["dropped"] == {"wrong_type": 3}


def test_contamination_also_looks_at_held_out_multi_fact_questions_of_the_fact(source):
    root = source / "qa-src" / "multi.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    # m1 (f1 + f2) validation question
    rows[0]["pt"][build_corpus.MULTI_VAL_AT] = "Qual foi o primeiro sistema escrito antigamente por ele?"
    write_jsonl(root, rows)
    near = "Qual foi o primeiro robo construido por Yan?"  # same first three words
    _, ex1 = one(source, pt=[near], fact="f1")
    _, ex2 = one(source, pt=[near], fact="f2")
    _, ex3 = one(source, pt=[near], fact="f3")  # m2 needs f2 and f3, not this question: f3 is not affected
    assert ex1["dropped"] == {"contamination_similar_held_out": 1}
    assert ex2["dropped"] == {"contamination_similar_held_out": 1}
    assert ex3["kept"] == 1


def test_a_multi_fact_training_question_is_not_held_out(source):
    root = source / "qa-src" / "multi.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[0]["pt"][0] = "Qual foi o primeiro sistema escrito antigamente por ele?"  # position 0: training
    write_jsonl(root, rows)
    _, ex = one(source, pt=["Qual foi o primeiro robo construido por Yan?"], fact="f1")
    assert ex["kept"] == 1


def test_the_answer_leak_test_uses_the_originals_of_this_build(source):
    # f2's training question 8 gives away "20": with --k 11 it is an original, with --k 4 it is not in training
    root = source / "qa-src" / "facts.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[1]["pt"][8] = "Quantos itens tem 20 aqui?"
    write_jsonl(root, rows)
    extra = write_extra(source, facts=[{"f": "f2", "pt": [f"{W} e 20 itens?"], "en": []}])
    assert build_corpus.build(source, 11, seed=1, extra_dir=extra)[1]["extra"]["kept"] == 1
    assert build_corpus.build(source, 4, seed=1, extra_dir=extra)[1]["extra"]["dropped"] == {"answer_leak": 1}


def test_chitchat_extras(source):
    extra = write_extra(source, chitchat={
        "greeting": {"pt": ["Fala, parceiro", "Oi", "pt hi 1", "pt hi v"], "en": ["Yo", " ".join(["w"] * 21)]},
        "thanks": {"pt": ["valeu"], "en": []},        # a category this corpus does not have
        "greeting-": {"pt": ["hey"], "en": []}})
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    ex = stats["extra"]
    new = [r for r in files["chitchat"] if "-x" in r["id"]]
    assert sorted(r["id"] for r in new) == ["greeting-en-train-x000", "greeting-pt-train-x000",
                                            "greeting-pt-train-x001"]
    assert all(r["kind"] == "chitchat" and r["split"] == "train" and r["facts"] == [] and r["key_spans"] == []
               for r in new)
    assert {r["a"] for r in new if r["lang"] == "pt"} == {"Oi!"}
    assert ex["dropped"] == {"duplicate": 1, "contamination_equal_held_out": 1, "length": 1,
                             "unknown_fact_or_category": 2}
    assert ex["by_kind"]["chitchat"]["kept"] == 3 and ex["kept"] == 3
    assert not any(r["id"].endswith("-w") and "-x" in r["id"] for r in files["chitchat"])


def test_chitchat_extras_are_checked_against_their_own_categorys_held_out(source):
    # a chit-chat category with its own held-out wording: a similar extra is dropped there, kept elsewhere
    root = source / "qa-src" / "chitchat.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    for lang in ("pt", "en"):
        rows[0][lang]["val"] = ["bom dia meu amigo querido" if lang == "pt" else "good day my dear friend"]
    write_jsonl(root, rows)
    extra = write_extra(source, chitchat={"greeting": {"pt": ["bom dia meu caro colega"], "en": []}})
    _, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["dropped"] == {"contamination_similar_held_out": 1}


def test_main_writes_the_x_suffix_and_the_median(source, tmp_path, monkeypatch):
    extra = write_extra(source, facts=[
        {"f": f, "pt": [f"{W} {f} p{n}?" for n in range(2)], "en": []} for f in ("f1", "f2", "f3")])
    out = tmp_path / "x"
    monkeypatch.setattr(sys, "argv", ["build_corpus.py", "--data-dir", str(source), "--out", str(out),
                                      "--extra-dir", str(extra), "--min-importance", "4"])
    build_corpus.main()
    corpus = json.loads((out / "corpus.json").read_text())
    assert corpus["name"] == "yan-imp4-x"
    assert corpus["build"]["extra"]["kept"] == 4  # f1 is below the importance
    assert corpus["training_paraphrases_per_fact_and_language"] == corpus["build"]["extra"]["train_paraphrases_median"]


# ---- multi-fact extras (extra/multi/*.json) ---------------------------------------------------------------------

def write_multi(source: Path, items: list, name: str = "c1.json") -> Path:
    extra = source / "qa-src" / "extra"
    (extra / "multi").mkdir(parents=True, exist_ok=True)
    (extra / "multi" / name).write_text(json.dumps({"chunk": name, "items": items}))
    return extra


def set_multi(source: Path, item: str, lang: str, pos: int, text: str) -> None:
    root = source / "qa-src" / "multi.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    next(r for r in rows if r["id"] == item)[lang][pos] = text
    write_jsonl(root, rows)


def multi_one(source, pt=(), en=(), item="m1", min_importance=0):
    extra = write_multi(source, [{"id": item, "pt": list(pt), "en": list(en)}])
    files, stats = build_corpus.build(source, 11, seed=1, min_importance=min_importance, extra_dir=extra)
    return files, stats["extra"]


def test_multi_extras_are_unwrapped_training_records_with_the_items_facts_and_answer(source):
    files, ex = multi_one(source, pt=[f"{W} junto?", f"{W} dois?"], en=[f"{W} both?"])
    new = [r for r in files["multi"] if "-x" in r["id"]]
    assert sorted(r["id"] for r in new) == ["m1-en-x00", "m1-pt-x00", "m1-pt-x01"]
    assert all(r["split"] == "train" and r["kind"] == "multi" and r["facts"] == ["f1", "f2"] for r in new)
    originals = {r["lang"]: r for r in files["multi"] if r["id"] in ("m1-pt-00", "m1-en-00")}
    assert all(r["a"] == originals[r["lang"]]["a"] and r["key_spans"] == originals[r["lang"]]["key_spans"] for r in new)
    assert {r["a"] for r in new if r["lang"] == "pt"} == {
        "O fato 1 usa n8n e tem 10 itens. O fato 2 usa n8n e tem 20 itens."}
    assert not any(r["id"].endswith("-w") and "-x" in r["id"] for r in files["multi"]), "extras are not wrapped"
    assert ex["kept"] == 3 and ex["dropped"] == {} and ex["by_kind"]["multi"] == {"kept": 3, "dropped": {}}
    assert "single" not in ex["by_kind"]
    ids = [r["id"] for recs in files.values() for r in recs]
    assert len(ids) == len(set(ids))


def test_multi_extras_leave_the_other_files_alone(source):
    plain, _ = build_corpus.build(source, 11, seed=1)
    files, _ = multi_one(source, pt=[f"{W} junto?"])
    for name in ("facts", "chitchat", "oos"):
        assert files[name] == plain[name]
    assert files["multi"][:len(plain["multi"])] == plain["multi"], "originals first, unchanged"


def test_an_empty_or_missing_multi_folder_changes_nothing(source):
    facts_extra = write_extra(source, facts=[{"f": "f1", "pt": [f"{W} um?"], "en": []}])
    base_files, base_stats = build_corpus.build(source, 11, seed=1, extra_dir=facts_extra)
    (facts_extra / "multi").mkdir()
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=facts_extra)
    assert files == base_files and stats == base_stats and "multi" not in stats["extra"]["by_kind"]


def test_multi_filter_unknown_item_wrong_type_and_length(source):
    extra = write_multi(source, [
        {"id": "nope", "pt": [f"{W} um?"], "en": []},
        {"id": "f1", "pt": [f"{W} fato?"], "en": []},   # a fact id is not a multi item id
        {"id": "m1", "pt": [f"{W} ok?", 7, "", "dois curtos", " ".join(["w"] * 26), " ".join(["w"] * 24) + " z"],
         "en": "not a list"}])
    _, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    ex = stats["extra"]
    assert ex["kept"] == 2  # the short one and the 25-word one (facts allow only 20)
    assert ex["dropped"] == {"unknown_fact_or_category": 2, "wrong_type": 3, "length": 2}
    assert ex["by_kind"]["multi"]["kept"] == 2


def test_multi_wrong_shapes_count_as_wrong_type(source):
    extra = write_multi(source, [5, {"id": 3, "pt": [], "en": []}], name="a.json")
    (extra / "multi" / "list.json").write_text(json.dumps([1]))
    (extra / "multi" / "noitems.json").write_text(json.dumps({"items": "x"}))
    _, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["kept"] == 0 and stats["extra"]["dropped"] == {"wrong_type": 4}


def test_multi_item_below_min_importance_is_unknown(source):
    _, ex = multi_one(source, pt=[f"{W} junto?"], min_importance=4)  # m1 needs f1 (importance 3)
    assert ex["kept"] == 0 and ex["dropped"] == {"unknown_fact_or_category": 1}
    assert multi_one(source, pt=[f"{W} soma?"], item="m2", min_importance=4)[1]["kept"] == 1


def test_multi_filter_duplicates_of_existing_questions_and_earlier_extras(source):
    # a training question of m1 (position 3), and its validation question (held out: not a duplicate but equal)
    set_multi(source, "m1", "pt", 3, "junta tres coisas?")
    set_multi(source, "m1", "en", build_corpus.MULTI_VAL_AT, "both of them six")
    _, ex = multi_one(source, pt=["JUNTA tres coisas!", f"{W} unica?", f"{W.upper()} unica"], en=["both of them six"])
    assert ex["kept"] == 1
    assert ex["dropped"] == {"duplicate": 2, "contamination_equal_held_out": 1}
    # a question of a single fact's training set counts as an existing question too
    assert multi_one(source, pt=["pergunta 3 sobre f1?"])[1]["dropped"] == {"duplicate": 1}


def test_multi_filter_equal_to_any_held_out_question_of_the_corpus(source):
    # the test question of ANOTHER multi item, a fact's validation question, a chit-chat test question
    set_multi(source, "m2", "pt", build_corpus.MULTI_VAL_AT + 1, "soma de sete coisas")
    _, ex = multi_one(source, pt=["soma de sete coisas?", "pergunta 11 sobre f3?", "pt hi t"])
    assert ex["kept"] == 0 and ex["dropped"] == {"contamination_equal_held_out": 3}


def test_multi_filter_contamination_is_per_multi_item(source):
    root = source / "qa-src" / "multi.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[0]["pt"][build_corpus.MULTI_VAL_AT] = "Qual era a linguagem usada pelo pipeline antigo?"  # m1 val
    rows[0]["en"][build_corpus.MULTI_VAL_AT + 1] = "What did the old pipeline run on today"  # m1 test
    write_jsonl(root, rows)
    _, ex = multi_one(source, pt=[
        "Qual era a coisa totalmente diferente de tudo?",   # same first three words as the val question
        "pipeline antigo usado pelo linguagem era Qual?",    # Jaccard 1.0
        "Quem escreveu todo o código deste sistema?"],       # unrelated
        en=["What did the old pipeline run on? Exactly today", f"{W} gamma?"])
    assert ex["dropped"] == {"contamination_similar_held_out": 3} and ex["kept"] == 2
    # the same wordings are fine for m2, even though m1 and m2 share fact f2
    _, other = multi_one(source, pt=["Qual era a coisa totalmente diferente de tudo?",
                                     "pipeline antigo usado pelo linguagem era Qual?"], item="m2")
    assert other["kept"] == 2


def test_multi_extras_do_not_see_the_held_out_questions_of_a_single_fact_as_their_group(source):
    root = source / "qa-src" / "facts.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[0]["pt"][12] = "Qual era a linguagem usada pelo pipeline antigo?"  # f1's test question
    write_jsonl(root, rows)
    _, ex = multi_one(source, pt=["Qual era a coisa totalmente diferente de tudo?"])
    assert ex["kept"] == 1  # near f1's test question, but m1 is its own group


def test_multi_filter_answer_leak_over_all_the_items_facts(source):
    # m1 = f1 + f2: its fact texts say 1, 10, n8n, 2, 20; no m1 training question mentions them
    _, ex = multi_one(source, pt=[f"{W} com 20 itens?", f"{W} com n8n?", f"{W} com 10?", f"{W} com 77?"],
                      en=[f"{W} item 3?"])
    assert ex["dropped"] == {"answer_leak": 3} and ex["kept"] == 2  # 77 and 3 are in no fact of m1
    # f3's "30" is not part of m1
    assert multi_one(source, pt=[f"{W} com 30?"])[1]["kept"] == 1


def test_multi_answer_leak_known_from_original_training_questions_or_topics(source):
    root = source / "qa-src" / "multi.jsonl"
    rows = [json.loads(line) for line in root.read_text().splitlines()]
    rows[0]["pt"][0] = "junta quantos itens 20 aqui?"   # position 0: an original training question of m1
    rows[0]["pt"][build_corpus.MULTI_VAL_AT] = "junta quantos itens 10 aqui?"  # held out: gives nothing away
    write_jsonl(root, rows)
    topics = source / "kb" / "topics.json"
    topics.write_text(json.dumps([{"slug": "t", "title_pt": "T", "title_en": "T", "aliases": ["n8n"]}]))
    _, ex = multi_one(source, pt=[f"{W} e 20 itens?", f"{W} com n8n?", f"{W} com 10 itens?"])
    assert ex["dropped"] == {"answer_leak": 1} and ex["kept"] == 2  # only 10 is still unknown


def test_multi_answer_leak_looks_at_the_topics_of_every_fact(source):
    topics = source / "kb" / "topics.json"
    facts = source / "kb" / "facts.jsonl"
    rows = [json.loads(line) for line in facts.read_text().splitlines()]
    rows[1]["topic"] = "u"  # f2 moves to a topic whose alias mentions 20
    write_jsonl(facts, rows)
    topics.write_text(json.dumps([{"slug": "t", "title_pt": "T", "title_en": "T", "aliases": ["n8n"]},
                                  {"slug": "u", "title_pt": "U", "title_en": "U", "aliases": ["vinte 20"]}]))
    _, ex = multi_one(source, pt=[f"{W} e 20 itens?", f"{W} com 10 itens?"])
    assert ex["dropped"] == {"answer_leak": 1} and ex["kept"] == 1


def test_multi_filter_drop_list(source):
    extra = write_multi(source, [{"id": "m1", "pt": [f"{W} um?", f"{W} dois?"], "en": []}])
    (extra / "drop.txt").write_text("ALPHA beta gamma delta, dois!\n")
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["dropped"] == {"drop_list": 1} and stats["extra"]["kept"] == 1
    assert [r["id"] for r in files["multi"] if "-x" in r["id"]] == ["m1-pt-x00"], "ids keep the list position"


def test_multi_item_in_two_places_keeps_the_first_in_sorted_order(source):
    write_multi(source, [{"id": "m1", "pt": [f"{W} bravo?"], "en": []}], name="b.json")
    extra = write_multi(source, [{"id": "m1", "pt": [f"{W} alfa?", f"{W} alfa dois?"], "en": []},
                                 {"id": "m1", "pt": [f"{W} repetido?"], "en": [f"{W} again?"]},
                                 {"id": "m2", "pt": [f"{W} m2?"], "en": []}], name="a.json")
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["kept"] == 3 and stats["extra"]["dropped"] == {"duplicate_item": 3}
    assert sorted(r["id"] for r in files["multi"] if "-x" in r["id"]) == ["m1-pt-x00", "m1-pt-x01", "m2-pt-x00"]
    ids = [r["id"] for recs in files.values() for r in recs]
    assert len(ids) == len(set(ids))


def test_a_fact_id_and_a_multi_item_id_with_the_same_text_are_different_groups(source):
    write_jsonl(source / "qa-src" / "multi.jsonl", [
        {"id": "f1", "facts": ["f1", "f2"], "pt": [f"x{n}?" for n in range(8)], "en": [f"y{n}?" for n in range(8)]}])
    write_multi(source, [{"id": "f1", "pt": [f"{W} multi?"], "en": []}])
    extra = write_extra(source, facts=[{"f": "f1", "pt": [f"{W} fato?"], "en": []}])
    files, stats = build_corpus.build(source, 11, seed=1, extra_dir=extra)
    assert stats["extra"]["dropped"] == {}
    assert stats["extra"]["by_kind"] == {"multi": {"kept": 1, "dropped": {}}, "single": {"kept": 1, "dropped": {}}}
    assert any(r["id"] == "f1-pt-x00" for r in files["multi"]) and any(r["id"] == "f1-pt-x00" for r in files["facts"])


def test_multi_extra_names_the_stats_and_corpus_through_main(source, tmp_path, monkeypatch):
    extra = write_multi(source, [{"id": "m2", "pt": [f"{W} soma?"], "en": [f"{W} sum?"]}])
    out = tmp_path / "x"
    monkeypatch.setattr(sys, "argv", ["build_corpus.py", "--data-dir", str(source), "--out", str(out),
                                      "--extra-dir", str(extra)])
    build_corpus.main()
    corpus = json.loads((out / "corpus.json").read_text())
    assert corpus["build"]["extra"]["by_kind"] == {"multi": {"kept": 2, "dropped": {}}}
    lines = [json.loads(line) for line in (out / "qa" / "multi.jsonl").read_text().splitlines()]
    assert {r["id"] for r in lines if "-x" in r["id"]} == {"m2-pt-x00", "m2-en-x00"}


# ---- scripts/check_extra.py core -------------------------------------------------------------------------------

def test_flag_near_duplicates_uses_cosine_within_the_same_group():
    held_groups = [("facts", "f1"), ("facts", "f2")]
    held = [[1.0, 0.0], [0.0, 1.0]]
    extra_groups = [("facts", "f1"), ("facts", "f1"), ("facts", "f2"), ("facts", "f2")]
    extra = [[3.0, 0.1],    # cos ~ 0.9994 with f1's held-out question: flagged (length does not matter)
             [1.0, 1.0],    # 0.707: kept
             [1.0, 0.0],    # identical to f1's held-out but this is f2: kept
             [0.1, 5.0]]    # f2: flagged
    assert check_extra.flag_near_duplicates(extra_groups, extra, held_groups, held, 0.92) == [0, 3]
    assert check_extra.flag_near_duplicates(extra_groups, extra, held_groups, held, 0.9999) == []
    assert check_extra.flag_near_duplicates([], [], held_groups, held) == []
    assert check_extra.flag_near_duplicates(extra_groups, extra, [], []) == []


def test_flag_near_duplicates_scales_per_group_and_keeps_the_original_order():
    n = 3000  # a 3000 x 3000 python mask would be slow; a per-group product is instant
    groups = [("facts", f"f{i}") for i in range(n)]
    vecs = [[1.0, 0.0]] * n
    near = [[1.0, 0.01] if i % 1000 == 0 else [0.0, 1.0] for i in range(n)]
    assert check_extra.flag_near_duplicates(groups, near, groups, vecs, 0.92) == [0, 1000, 2000]


def test_flag_near_duplicates_takes_the_max_over_the_group():
    held = [[0.0, 1.0], [1.0, 0.0]]
    assert check_extra.flag_near_duplicates([("facts", "f1")], [[1.0, 0.1]], [("facts", "f1")] * 2, held, 0.92) == [0]


def test_run_compares_with_held_out_multi_questions_of_the_fact_and_embeds_each_once():
    vocab = {"a": [1.0, 0.0], "a2": [0.99, 0.05], "b": [0.0, 1.0], "b2": [0.05, 0.99]}
    calls = []

    def embed(qs):
        calls.append(list(qs))
        return [vocab[q] for q in qs]

    extras = [{"file": "facts", "group": "f1", "q": "a2"}, {"file": "facts", "group": "f2", "q": "b2"},
              {"file": "facts", "group": "f3", "q": "b2"}]
    held = {("facts", "f1"): ["a", "b"], ("facts", "f2"): ["b"]}  # "b" is a multi question of f1 and f2
    assert [c["group"] for c in check_extra.run(extras, held, embed)] == ["f1", "f2"]
    assert calls[1].count("b") == 1


def test_run_embeds_with_the_given_function_and_returns_the_flagged_candidates():
    vocab = {"a": [1.0, 0.0], "a2": [0.99, 0.05], "b": [0.0, 1.0]}
    extras = [{"file": "facts", "group": "f1", "q": "a2"}, {"file": "facts", "group": "f1", "q": "b"}]
    held = {("facts", "f1"): ["a"], ("chitchat", "greeting"): ["b"]}
    flagged = check_extra.run(extras, held, lambda qs: [vocab[q] for q in qs])
    assert [c["q"] for c in flagged] == ["a2"]  # "b" is only close to a held-out question of another group


def test_collect_reads_the_held_out_questions_per_group_and_the_extras(source):
    extra = write_extra(source, facts=[{"f": "f1", "pt": [f"{W} um?", 5], "en": []}],
                        chitchat={"greeting": {"pt": ["Fala"], "en": []}})
    extras, held = check_extra.collect(source, extra)
    assert [c["q"] for c in extras] == [f"{W} um?", "Fala"]
    multi = build_corpus.build(source, 11, 0)[0]["multi"]
    multi_f1 = [r["q"] for r in multi if r["split"] != "train" and "f1" in r["facts"]]
    assert len(multi_f1) == 2 * 2  # m1 has a validation and a test question per language
    assert sorted(held[("facts", "f1")]) == sorted(
        [f"pergunta {n} sobre f1?" for n in (11, 12, 13)] + [f"question {n} about f1?" for n in (11, 12, 13)]
        + multi_f1)
    assert sorted(held[("chitchat", "greeting")]) == sorted(
        ["pt hi v", "pt hi t", "pt hi f", "en hi v", "en hi t", "en hi f"])


def test_collect_lists_the_held_out_multi_questions_per_item_and_the_multi_extras(source):
    write_multi(source, [{"id": "m1", "pt": [f"{W} junto?"], "en": []}])
    extra = source / "qa-src" / "extra"
    extras, held = check_extra.collect(source, extra)
    assert [(c["file"], c["group"]) for c in extras] == [("multi", "m1")]
    assert sorted(held[("multi", "m1")]) == sorted(["junta 6?", "junta 7?", "both 6?", "both 7?"])
    assert sorted(held[("multi", "m2")]) == sorted(["soma 6?", "soma 7?", "sum 6?", "sum 7?"])
    assert "junta 6?" in held[("facts", "f1")] and "junta 6?" in held[("facts", "f2")]


def test_run_compares_a_multi_extra_only_with_the_held_out_questions_of_its_own_item():
    vocab = {"a": [1.0, 0.0], "a2": [0.99, 0.05], "b": [0.0, 1.0]}
    extras = [{"file": "multi", "group": "m1", "q": "a2"}, {"file": "multi", "group": "m2", "q": "a2"},
              {"file": "facts", "group": "m1", "q": "a2"}]  # same name as a multi item, but the facts file
    held = {("multi", "m1"): ["a"], ("multi", "m2"): ["b"], ("facts", "f1"): ["a"]}
    flagged = check_extra.run(extras, held, lambda qs: [vocab[q] for q in qs])
    assert [(c["file"], c["group"]) for c in flagged] == [("multi", "m1")]
