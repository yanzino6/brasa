"""Teacher distillation for the learned ranking: soft targets from a fine-tuned teacher, read at training time.

scripts/teacher.py fine-tunes a public multilingual encoder on the TRAINING pairs, scores every training question
against every fact and writes a teacher directory:

    scores.jsonl   {"id", "lang", "q" (normalised question text), "facts": [top-K fact ids], "scores": [their cosines],
                    "gold": {gold fact id: cosine}}          one row per training question that has facts
    teacher.json   provenance (model, revision, data dir, epochs, seed, training pairs) and the teacher's own
                    recall on held-out questions, a reference row for the model card, never a training signal

brasa.train --distill-from DIR reads it (load_teacher) and, in the contrastive step, adds the teacher's top facts of
each question as extra documents (encoder.make_batch) and a KL term (encoder.distillation_loss) that pulls the
student's softmax over those candidates towards the teacher's. The teacher is never shipped and its weights are
never used: Brasa's own weights stay random-initialised and are trained here.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .data import Dataset


def norm_question(q: str) -> str:
    """Key of a question's text: NFKC, case-folded, whitespace collapsed."""
    return " ".join(unicodedata.normalize("NFKC", q).casefold().split())


@dataclass(frozen=True)
class TeacherEntry:
    ranked: tuple[str, ...]  # the teacher's top facts for the question, best first
    scores: dict[str, float]  # teacher cosine of every fact it scored: the top ones and the gold ones


@dataclass
class Teacher:
    dir: str
    info: dict  # teacher.json
    entries: dict[tuple[str, str], TeacherEntry]  # (question text as the student's data has it, lang) -> entry
    coverage: dict  # {"questions": training questions with scores, "of": training questions with facts}
    scores_sha256: str

    def get(self, q: str, lang: str) -> TeacherEntry | None:
        return self.entries.get((q, lang))

    def provenance(self) -> dict:
        """What run.json and the model card record about the teacher (no question text)."""
        return {"dir": self.dir, "scores_sha256": self.scores_sha256, "coverage": self.coverage, **self.info}


def load_teacher(path: str | Path, dataset: Dataset) -> Teacher:
    """Read a teacher directory and match its rows to the training questions of `dataset`.

    A row belongs to a training record when the record id AND the normalised text agree, or, when the id is
    unknown or points to other text (the data directory was rebuilt), when language and normalised text agree.
    Facts the dataset does not have are dropped."""
    path = Path(path)
    if not (path / "scores.jsonl").exists():
        raise FileNotFoundError(f"{path}: no scores.jsonl (run scripts/teacher.py score)")
    info = json.loads((path / "teacher.json").read_text(encoding="utf-8")) if (path / "teacher.json").exists() else {}
    by_id: dict[str, dict] = {}
    by_text: dict[tuple[str, str], dict] = {}
    for line in (path / "scores.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_id[row["id"]] = row
            by_text[(row["lang"], row["q"])] = row
    entries: dict[tuple[str, str], TeacherEntry] = {}
    records = [r for r in dataset.split("train") if r.facts]
    for r in records:
        key = norm_question(r.q)
        row = by_id.get(r.id)
        if row is None or row["q"] != key or row["lang"] != r.lang:
            row = by_text.get((r.lang, key))
        if row is None:
            continue
        scores = {f: float(s) for f, s in zip(row["facts"], row["scores"], strict=True) if f in dataset.facts}
        scores.update({f: float(s) for f, s in row.get("gold", {}).items() if f in dataset.facts})
        ranked = tuple(f for f in row["facts"] if f in dataset.facts)
        entries[(r.q, r.lang)] = TeacherEntry(ranked, scores)
    digest = hashlib.sha256((path / "scores.jsonl").read_bytes()).hexdigest()
    covered = sum((r.q, r.lang) in entries for r in records)
    return Teacher(str(path), info, entries, {"questions": covered, "of": len(records)}, digest)
