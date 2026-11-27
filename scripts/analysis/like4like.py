"""Exact match of two runs on the held-out records that are identical in both runs' corpora (same split, id,
question and gold answer), with a paired bootstrap interval. Use it when two runs were trained on different
corpus builds, whose held-out sets differ slightly.

    uv run python scripts/analysis/like4like.py runs/A/predictions-last.jsonl runs/B/predictions-last.jsonl \\
        [mode, default open_book_ranked] [splits, default val,test]
"""
import json
import random
import sys


def load(path: str, mode: str, splits: list[str]) -> dict:
    with open(path, encoding="utf-8") as f:
        return {(r["split"], r["id"]): r for r in map(json.loads, f) if r["mode"] == mode and r["split"] in splits}


def main() -> None:
    a_path, b_path = sys.argv[1], sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else "open_book_ranked"
    splits = (sys.argv[4] if len(sys.argv) > 4 else "val,test").split(",")
    A, B = load(a_path, mode, splits), load(b_path, mode, splits)
    same = [k for k in A if k in B and A[k]["q"] == B[k]["q"] and A[k]["gold"] == B[k]["gold"]]
    for split in splits + ["all"]:
        keys = [k for k in same if split == "all" or k[0] == split]
        if not keys:
            print(f"{split:5s} n=    0")
            continue
        a = [A[k]["em"] for k in keys]
        b = [B[k]["em"] for k in keys]
        d = [y - x for x, y in zip(a, b)]
        rng = random.Random(0)
        boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
        print(f"{split:5s} n={len(keys):5d}  A {100 * sum(a) / len(a):5.1f}  B {100 * sum(b) / len(b):5.1f}  "
              f"B-A {100 * sum(d) / len(d):+5.1f} [{100 * boots[50]:+.1f}, {100 * boots[1949]:+.1f}]")


if __name__ == "__main__":
    main()
