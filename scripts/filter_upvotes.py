"""Filter qa_ranked -> the high-quality cut: upvotes>=25 AND prompt_kind==comment.

Pure filter, no AI. Source per_sub files are already sorted by upvotes desc, so we
early-stop each file once we drop below the threshold. Mirrors the qa_ranked layout
(per_sub/<sub>.jsonl + .preview.txt, merged.jsonl + .preview.txt, summary.csv).

    .venv/bin/python scripts/filter_upvotes.py
"""

import csv
import heapq
import json
import statistics
from pathlib import Path

MIN_UP = 25
KIND = "comment"
SRC = Path("data/processed/qa_ranked/per_sub")
OUT = Path("data/processed/upvotes_greater_than_25")
PER = OUT / "per_sub"


def filtered(jsonl: Path):
    """Yield (upvotes, raw_line, record) for kept rows; stop when below MIN_UP."""
    for line in jsonl.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["upvotes"] < MIN_UP:    # sorted desc -> nothing below will qualify
            break
        if r["prompt_kind"] == KIND:
            yield r["upvotes"], line, r


def main() -> None:
    PER.mkdir(parents=True, exist_ok=True)
    summary, per_files = [], []
    for src in sorted(SRC.glob("*.jsonl")):
        sub = src.stem
        rows = [(u, line, r) for u, line, r in filtered(src)]
        jf = PER / f"{sub}.jsonl"
        with jf.open("w", encoding="utf-8") as f:
            for _, line, _ in rows:
                f.write(line)
        with (PER / f"{sub}.preview.txt").open("w", encoding="utf-8") as f:
            for _, _, r in rows[:200]:
                f.write(f"[{r['upvotes']:>5}] r/{r['source']}\n  Q: {r['prompt'][:170]}\n  A: {r['response'][:170]}\n\n")
        per_files.append(jf)
        scores = [u for u, _, _ in rows]
        summary.append({"sub": sub, "qa_pairs": len(rows),
                        "top_score": max(scores) if scores else 0,
                        "median_score": round(statistics.median(scores), 1) if scores else 0})
        print(f"  r/{sub:18s} kept {len(rows):>7,}")

    # merged (already-sorted files -> heap merge)
    merged = OUT / "merged.jsonl"
    total = 0
    def it(p):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                yield json.loads(line)["upvotes"], line
    with merged.open("w", encoding="utf-8") as out:
        for _, line in heapq.merge(*(it(f) for f in per_files), key=lambda t: t[0], reverse=True):
            out.write(line); total += 1
    with (OUT / "merged.preview.txt").open("w", encoding="utf-8") as f:
        for i, line in enumerate(merged.open(encoding="utf-8")):
            if i >= 500:
                break
            r = json.loads(line)
            f.write(f"[{r['upvotes']:>5}] r/{r['source']:18s}\n   Q: {r['prompt'][:120]}\n   A: {r['response'][:140]}\n\n")
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sub", "qa_pairs", "top_score", "median_score"])
        w.writeheader()
        for s in sorted(summary, key=lambda x: -x["qa_pairs"]):
            w.writerow(s)
    print(f"\nDONE: {total:,} pairs (upvotes>={MIN_UP}, prompt={KIND}) -> {OUT}/")


if __name__ == "__main__":
    main()
