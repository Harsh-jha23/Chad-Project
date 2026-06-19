"""Mine persona SFT + DPO candidates from the comment reply-trees of Indian subs.

No submissions dumps exist, so we link reply->parent-comment within each
`*_comments.zst` (see v3gpt.data.persona). Output is *candidates* — the cheap
score floors only strip obvious junk; the persona LLM-judge is the real filter.

    .venv/bin/python scripts/build_persona_pairs.py                 # curated roast subs
    .venv/bin/python scripts/build_persona_pairs.py Btechtards      # one sub (calibration)
"""

import json
import sys
from collections import Counter
from pathlib import Path

from v3gpt.data.persona import extract_pairs

DUMP_DIR = Path("data/raw/reddit_dumps/reddit/subreddits25")
OUT_DIR = Path("data/processed/persona")

# Subs where the savage/roast/banter Hinglish voice actually lives (vs generic
# news/advice subs). Intersected with what's on disk at runtime.
ROAST_SUBS = [
    "Btechtards", "IndianDankMemes", "dankinindia", "indianmeme", "indianmemer",
    "bakchodi", "Chodi", "CricketShitpost", "SaimanSays", "JEENEETards",
    "IndianTeenagers", "TeenIndia", "indiasocial", "IndiaSpeaks", "librandu",
]


def _hist(scores: list[int]) -> str:
    """Compact score histogram to eyeball where to set the floor."""
    buckets = [(-(10**9), 0), (1, 4), (5, 9), (10, 24), (25, 99), (100, 10**9)]
    labels = ["<=0", "1-4", "5-9", "10-24", "25-99", "100+"]
    c = Counter()
    for s in scores:
        for (lo, hi), lab in zip(buckets, labels):
            if lo <= s <= hi:
                c[lab] += 1
                break
    return "  ".join(f"{lab}:{c[lab]}" for lab in labels)


def _show(title: str, rows: list[dict], keys: tuple[str, ...], n: int = 4) -> None:
    print(f"\n  --- sample {title} ---")
    for r in rows[:n]:
        for k in keys:
            val = str(r[k]).replace("\n", " ")
            print(f"    {k:>8}: {val[:160]}")
        print()


def main() -> None:
    subs = sys.argv[1:] or ROAST_SUBS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grand_sft = grand_dpo = 0

    for sub in subs:
        path = DUMP_DIR / f"{sub}_comments.zst"
        if not path.exists():
            print(f"skip r/{sub}: no dump at {path}")
            continue
        print(f"\n=== r/{sub} ===")
        sft, dpo, stats = extract_pairs(path, sub=sub)
        print(f"  {stats}")
        if sft:
            print(f"  reply-score dist (SFT): {_hist([r['score'] for r in sft])}")

        (OUT_DIR / f"{sub}_sft.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft), encoding="utf-8")
        (OUT_DIR / f"{sub}_dpo.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dpo), encoding="utf-8")

        # Show the highest-scored examples — that's what the judge will mostly see.
        sft.sort(key=lambda r: r["score"], reverse=True)
        _show("SFT (prompt -> response)", sft, ("prompt", "response", "score"))
        _show("DPO (chosen vs rejected)", dpo, ("prompt", "chosen", "rejected"))
        grand_sft += len(sft)
        grand_dpo += len(dpo)

    print(f"\nDONE: {grand_sft:,} SFT pairs, {grand_dpo:,} DPO triples -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
