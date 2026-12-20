"""Big / background Reddit pull via PullPush. Resumable — safe to re-run or interrupt.

    .venv/bin/python scripts/scrape_reddit.py --target 10000

Writes one JSONL per subreddit under data/raw/reddit/. Because each subreddit
resumes from the oldest comment already saved, you can stop and restart freely.
"""

import argparse

from v3gpt.data.reddit import scrape_subreddit

DEFAULT_SUBS = [
    # casual-funny
    "IndianDankMemes", "indiameme", "dankinindia", "desimeme", "IndianTeenagers",
    "Btechtards", "JEENEETards", "SaimanSays",
    # edgier (included per "raw" setting)
    "bakchodi", "Chodi", "librandu",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=10000, help="comments per subreddit")
    parser.add_argument("--subs", nargs="*", default=DEFAULT_SUBS)
    parser.add_argument("--out", default="data/raw/reddit")
    parser.add_argument("--rate-delay", type=float, default=1.2)
    args = parser.parse_args()

    total = 0
    for sub in args.subs:
        total += scrape_subreddit(sub, args.target, args.out, rate_delay=args.rate_delay)
    print(f"done. total new comments this run: {total:,}")


if __name__ == "__main__":
    main()
