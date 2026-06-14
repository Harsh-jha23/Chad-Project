"""Connect every comment to its IMMEDIATE PARENT, rank by upvotes, per-sub + merged.

The prompt is what the comment is actually replying to:
  * parent_id = t1_<id>  -> the PARENT COMMENT's body  (nested reply)
  * parent_id = t3_<id>  -> the POST's title+selftext   (top-level comment)
response = the comment, upvotes = its score, source = subreddit.

Per sub: build pairs, sort by upvotes desc -> per_sub/<sub>.jsonl (+ preview).
Then a memory-safe k-way merge of the 20 sorted files -> merged.jsonl (global rank).

Output under data/processed/qa_ranked/:
  per_sub/<sub>.jsonl / .preview.txt , merged.jsonl / .preview.txt , summary.csv
"""

import csv
import heapq
import json
import statistics
from pathlib import Path

from v3gpt.data.reddit import _BOTS, clean_comment
from v3gpt.data.reddit_dumps import read_lines_zst
from v3gpt.data.text import is_boilerplate, is_romanized

NEW = ["sunraybee", "dankrishu", "thugeshh", "MandirGang", "CarryMinati",
       "dankindianmemes", "DesiVideoMemes", "DesiMemeTemplates", "SamayRaina",
       "funnyIndia", "Real_teenindia", "TeenagersBharat", "GenZIndia", "BetterTeenIndia"]
ORIG = ["dankinindia", "SaimanSays", "Chodi", "TeenIndia", "IndianTeenagers", "IndianDankMemes"]
SUBS = NEW + ORIG

DUMP_DIRS = [
    Path("data/raw/reddit_dumps/reddit/subreddits25"),
    Path("data/raw/reddit_dumps_extra/reddit/subreddits25"),
    Path("data/raw/reddit_dumps_new/reddit/subreddits25"),
]
OUT = Path("data/processed/qa_ranked")
PER = OUT / "per_sub"


def find(sub: str, kind: str) -> Path | None:
    target = f"{sub}_{kind}.zst".lower()
    for d in DUMP_DIRS:
        for p in d.glob(f"*_{kind}.zst"):
            if p.name.lower() == target:
                return p
    return None


def post_map(path: Path) -> dict[str, str]:
    """{submission_id: cleaned title+selftext}. Title carries image/link posts."""
    posts: dict[str, str] = {}
    for line in read_lines_zst(path):
        if not line:
            continue
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        pid = s.get("id")
        if not pid:
            continue
        title = clean_comment(s.get("title", "") or "")
        body = clean_comment(s.get("selftext", "") or "")
        text = (title + " " + body).strip() if body else title
        if text:
            posts[pid] = text
    return posts


def build_rows(sub: str, comments: Path, posts: dict[str, str]) -> list[dict]:
    """One pass to index every clean comment by id, then resolve each comment's
    prompt from its IMMEDIATE parent (parent comment if t1_, else the post)."""
    body_by_id: dict[str, str] = {}
    meta: list[tuple] = []  # (own_id, parent_id, score)
    for line in read_lines_zst(comments):
        if not line:
            continue
        try:
            c = json.loads(line)
        except json.JSONDecodeError:
            continue
        author = str(c.get("author", ""))
        if author in _BOTS or author.lower().endswith("bot"):
            continue
        body = clean_comment(c.get("body", ""))
        if not (15 <= len(body) <= 600) or not is_romanized(body) or is_boilerplate(body):
            continue
        cid = c.get("id")
        if not cid:
            continue
        try:
            score = int(c.get("score") or 0)
        except (TypeError, ValueError):
            score = 0
        body_by_id[cid] = body
        meta.append((cid, str(c.get("parent_id") or ""), score))

    rows = []
    for cid, pid, score in meta:
        if pid.startswith("t3_"):
            prompt, kind = posts.get(pid[3:]), "post"
        elif pid.startswith("t1_"):
            prompt, kind = body_by_id.get(pid[3:]), "comment"
        else:
            continue
        if not prompt:                      # parent was filtered/missing -> can't show a prompt
            continue
        rows.append({
            "prompt": prompt, "response": body_by_id[cid], "upvotes": score,
            "source": sub, "prompt_kind": kind, "comment_id": cid, "parent_id": pid,
        })
    rows.sort(key=lambda r: r["upvotes"], reverse=True)
    return rows


def write_preview(path: Path, rows, n: int) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows[:n]:
            f.write(f"[{r['upvotes']:>5}] r/{r['source']}  (prompt={r['prompt_kind']})\n"
                    f"  Q: {r['prompt'][:170]}\n  A: {r['response'][:170]}\n\n")


def line_iter(jsonl: Path):
    for line in jsonl.open(encoding="utf-8"):
        if line.strip():
            yield json.loads(line)["upvotes"], line


def main() -> None:
    PER.mkdir(parents=True, exist_ok=True)
    summary, per_sub_files = [], []

    for sub in SUBS:
        cpath, spath = find(sub, "comments"), find(sub, "submissions")
        if not cpath or not spath:
            print(f"  SKIP r/{sub}: comments={bool(cpath)} submissions={bool(spath)}")
            continue
        posts = post_map(spath)
        rows = build_rows(sub, cpath, posts)
        jf = PER / f"{sub}.jsonl"
        with jf.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_preview(PER / f"{sub}.preview.txt", rows, 200)
        per_sub_files.append(jf)
        n_comment = sum(1 for r in rows if r["prompt_kind"] == "comment")
        scores = [r["upvotes"] for r in rows]
        summary.append({
            "sub": sub, "qa_pairs": len(rows),
            "prompt_is_comment": n_comment, "prompt_is_post": len(rows) - n_comment,
            "top_score": max(scores) if scores else 0,
            "median_score": round(statistics.median(scores), 1) if scores else 0,
        })
        print(f"  r/{sub:18s} pairs={len(rows):>8,}  parent-comment={n_comment:>8,}  "
              f"parent-post={len(rows)-n_comment:>8,}  top={summary[-1]['top_score']:>5}")

    print("\n  merging into global upvote ranking...")
    merged = OUT / "merged.jsonl"
    total = 0
    with merged.open("w", encoding="utf-8") as out:
        for _, line in heapq.merge(*(line_iter(f) for f in per_sub_files),
                                   key=lambda t: t[0], reverse=True):
            out.write(line)
            total += 1
    with (OUT / "merged.preview.txt").open("w", encoding="utf-8") as f:
        for i, line in enumerate(merged.open(encoding="utf-8")):
            if i >= 500:
                break
            r = json.loads(line)
            f.write(f"[{r['upvotes']:>5}] r/{r['source']:18s}(prompt={r['prompt_kind']})\n"
                    f"   Q: {r['prompt'][:110]}\n   A: {r['response'][:130]}\n\n")

    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sub", "qa_pairs", "prompt_is_comment",
                                          "prompt_is_post", "top_score", "median_score"])
        w.writeheader()
        for s in sorted(summary, key=lambda x: -x["qa_pairs"]):
            w.writerow(s)

    print(f"\nDONE: {total:,} QA pairs -> {OUT}/  (prompt = immediate parent)")


if __name__ == "__main__":
    main()
