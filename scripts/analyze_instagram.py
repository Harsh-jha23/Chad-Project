"""Full pass over the Instagram DM export -> a sober relevance report for the
chad Hinglish chatbot use case. No hype: classify every message, measure how much
is actually usable conversational Hinglish text, and where (if anywhere) it helps.

    .venv/bin/python scripts/analyze_instagram.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "src")
from v3gpt.data.text import devanagari_ratio, is_romanized

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/instagram")
OUT = Path("data/processed") / f"instagram_analysis_{ROOT.name}"
OUT.mkdir(parents=True, exist_ok=True)

URL = re.compile(r"https?://\S+")
# IG system / auto-generated content strings (not real human text)
SYS_PAT = re.compile(
    r"^(liked a message|reacted .+ to (your|a) message|"
    r".+ sent an attachment\.?|"
    r"you (missed|started) (a|an) (video|audio) (chat|call)|"
    r".+ (started|ended) (an? )?(audio|video) (call|chat)|"
    r"this message is no longer available|"
    r"replied to (your|their) story|"
    r"reacted to your story|sent a gif|wave|.+ sent a sticker)$",
    re.I,
)
MEDIA_FIELDS = ("photos", "videos", "audio_files", "share", "gifs", "sticker", "files")


def fix(s: str) -> str:
    """Undo Instagram's latin-1 mojibake so emojis/Devanagari decode correctly."""
    if not s:
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def load_thread(folder: Path):
    msgs, parts = [], set()
    for jf in sorted(folder.glob("message_*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        for p in d.get("participants", []):
            parts.add(fix(p.get("name", "")))
        msgs.extend(d.get("messages", []))
    msgs.sort(key=lambda m: m.get("timestamp_ms", 0))
    return msgs, parts


def classify(m: dict):
    """Return (kind, text). kind in: text|media|reaction|call|share|system|empty."""
    if "content" not in m:
        for f in MEDIA_FIELDS:
            if f in m:
                return ("share" if f == "share" else "media"), ""
        if "reactions" in m:
            return "reaction", ""
        return "empty", ""
    c = fix(m["content"]).strip()
    if not c:
        return "empty", ""
    if SYS_PAT.match(c):
        return "system", ""
    if any(f in m for f in MEDIA_FIELDS):       # caption on media — keep text, note media
        pass
    return "text", c


def main() -> None:
    threads = sorted([d for d in (ROOT / "inbox").iterdir() if d.is_dir()] +
                     [d for d in (ROOT / "message_requests").iterdir() if d.is_dir()])
    sender_threads = Counter()      # in how many threads each name appears as sender
    sender_msgs = Counter()
    all_data = []                   # (folder_name, msgs)
    for t in threads:
        msgs, _ = load_thread(t)
        all_data.append((t.name, msgs))
        seen = set()
        for m in msgs:
            s = fix(m.get("sender_name", ""))
            sender_msgs[s] += 1
            seen.add(s)
        for s in seen:
            sender_threads[s] += 1

    owner = sender_threads.most_common(1)[0][0]   # appears in the most threads = account owner

    # ---- global classification ----
    kinds = Counter()
    years = Counter()
    text_msgs = []        # (thread, sender, ts, text)
    for tname, msgs in all_data:
        for m in msgs:
            k, txt = classify(m)
            kinds[k] += 1
            ts = m.get("timestamp_ms", 0)
            if ts:
                years[datetime.fromtimestamp(ts / 1000, tz=timezone.utc).year] += 1
            if k == "text":
                text_msgs.append((tname, fix(m.get("sender_name", "")), ts, txt))

    total = sum(kinds.values())
    # ---- text-message language / length stats ----
    n_text = len(text_msgs)
    deva = sum(1 for *_, t in text_msgs if devanagari_ratio(t) > 0.20)
    roman = sum(1 for *_, t in text_msgs if is_romanized(t))
    url_only = sum(1 for *_, t in text_msgs if URL.sub("", t).strip() == "")
    def clean_len(t):
        return len(URL.sub("", t).strip())
    lens = [clean_len(t) for *_, t in text_msgs]
    one_word = sum(1 for *_, t in text_msgs if len(URL.sub("", t).split()) <= 1)
    very_short = sum(1 for L in lens if L <= 4)
    owner_text = sum(1 for _, s, _, _ in text_msgs if s == owner)

    # ---- usable conversational turn-pairs ----
    # consolidate consecutive same-sender text turns; count adjacent transitions
    # within a 60-min gap as a pair. Track who is the responder.
    GAP = 60 * 60 * 1000
    pairs = 0
    owner_reply_pairs = 0          # friend -> owner (owner is the responder == persona side)
    multiturn_threads = 0
    per_thread_pairs = Counter()
    for tname, msgs in all_data:
        turns = []   # (sender, ts_last, joined_text)
        for m in msgs:
            k, txt = classify(m)
            if k != "text":
                continue
            txt = URL.sub("", txt).strip()
            if len(txt) < 2:
                continue
            s = fix(m.get("sender_name", ""))
            ts = m.get("timestamp_ms", 0)
            if turns and turns[-1][0] == s and ts - turns[-1][1] < GAP:
                turns[-1] = (s, ts, (turns[-1][2] + " " + txt).strip())
            else:
                turns.append([s, ts, txt])
        tp = 0
        for a, b in zip(turns, turns[1:]):
            if b[1] - a[1] < GAP:
                pairs += 1
                tp += 1
                if b[0] == owner:
                    owner_reply_pairs += 1
        per_thread_pairs[tname] = tp
        if tp >= 5:
            multiturn_threads += 1

    # ---- report ----
    R = []
    def p(*a):
        line = " ".join(str(x) for x in a)
        R.append(line)
        print(line)

    p("=" * 70)
    p("INSTAGRAM DM EXPORT — FULL-PASS RELEVANCE REPORT")
    p("=" * 70)
    p(f"threads               : {len(threads)}  ({len(list((ROOT/'inbox').iterdir()))} inbox + "
      f"{len(list((ROOT/'message_requests').iterdir()))} requests)")
    p(f"account owner (guess) : {owner!r}  (appears in {sender_threads[owner]}/{len(threads)} threads, "
      f"{sender_msgs[owner]:,} msgs)")
    p(f"total messages        : {total:,}")
    p("")
    p("MESSAGE BREAKDOWN (the noise tax):")
    for k, n in kinds.most_common():
        p(f"  {k:9s}: {n:>7,}  ({100*n/total:4.1f}%)")
    p("")
    p("DATE DISTRIBUTION (by year):")
    for y in sorted(years):
        bar = "#" * int(40 * years[y] / max(years.values()))
        p(f"  {y}: {years[y]:>6,}  {bar}")
    p("")
    p(f"TEXT MESSAGES (the only part that matters): {n_text:,}")
    p(f"  romanized Hinglish/Eng : {roman:,}  ({100*roman/n_text:.1f}%)")
    p(f"  devanagari-heavy       : {deva:,}  ({100*deva/n_text:.1f}%)")
    p(f"  url-only               : {url_only:,}  ({100*url_only/n_text:.1f}%)")
    p(f"  one-word               : {one_word:,}  ({100*one_word/n_text:.1f}%)")
    p(f"  <=4 chars              : {very_short:,}  ({100*very_short/n_text:.1f}%)")
    p(f"  median length          : {sorted(lens)[len(lens)//2]} chars")
    p(f"  owner's text msgs      : {owner_text:,}  ({100*owner_text/n_text:.1f}% of text)")
    p("")
    p("CONVERSATIONAL TURN-PAIRS (consecutive text, <60min gap):")
    p(f"  total turn-pairs            : {pairs:,}")
    p(f"  pairs where OWNER replies   : {owner_reply_pairs:,}  (persona-candidate side)")
    p(f"  threads with >=5 turn-pairs : {multiturn_threads}/{len(threads)}")
    p("")
    p("TOP 12 THREADS BY USABLE TURN-PAIRS:")
    for tname, n in per_thread_pairs.most_common(12):
        p(f"  {n:>4} pairs  {tname[:42]}")

    (OUT / "report.txt").write_text("\n".join(R), encoding="utf-8")

    # ---- samples: owner replies (persona eyeball) + a multi-turn exchange ----
    def anon(s):
        return "OWNER" if s == owner else "friend"
    longest_owner = sorted([t for _, s, _, t in text_msgs if s == owner],
                           key=lambda t: -len(URL.sub("", t)))[:25]
    (OUT / "owner_replies_sample.txt").write_text(
        "# 25 of the OWNER's longest text replies — eyeball: is this voice chad-like?\n\n" +
        "\n".join(f"- {t}" for t in longest_owner), encoding="utf-8")

    # a couple of the richest threads, rendered as anonymized convos
    rich = [tname for tname, _ in per_thread_pairs.most_common(4)]
    with (OUT / "sample_conversations.txt").open("w", encoding="utf-8") as f:
        for tname, msgs in all_data:
            if tname not in rich:
                continue
            f.write(f"\n===== thread: {tname[:40]} =====\n")
            shown = 0
            for m in msgs:
                k, txt = classify(m)
                if k != "text":
                    continue
                txt = URL.sub("", txt).strip()
                if len(txt) < 2:
                    continue
                f.write(f"  {anon(fix(m.get('sender_name','')))}: {txt[:160]}\n")
                shown += 1
                if shown >= 40:
                    break
    p("")
    p(f"wrote -> {OUT}/report.txt, owner_replies_sample.txt, sample_conversations.txt")


if __name__ == "__main__":
    main()
