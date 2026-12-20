"""Anonymize private chats (Instagram DMs + WhatsApp) WITHOUT a human reading the raw text.

Two passes:
 1) collect a GLOBAL name set = every participant/sender across ALL chats (so a name like
    "Dimple" that appears as a third-party in one chat is caught because she's a sender in another).
 2) scrub every message: strip those names (+ tokens), phones, emails, @handles, URLs; drop
    media/system/group-event lines; keep only 1:1 conversational text.

Outputs an anonymized sample.json (eyeball) + messages.jsonl (seed pool) + a PII leak-check.

    .venv/bin/python scripts/anonymize_chats.py
"""

import json
import re
from collections import Counter
from pathlib import Path

OUT = Path("data/processed/anon_chats")
OUT.mkdir(parents=True, exist_ok=True)

PHONE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
URL = re.compile(r"https?://\S+|www\.\S+")
HANDLE = re.compile(r"@[\w.]+")
IG_SYS = re.compile(r"^(liked a message|reacted .+ message|.+ sent an attachment\.?|you (missed|started).+|"
                    r".+ (started|ended).+|replied to .+ story|reacted to your story|sent a gif|wave)$", re.I)
# group/system events (both platforms) -> DROP entirely (also leak names)
EVENT = re.compile(r"added .*to the group|named the group|created (this )?group|removed |left the group|"
                   r"changed the (subject|group|settings)|you added|you removed|you named|you created|"
                   r"you changed|you're now an admin|joined using|<media omitted>|omitted|"
                   r"this message was deleted|you deleted|end-to-end encrypted|security code changed|"
                   r"missed (voice|video) call|changed to|turned on|turned off|pinned", re.I)

WA_LINE = re.compile(r"^\[?\s*\d{1,2}[/.]\d{1,2}[/.]\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?\]?\s*[-–]?\s*([^:]{1,40}?):\s(.*)$", re.I)


def fix(s):
    try:
        return s.encode("latin-1").decode("utf-8")
    except Exception:
        return s


def load_ig_raw():
    out = []
    for t in sorted({jf.parent for jf in Path("data/raw/instagram").rglob("message_*.json")}):
        msgs, parts = [], set()
        for jf in sorted(t.glob("message_*.json")):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for p in d.get("participants", []):
                parts.add(fix(p.get("name", "")))
            msgs += d.get("messages", [])
        msgs.sort(key=lambda m: m.get("timestamp_ms", 0))
        turns = [(fix(m.get("sender_name", "")), fix(m["content"]).strip())
                 for m in msgs if "content" in m and fix(m["content"]).strip() and not IG_SYS.match(fix(m["content"]).strip())]
        if turns:
            out.append({"src": "instagram", "names": parts, "group": len(parts) > 2, "turns": turns})
    return out


def load_wa_raw():
    out = []
    base = Path("data/WhatsappData")
    if not base.exists():
        return out
    for chatdir in sorted(p for p in base.iterdir() if p.is_dir()):
        txts = list(chatdir.glob("*.txt"))
        if not txts:
            continue
        senders, parsed = set(), []
        for ln in txts[0].read_text(encoding="utf-8", errors="ignore").splitlines():
            m = WA_LINE.match(ln.strip())
            if m:
                senders.add(m.group(1).strip())
                parsed.append([m.group(1).strip(), m.group(2).strip()])
            elif parsed:
                parsed[-1][1] += " " + ln.strip()
        if parsed:
            out.append({"src": "whatsapp", "names": senders, "group": len(senders) > 2, "turns": parsed})
    return out


def name_tokens(names):
    toks = set()
    for n in names:
        if not n:
            continue
        toks.add(n.lower())
        for t in re.split(r"[\s._]+", n):
            if len(t) >= 4 and t.isalpha():
                toks.add(t.lower())
    # longest first so "Arjun Verma" goes before "Arjun"
    return sorted((t for t in toks if len(t) >= 3), key=len, reverse=True)


def scrub(text, names_re):
    t = EMAIL.sub("[x]", text)
    t = URL.sub("[x]", t)
    t = HANDLE.sub("[x]", t)
    t = PHONE.sub("[x]", t)
    if names_re:
        t = names_re.sub("[x]", t)   # single combined pass over all name tokens
    return re.sub(r"\s+", " ", t).strip()


def main():
    raw = load_ig_raw() + load_wa_raw()
    # PASS 1: global name set across ALL chats
    allnames = set()
    for c in raw:
        allnames |= c["names"]
    toks = name_tokens(allnames)
    names_re = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in toks) + r")\b", re.I) if toks else None
    print(f"global name set: {len(allnames)} names -> {len(toks)} tokens stripped everywhere")

    # PASS 2: scrub. seed pool = 1:1 chats only, drop events/noise, dedup, sane length.
    pool, seen, convos = [], set(), []
    for c in raw:
        clean_turns = []
        for spk, txt in c["turns"]:
            if EVENT.search(txt):
                continue
            s = scrub(txt, names_re)
            clean_turns.append(s)
            if c["group"]:
                continue
            w = s.split()
            if not (2 <= len(w) <= 30) or s.count("[x]") > 2:   # drop name-heavy / junk
                continue
            k = s.lower()
            if k in seen:
                continue
            seen.add(k)
            pool.append(s)
        if clean_turns:
            convos.append({"src": c["src"], "group": c["group"], "turns": clean_turns})

    leaks = {
        "digits 7+": sum(1 for m in pool if re.search(r"\d{7,}", m)),
        "has @": sum(1 for m in pool if "@" in m),
        "email": sum(1 for m in pool if EMAIL.search(m)),
        "http": sum(1 for m in pool if "http" in m.lower()),
        "still has [x]": sum(1 for m in pool if "[x]" in m),
    }
    (OUT / "messages.jsonl").write_text("\n".join(json.dumps({"text": m}, ensure_ascii=False) for m in pool), encoding="utf-8")
    onetoone = [c for c in convos if not c["group"]]
    sample = {
        "ig_threads": sum(1 for c in raw if c["src"] == "instagram"),
        "wa_chats": sum(1 for c in raw if c["src"] == "whatsapp"),
        "one_to_one_chats": len(onetoone),
        "seed_pool_unique_msgs": len(pool),
        "leak_check": leaks,
        "sample_1to1_convos": [{"src": c["src"], "turns": c["turns"][:8]} for c in onetoone[:5]],
        "sample_seed_messages": pool[:50],
    }
    (OUT / "sample.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"1:1 chats: {len(onetoone)} | seed pool: {len(pool):,} unique msgs")
    print(f"leak-check (want ~0): {leaks}")
    print("\n--- 18 anonymized seeds (sanity — should have NO real names) ---")
    for m in pool[:18]:
        print("  ", m)


if __name__ == "__main__":
    main()
