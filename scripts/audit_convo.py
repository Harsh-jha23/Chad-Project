#!/usr/bin/env python
import json, re, glob, os, unicodedata
from collections import Counter, defaultdict

FILES = sorted(glob.glob("/Users/vermarjun/Desktop/v3GPT/data/aux/convo/[0-9]*/generated.jsonl"))

def cat(path):
    return os.path.basename(os.path.dirname(path))

# Load
records = []          # (cat, lineno, rec)
parse_errors = []
per_file_counts = {}
for f in FILES:
    c = cat(f)
    n = 0
    with open(f, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                rec = json.loads(line)
            except Exception as e:
                parse_errors.append((c, i, str(e), line[:120]))
                continue
            records.append((c, i, rec))
    per_file_counts[c] = n

TOTAL = len(records)

def q_of(r):
    q = r.get("q")
    if isinstance(q, list):
        return " ".join(str(x) for x in q)
    return str(q) if q is not None else ""

def a_of(r):
    a = r.get("a")
    return a if isinstance(a, str) else ("" if a is None else str(a))

print("="*80)
print("AUDIT: convo generated.jsonl  (50 files)")
print("="*80)

# ---------------- CHECK 1: counts ----------------
print("\n##### CHECK 1: PER-FILE / TOTAL COUNTS #####")
low = []
for c in sorted(per_file_counts):
    n = per_file_counts[c]
    flag = "  <<< LOW (<200)" if n < 200 else ""
    if n < 200:
        low.append((c, n))
    print(f"  {c:32s} {n:5d}{flag}")
print(f"\n  TOTAL records (non-blank lines): {TOTAL}")
print(f"  JSON parse errors: {len(parse_errors)}")
for pe in parse_errors[:10]:
    print("    ERR", pe)
print(f"  FILES <200: {len(low)} -> {low}")
print(f"  CHECK 1: {'FAIL' if low or parse_errors else 'PASS'}")

# ---------------- CHECK 2: format-leak ----------------
print("\n##### CHECK 2: FORMAT-LEAK HUNT (q and a) #####")
# Markers: look for U| C| G| as actual prefixes/markers, === lines, '#' marker usage
marker_pat = re.compile(r'(?:^|\s)(U\||C\||G\|)')
sep_pat = re.compile(r'(?m)^\s*===\s*$|===')
hash_pat = re.compile(r'#')  # broad; will inspect
instr_phrases = ["generate", "examples for this category", "maximize diversity", "angle", "lean into"]

leak_hits = defaultdict(list)
hash_hits = []
for c, i, r in records:
    for field in ("q", "a"):
        txt = q_of(r) if field == "q" else a_of(r)
        low_t = txt.lower()
        if marker_pat.search(txt):
            leak_hits["marker U|/C|/G|"].append((c, i, field, txt))
        if "===" in txt:
            leak_hits["=== separator"].append((c, i, field, txt))
        for ph in instr_phrases:
            if ph in low_t:
                leak_hits[f"instr:'{ph}'"].append((c, i, field, txt))
        if "#" in txt:
            hash_hits.append((c, i, field, txt))

for k in sorted(leak_hits):
    hits = leak_hits[k]
    print(f"\n  [{k}] count={len(hits)}")
    for h in hits[:8]:
        print(f"     {h[0]} L{h[1]} ({h[2]}): {h[3][:140]!r}")
# hash: report count + examples (could be hashtags which are fine; flag as info)
print(f"\n  ['#' present] count={len(hash_hits)} (info — may be hashtags, inspect)")
for h in hash_hits[:12]:
    print(f"     {h[0]} L{h[1]} ({h[2]}): {h[3][:140]!r}")
real_leak = sum(len(v) for k, v in leak_hits.items())
print(f"\n  CHECK 2 (markers/sep/instr): {'FAIL' if real_leak else 'PASS'}  (hash treated as info)")

# ---------------- CHECK 3: refusal / meta ----------------
print("\n##### CHECK 3: REFUSAL / META HUNT (a) #####")
refusal_phrases = ["as an ai", "i cannot", "i can't", "i'm not able", "i am not able",
                   "sure, here", "here are", "here's an example", "here is an example",
                   "language model", "i apologize", "i'm sorry, but", "as a language"]
ref_hits = defaultdict(list)
for c, i, r in records:
    a = a_of(r)
    al = a.lower()
    for ph in refusal_phrases:
        if ph in al:
            ref_hits[ph].append((c, i, a))
for k in sorted(ref_hits):
    hits = ref_hits[k]
    print(f"\n  [{k!r}] count={len(hits)}")
    for h in hits[:8]:
        print(f"     {h[0]} L{h[1]}: {h[2][:160]!r}")
ref_total = sum(len(v) for v in ref_hits.values())
print(f"\n  CHECK 3: {'FAIL' if ref_total else 'PASS'}  (total={ref_total})")

# ---------------- CHECK 4: truncation ----------------
print("\n##### CHECK 4: TRUNCATION HUNT (a) #####")
connectors = {"ya", "aur", "ki", "ke", "jo", "toh", "that", "and", "the", "to", "but",
              "kyunki", "kyuki", "ya?"}
trunc_hits = []
for c, i, r in records:
    a = a_of(r).strip()
    if not a:
        continue
    # trailing comma or hyphen
    if a.endswith(",") or a.endswith("-") or a.endswith("–") or a.endswith("—"):
        trunc_hits.append((c, i, "trailing , or -", a))
        continue
    # unterminated bracket / quote: count balance
    opens = a.count("(") - a.count(")")
    sqr = a.count("[") - a.count("]")
    brc = a.count("{") - a.count("}")
    dq = a.count('"') % 2
    if opens > 0 or sqr > 0 or brc > 0 or dq != 0:
        trunc_hits.append((c, i, "unbalanced bracket/quote", a))
        continue
    # dangling connector as the very last token (strip trailing punctuation)
    tokens = re.findall(r"[A-Za-z']+", a)
    if tokens:
        last = tokens[-1].lower()
        # only flag if the reply literally ENDS with that token (no punctuation after besides nothing)
        stripped = a.rstrip()
        # ends with connector and nothing meaningful after
        if last in connectors and re.search(r"\b" + re.escape(last) + r"\W*$", stripped, re.I):
            # exclude cases where it ends with ? or ! or . (likely intentional rhetorical)
            if not re.search(r"[?!.…]\s*$", stripped):
                trunc_hits.append((c, i, f"dangling '{last}'", a))
print(f"  total truncation-suspect: {len(trunc_hits)}")
by_type = Counter(t[2] for t in trunc_hits)
print(f"  by type: {dict(by_type)}")
for h in trunc_hits[:18]:
    print(f"     {h[0]} L{h[1]} [{h[2]}]: {h[3][-160:]!r}")
print(f"\n  CHECK 4: {'REVIEW' if trunc_hits else 'PASS'} (count={len(trunc_hits)})")

# ---------------- CHECK 5: degenerate ----------------
print("\n##### CHECK 5: DEGENERATE #####")
empty_a = [(c, i, r) for c, i, r in records if not a_of(r).strip()]
identical = [(c, i, q_of(r), a_of(r)) for c, i, r in records
             if a_of(r).strip() and q_of(r).strip().lower() == a_of(r).strip().lower()]
empty_q = [(c, i, r) for c, i, r in records if not q_of(r).strip()]
a_counter = Counter(a_of(r).strip().lower() for c, i, r in records if a_of(r).strip())
dup_a = [(txt, n) for txt, n in a_counter.items() if n > 5]
print(f"  empty 'a': {len(empty_a)}")
for h in empty_a[:5]:
    print(f"     {h[0]} L{h[1]}: q={q_of(h[2])!r}")
print(f"  empty 'q': {len(empty_q)}")
for h in empty_q[:5]:
    print(f"     {h[0]} L{h[1]}: a={a_of(h[2])!r}")
print(f"  a==q (case-insensitive): {len(identical)}")
for h in identical[:5]:
    print(f"     {h[0]} L{h[1]}: {h[3][:120]!r}")
print(f"  'a' duplicated >5 times across all files: {len(dup_a)}")
for txt, n in sorted(dup_a, key=lambda x: -x[1])[:15]:
    print(f"     x{n}: {txt[:140]!r}")
deg_fail = bool(empty_a or empty_q or identical or dup_a)
print(f"\n  CHECK 5: {'FAIL' if deg_fail else 'PASS'}")

# ---------------- CHECK 6: garbage / error artifacts ----------------
print("\n##### CHECK 6: GARBAGE / ERROR ARTIFACTS (q and a) #####")
garbage_terms = ["rate limit", "429", "bearer", "```", "upstream", "timeout",
                 "<html", "</", "http error", "internal server", "503", "502",
                 '{"error', '"role":', '"content":', '"choices"', '"completion']
gar_hits = defaultdict(list)
for c, i, r in records:
    for field in ("q", "a"):
        txt = q_of(r) if field == "q" else a_of(r)
        tl = txt.lower()
        for term in garbage_terms:
            if term in tl:
                gar_hits[term].append((c, i, field, txt))
for k in sorted(gar_hits):
    hits = gar_hits[k]
    print(f"\n  [{k!r}] count={len(hits)}")
    for h in hits[:8]:
        print(f"     {h[0]} L{h[1]} ({h[2]}): {h[3][:160]!r}")
gar_total = sum(len(v) for v in gar_hits.values())
print(f"\n  CHECK 6: {'FAIL' if gar_total else 'PASS'} (total={gar_total})")

# ---------------- CHECK 7: devanagari ----------------
print("\n##### CHECK 7: DEVANAGARI (U+0900-U+097F) in q or a #####")
dev_pat = re.compile(r"[ऀ-ॿ]")
dev_hits = []
for c, i, r in records:
    for field in ("q", "a"):
        txt = q_of(r) if field == "q" else a_of(r)
        if dev_pat.search(txt):
            dev_hits.append((c, i, field, txt))
print(f"  total devanagari hits: {len(dev_hits)}")
for h in dev_hits[:15]:
    print(f"     {h[0]} L{h[1]} ({h[2]}): {h[3][:140]!r}")
print(f"\n  CHECK 7: {'FAIL' if dev_hits else 'PASS'}")

# Bonus: any non-ASCII chars worth noting (emoji/smartquotes are fine, but report devanagari-adjacent scripts)
other_scripts = Counter()
for c, i, r in records:
    for field in ("q", "a"):
        txt = q_of(r) if field == "q" else a_of(r)
        for ch in txt:
            o = ord(ch)
            if o > 0x2100 and not (0x1F000 <= o <= 0x1FAFF) and o not in (0x2018,0x2019,0x201C,0x201D,0x2013,0x2014,0x2026,0x2022):
                if not (0x2190 <= o <= 0x21FF or 0x2300 <= o <= 0x27BF or 0x2B00 <= o <= 0x2BFF or 0xFE00 <= o <= 0xFE0F or 0x200D == o):
                    other_scripts[unicodedata.name(ch, f"U+{o:04X}")] += 1
if other_scripts:
    print("  (info) other notable non-ascii chars:", dict(list(other_scripts.items())[:20]))

# ---------------- CHECK 8: gif ----------------
print("\n##### CHECK 8: GIF #####")
gif_records = [(c, i, r["gif"]) for c, i, r in records if "gif" in r and r.get("gif") not in (None, "")]
gif_total = len(gif_records)
bad_gif = []
for c, i, g in gif_records:
    if not isinstance(g, str):
        bad_gif.append((c, i, "not-string", g)); continue
    if "\n" in g or "\r" in g:
        bad_gif.append((c, i, "newline", g))
    elif any(ch in g for ch in ["<", ">", "|", "`", "{", "}", "[", "]", "===", "http"]):
        bad_gif.append((c, i, "markup", g))
    elif len(g) > 60:
        bad_gif.append((c, i, "too-long(%d)" % len(g), g))
print(f"  records with gif: {gif_total} / {TOTAL} ({100*gif_total/TOTAL:.1f}%)")
gif_len = [len(g) for c,i,g in gif_records if isinstance(g,str)]
if gif_len:
    print(f"  gif phrase length: min={min(gif_len)} max={max(gif_len)} avg={sum(gif_len)/len(gif_len):.1f}")
print(f"  bad gif phrases: {len(bad_gif)}")
for h in bad_gif[:15]:
    print(f"     {h[0]} L{h[1]} [{h[2]}]: {h[3]!r}")
# sample some gif phrases
print("  sample gif phrases:", [g for c,i,g in gif_records[:10]])
print(f"\n  CHECK 8: {'FAIL' if bad_gif else 'PASS'}")

print("\n" + "="*80)
print("END AUDIT")
print("="*80)
