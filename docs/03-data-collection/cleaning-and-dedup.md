# Cleaning & Dedup Pipeline

Every document in the pretraining corpus — Reddit and non-Reddit alike — passes through the
**same** filter: `clean_pretrain_doc` in `src/v3gpt/data/text.py`, run as the second-pass deep
clean (`scripts/clean_corpus.py`; the 14 recovered subs use `scripts/process_extra_subs.py`,
identical logic). The order is fixed: **STRIP** (fix the text in place) → **DROP** (remove the
whole document) → **DEDUP** (Bloom filter).

---

## Headline cleaning math

```
   129.4M docs / 4.196B tokens      everything assembled, pre-clean
 →   kept 119.5M / 3.806B           first 200 curated subs, after clean + dedup
 → + recovered  9.4M / +328M        the 14 recovered subs (same pipeline)
 ─────────────────────────────────
 = ~128.9M docs / ~4.13B clean tokens

   Drops: duplicate (Bloom)                       6.48M docs
          non-Latin / boilerplate / short / symbol 3.38M docs
```

Audit finding: the dropped documents were **all genuine junk** — regional-script (Tamil /
Malayalam / Devanagari) text, moderator/bot copypasta, quote-only comments, and number/symbol
pastes. **0% non-Latin remains** in the output.

---

## STRIP — normalize and remove junk markup (don't drop the doc)

Two functions run in sequence inside `clean_pretrain_doc`: first `strip_quote_lines`, then
`deep_clean`. Emojis are **deliberately kept** — they're valid, on-vibe, and frontier models
keep them too.

| Step | What it does | Regex / mechanism |
|---|---|---|
| **Quote lines** | drop Reddit `>` quote lines (the user is quoting someone, not speaking) | `strip_quote_lines`: remove any line whose `lstrip()` starts with `>` |
| **HTML-entity unescape** | `&#32;`→space, `&quot;`→`"`, `&#x200b;`→a real zero-width char | `html.unescape` (run *first*, so unescaped zero-widths get caught by the later invisible-mark strip) |
| **Anonymization placeholders** | strip `<|url|>`, `<|phone|>`/`<|phonenumber|>`, `<|email|>`, `<|user(name)|>` | `_PLACEHOLDER` (case-insensitive, tolerant of spacing/`<<`/`>>`) |
| **HTML tags** | remove `<br> <b> <i> <u> <s> <strong> <em> <p> <span> <div> <hr> <ol> <ul> <li> <sup> <sub> <wbr>` | `_HTML_TAG` |
| **Citation / removed markers** | `[1]`, `[12]`, `[citation needed]`, `[removed]`, `[removed by reddit]`, `[deleted]` | `_CITATION` (`\[\s*(?:\d{1,3}|citation needed|removed…|deleted)\s*\]`) |
| **Media tags (bracketed)** | `[image]`, `(gif)`, `[video]`, `[sticker]`, `(attachment)`, etc. | `_MEDIA_TAG` |
| **Media tags (underscore)** | `___ IMAGE ___`, `__ Comments __`, `__removed__` — restricted to a media/placeholder word list so **real code dunders survive** (`__init__`, `__main__` are NOT stripped) | `_UNDERSCORE_TAG` (`_{2,}\s*(?:images?\|video\|gif\|link\|photo\|embed\|audio\|media\|comments?\|removed\|deleted)\s*_{2,}`) |
| **User refs** | strip Reddit `u/username` and `/u/username` (usernames/bots). **`r/subreddit` is KEPT** — it's topical, not noise | `_USER_REF` (`/?u/\w+`) |
| **Degenerate char runs** | collapse `aaaaaaaa`→`aaa` (any char repeated 7+ times → 3) | `_REPEAT_CHAR` (`(\S)\1{6,}` → `\1\1\1`) |
| **Final normalize** | Unicode **NFC**, strip invisible/zero-width/bidi control marks, collapse whitespace | `normalize`: `unicodedata.normalize("NFC", …)` + `_INVISIBLE.sub("", …)` + `\s+`→single space + strip |

The earlier `clean_comment` (Reddit ingestion, `src/v3gpt/data/reddit.py`) already did a first
markdown/URL pass: `[text](url)`→`text`, `html.unescape`, bare-URL removal, NFC. `deep_clean` is
the **second** pass over the assembled doc.

---

## DROP — remove the whole document

After stripping, four guards reject the document outright (`clean_pretrain_doc` returns `None`):

1. **Too short** — `len(text) < 12` after cleaning. (`min_len=12`.)
2. **Non-Latin script** — `is_latin(text)`: of the alphabetic characters, the fraction that are
   **non-ASCII letters must be ≤ 10%** (`max_other=0.10`). This is the single most important
   drop. The old filter only caught Devanagari; this catches **Tamil, Malayalam, Kannada,
   Telugu, Bengali, Devanagari, Cyrillic, CJK, and any other non-Latin-dominant** text — i.e.
   the wrong-language Reddit subs (`r/Kerala`=Malayalam, Tamil subs) that survived the
   name-filter. Keeps English + romanized Hinglish only.
3. **Mod/bot boilerplate** — `is_boilerplate(text)`: a single big `_BOILERPLATE` regex over the
   dominant copypasta — *"your post/comment has been removed"*, *"removed for violation"*,
   *"this action was performed automatically"*, *"I am a bot"*, *"beep boop"*, *"violation of
   (community) rule"*, *"use the megathread"*, *"monthly sticky/Q&A/megathread"*, *"dm me your
   telegram"*, `savevideobot`, `reddit video download`, `minimum account age`,
   *"contact the moderators of this"*, etc.
4. **Symbol-spam** — `sum(c.isalpha()) / len(text) < 0.40`: fewer than 40% of characters are
   letters ⇒ mostly numbers/symbols (number pastes, link soup, ASCII art) ⇒ drop.

Additionally, **at ingestion** (in `iter_comments` / `clean_comment`), comments are dropped if
the `author` ends in `bot` or is `AutoModerator`, or the body is `[removed]` / `[deleted]` /
empty — so those never even reach the deep clean.

---

## DEDUP — exact duplicates via a Bloom filter

In 129M comments the **identical** text repeats constantly: `"lol"` ~500K times, the same bot
template thousands of times. We keep **one copy of each unique exact string** and drop the carbon
copies. This removed **6.48M exact-duplicate documents**.

### Why a Bloom filter and not a `set()`

A Python `set()` of 100M+ distinct strings would cost roughly **~6 GB of RAM** (each string +
hash-table overhead). A Bloom filter answers the same *"have I seen this exact string before?"*
question in a **fixed ~170 MB**, regardless of how many strings it holds.

### How it works (`Bloom` in `scripts/clean_corpus.py`)

- A big array of bits, all initialized to 0. Sized for **n = 140,000,000** expected items at a
  **1% target false-positive rate** (`Bloom(140_000_000, fp=0.01)`); standard Bloom formulas give
  the bit-count `m = -n·ln(fp)/(ln2)²` and the number of hash functions `k = round(m/n·ln2)`.
- To test a string: derive two independent 63-bit hashes (`hash(s)` and `hash(s+"\x01")`),
  generate `k` bit positions via `(a + i·b) mod m`, and check them:
  - if **all `k` bits are already 1** → "seen before" → **drop** as a duplicate;
  - otherwise set those bits to 1 and **keep** the doc.
- It hashes the **whole exact string**, not words or meaning. So *"river bank"* and *"bank"* hash
  to unrelated bit positions and **both survive** — this is exact dedup, never
  similarity/semantic dedup.

### The trade-off

~1% false positives: a brand-new unique string can randomly collide with already-set bits and be
wrongly dropped. These collisions are **random, never similarity-based**, so the loss is ~1% of
uniques scattered uniformly — negligible on a 4B-token corpus, and well worth avoiding a
multi-GB exact set. (The 14-recovered-subs append in `process_extra_subs.py` uses a plain
in-memory `set()` of `hash(text)` for its own dedup, since that batch is small enough.)

---

## Pipeline at a glance

```
raw comment / line
  └─ ingestion clean_comment   strip md-links/URLs/entities, drop bots & [removed]/[deleted]
  └─ STRIP   strip_quote_lines + deep_clean   (entities, placeholders, tags, citations,
  │                                            media tags, u/ refs, char-runs, NFC+invisible+ws)
  └─ DROP    len<12  ·  non-Latin (>10% non-ASCII letters)  ·  mod/bot boilerplate  ·  <40% letters
  └─ DEDUP   Bloom filter (~170MB, ~1% FP)   drop exact duplicates
  └─→ {"text": ..., "source": ...}  →  data/processed/pretrain/shard_NNNN.jsonl
```
