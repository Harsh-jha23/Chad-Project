# Reddit-from-Torrent Pipeline

This is the exact process that produced **~3.98B tokens (~96%)** of the pretraining corpus —
real comments from **214 Indian subreddits** (200 curated + 14 recovered). It pulls bulk
Reddit text **without Reddit's API and without rate limits** by selectively downloading
per-subreddit files from the Pushshift / Watchful1 archive on Academic Torrents.

A source-agnostic runbook for *any* set of communities lives at
[`docs/pulling_reddit_community_data.md`](../pulling_reddit_community_data.md). This file
documents the specific v3GPT run.

---

## The one idea: by-subreddit, not by-month

Pushshift dumps exist in **two organizations of the same data**:

| Organization | File names | Use it? |
|---|---|---|
| **By month** | `RC_2020-03.zst` — one month, *all* subreddits interleaved | **No** — to get one community you'd download ~4 TB and scan it |
| **By subreddit** | `india_comments.zst` — one community per file | **Yes** — download only the files you want |

We used the **by-subreddit** torrent. A `.torrent` file is just a small (~few MB) bencode-encoded
**catalog** listing every file + its size. You parse it to find and select the files you want
**without downloading any data**, then hand only those file indices to the torrent client.

> Do **not** use the by-month torrent hashes `30dee5f0406da7a353aff6a8caa2d54fd01f2ca1` or
> `3d426c47c767d40f82c7ef0f47c3acacedd2bf44`. Those are the wrong organization.

---

## The torrent used

- **Per-subreddit dumps** (top ~40k subreddits, 2005 → 2025-12):
  hash `3e3f64dee22dc304cdd2546254ca1f8e8ae542b4`
- Metadata URL:
  `https://academictorrents.com/download/3e3f64dee22dc304cdd2546254ca1f8e8ae542b4.torrent`
- These are re-published roughly yearly; to find the newest, web-search
  *"Watchful1 subreddit comments submissions academic torrents"* and pick the latest year.
- Each subreddit comes as `<sub>_comments.zst` (the conversational bulk we want) and
  `<sub>_submissions.zst` (post titles/selftext, smaller, optional — **not** used here).

---

## Step 1 — download the catalog (not the data)

```bash
curl -sL --max-time 120 -o persub.torrent \
  "https://academictorrents.com/download/3e3f64dee22dc304cdd2546254ca1f8e8ae542b4.torrent"
```

The result, `persub.torrent`, is the small bencode catalog — present at the repo root.

## Step 2 — bencode-parse the catalog, name-filter to Indian subs

A ~15-line hand-rolled **bencode** decoder (`bdecode`, duplicated in
`scripts/select_download.py` and `scripts/discover_subs.py`) reads `persub.torrent` into a dict,
and `meta[b'info'][b'files']` yields **all 79,955 subreddit files** with their lengths — parsed
entirely in memory, **with zero bytes of dump data downloaded**.

We then **name-filter** the file list down to Indian communities. The selection discipline is
**keep-set BY NAME** — match `<sub>_comments.zst` against a curated set of subreddit names, never
a fuzzy/substring web of keywords across the download:

- **200 curated subs** — the canonical list lives in `data/INDIA_subreddits_found.txt`
  (e.g. `r/india` 2315.5 MB, `r/indiasocial` 1427.9 MB, `r/JEENEETards` 936.0 MB,
  `r/IndianTeenagers` 775.6 MB, `r/IndiaSpeaks` 765.2 MB, …).
- **14 recovered subs** — added in a later pass (`scripts/process_extra_subs.py` `WANT` set):
  `jee, neet, jee27tards, vitards, cuetards, bitsatards, ndatards, medicoretards, ipmattards,
  iattards, abcdesis, desimemes, kollywood, tollywood`. Coaching/exam-prep and a couple of
  regional meme subs that the first curation missed.

For each matched file we record its **1-based aria2 index** (`idx + 1` — a Python `enumerate` is
0-based but `aria2 --select-file` is 1-based) and write the comma-joined indices to a file
(`indices.txt` / `data/raw/new_indices.txt`). `scripts/discover_subs.py` is the discovery tool
that surfaced *new* Indian meme/teen/roast subs from the catalog by vibe-token regex, feeding the
curated set.

> **Keyword false-positive trap:** substring matching on `"india"` also hits
> **India**na / **India**napolis, and `"desi"` hits de**si**gn. The curated `wanted()` rule
> explicitly excludes `indiana*`/`indianapolis*`. Always review the printed list + total GB
> before downloading.

## Step 3 — selective download with aria2c

```bash
aria2c --dir=./reddit_dumps \
  --select-file="$(cat indices.txt)" \
  --file-allocation=none \          # CRITICAL — see below
  --continue=true --seed-time=0 \
  --enable-dht=true --bt-enable-lpd=true --bt-max-peers=200 \
  --max-connection-per-server=16 --summary-interval=120 \
  persub.torrent
```

- **`--select-file=<1-based,indices>`** — pulls *only* the chosen `.zst` files out of the
  79,955-file torrent.
- **`--file-allocation=none`** — **REQUIRED**. Without it, aria2 preallocates the entire torrent's
  size (the full multi-TB archive) on disk *before* downloading a single byte. With `none`, it
  allocates lazily.
- Resumable (`--continue=true`) — safe to stop/restart. Throughput is seeder-bound; ~20 GB took
  on the order of a couple of hours. Run in the background for big pulls.

Downloads landed in `data/raw/reddit_dumps/` (the 200 curated) and
`data/raw/reddit_dumps_extra/` (the 14 recovered), both under a
`reddit/subreddits25/` subpath.

### The piece-spillover gotcha (the one that wasted time)

**BitTorrent splits the whole torrent into fixed-size *pieces*, and a piece straddles file
boundaries.** When you `--select-file` a subset, aria2 must download every piece that *touches*
a wanted file — which means it also pulls the **adjacent neighbor files** sharing those boundary
pieces. In practice the download dragged in **~2–3× extra adjacent files**: the wrong-language
neighbors, NSFW subs, and `*_submissions.zst` files that happened to sit next to a wanted
`*_comments.zst` in the torrent's file ordering.

**Consequence:** the bytes on disk are *not* a clean keep-set. You **must re-filter by exact file
name before converting**, never just convert everything in the download directory:

- `scripts/process_reddit_dumps.py` walks `data/INDIA_subreddits_found.txt` and only opens
  `<name>_comments.zst` for names on the list (and additionally drops NSFW sub names via the
  `_NSFW` regex — `nude|cum|sex|porn|gonewild|onlyfans|…`).
- `scripts/process_extra_subs.py` matches only its 14-name `WANT` set.

**Wrong-language landmine:** some "Indian" subreddit *names* are actually regional-language
communities — `r/Kerala` is **Malayalam**, `r/TamilNadu`/Kollywood-adjacent subs skew **Tamil**.
These are the wrong *language* for a romanized-Hinglish corpus even though they're the right
*country*. They survive the name-filter but are caught downstream by the non-Latin script drop in
`clean_pretrain_doc` (see [`cleaning-and-dedup.md`](./cleaning-and-dedup.md)).

## Step 4 — decompress (long-distance zstd) and stream the text

The dumps use zstandard with **long-distance matching** (`--long=31`, a 2³¹-byte window). A
default decompressor rejects them with *"frame requires too much memory."* You **must** opt into
the large window. From `src/v3gpt/data/reddit_dumps.py`:

```python
_WINDOW = 2**31          # 2 GB window — required for these dumps
_CHUNK  = 2**24          # 16 MB read chunks — never load a multi-GB file whole

def read_lines_zst(path):
    dctx = zstandard.ZstdDecompressor(max_window_size=_WINDOW)   # the critical flag
    with open(path, "rb") as fh:
        reader = dctx.stream_reader(fh)
        buffer = ""
        while True:
            chunk = reader.read(_CHUNK)
            if not chunk:
                break
            buffer += chunk.decode("utf-8", "ignore")
            lines = buffer.split("\n")
            buffer = lines.pop()        # carry the trailing partial line over
            yield from lines
        if buffer.strip():
            yield buffer
```

Each line is one comment as NDJSON. `iter_comments()` then:

1. `json.loads` the line (skip on `JSONDecodeError`);
2. drop the comment if `author` ends in `bot` or is `AutoModerator`;
3. take the **`body`** field, run it through `clean_comment` (strip markdown links → keep link
   text, HTML-entity unescape, drop bare URLs, NFC-normalize) from `src/v3gpt/data/reddit.py`;
4. drop if `< 12` chars or **not romanized** (`is_romanized`, Devanagari-ratio ≤ 0.20).

The kept bodies are written as `{"text": body, "source": "reddit_<sub>"}` into
`data/processed/reddit.jsonl`, which then feeds `build_pretrain_corpus.py` and the deep clean.
(The 14 recovered subs skip `reddit.jsonl` and are cleaned + appended straight to the final
shards by `process_extra_subs.py`.)

---

## Niche subs not in the catalog — PullPush live scrape

The per-subreddit torrent only covers the **top ~40k subreddits** (the catalog's selective
download set). Smaller/newer Indian subs aren't in it. For those, `scripts/scrape_reddit.py`
(driving `scrape_subreddit` in `src/v3gpt/data/reddit.py`) pulls comments **live from PullPush**
— a third-party Reddit archive serving plain JSON with **no account, app, or OAuth**:

- Walks each subreddit's comments **backwards in time**, paginating by `created_utc`
  (`?subreddit=<sub>&size=100&sort=desc&sort_type=created_utc&before=<epoch>`).
- **Resumable** — re-reads the JSONL already written, continues from the oldest comment saved,
  so a big pull can be chunked or interrupted without loss or duplication.
- Backs off on failures (longer sleep on HTTP 429 rate-limit) and stops a sub after two empty
  pages in a row (archive end). Same bot/removed/length/romanized hygiene as the torrent path.
- Output: one JSONL per sub under `data/raw/reddit/`.

---

## Gotchas checklist (so the next run skips them)

1. **By-month vs per-subreddit** — the most common mistake. By-month can't give you one community.
2. **`--file-allocation=none`** — else aria2 preallocates the full multi-TB torrent before
   downloading a byte.
3. **`max_window_size=2**31`** when decompressing — Pushshift long-distance dumps need it.
4. **`--select-file` is 1-based**, Python `enumerate` is 0-based — add 1.
5. **Piece spillover** — selective download drags in ~2–3× adjacent neighbor files; **filter the
   keep-set BY NAME before converting**.
6. **Keyword false positives** — `india`→Indiana, `desi`→design; curate the name set.
7. **Wrong language by country** — `Kerala`=Malayalam, Tamil subs=Tamil; caught later by the
   non-Latin drop, but don't expect them to contribute Hinglish.
8. **Comments vs submissions** — `_comments.zst` is the conversational bulk; `_submissions.zst`
   is post titles/selftext (unused here).
