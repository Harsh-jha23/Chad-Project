# Runbook: Pull bulk text from specific Reddit communities (no Reddit API)

**Goal:** Download *all comments* from chosen subreddits (e.g. Indian communities) as
bulk training text — without Reddit's API, without rate limits — by selectively
pulling per-subreddit files from the Pushshift / Watchful1 dumps on Academic Torrents.

**Hand this doc to an agent and say: "follow this runbook to pull comments from
subreddits matching <my keywords>."**

---

## The one idea you must understand first

Pushshift dumps exist in **two organizations of the same data**:

| Organization | File names | Use it? |
|---|---|---|
| **By month** | `RC_2020-03.zst` (one month, *all* subreddits interleaved) | ❌ No — to get one community you'd download all 4 TB and scan it |
| **By subreddit** | `india_comments.zst` (one community per file) | ✅ **Yes** — download only the files you want |

➡️ **Always use the BY-SUBREDDIT torrent.** A `.torrent` file is just a small catalog
(a few MB, "bencode" encoded) listing every file + size — you parse it to find/select
files **without downloading any data**. The Academic Torrents *website* does NOT let you
search or click files inside a torrent; you do it with a script (below) or a torrent
client like qBittorrent (its file list has a search box + per-file checkboxes).

---

## The torrent to use

- **Per-subreddit dumps** (top ~40k subreddits, 2005 → 2025-12):
  hash `3e3f64dee22dc304cdd2546254ca1f8e8ae542b4`
  metadata URL: `https://academictorrents.com/download/3e3f64dee22dc304cdd2546254ca1f8e8ae542b4.torrent`
- These get updated yearly — to find the newest, web-search
  **"Watchful1 subreddit comments submissions academic torrents"** and pick the latest year.
- ❌ Do **not** use `30dee5f0406da7a353aff6a8caa2d54fd01f2ca1` or
  `3d426c47c767d40f82c7ef0f47c3acacedd2bf44` — those are the by-month dumps.

---

## Prerequisites

```bash
pip install zstandard          # to decompress the dumps
brew install aria2             # torrent client with selective download (macOS)
```

---

## Step 1 — download the torrent catalog (not the data)

```bash
curl -sL --max-time 120 -o persub.torrent \
  "https://academictorrents.com/download/3e3f64dee22dc304cdd2546254ca1f8e8ae542b4.torrent"
```

## Step 2 — parse the catalog and pick your communities

Save as `pick_subs.py`, edit the `KEYWORDS`/`CURATED` for your target communities, run it.
It prints matches and writes the torrent file indices aria2 needs.

```python
# pick_subs.py
def bdecode(d, i=0):
    c = d[i:i+1]
    if c == b'i':
        j = d.index(b'e', i); return int(d[i+1:j]), j+1
    if c == b'l':
        i += 1; out = []
        while d[i:i+1] != b'e':
            v, i = bdecode(d, i); out.append(v)
        return out, i+1
    if c == b'd':
        i += 1; out = {}
        while d[i:i+1] != b'e':
            k, i = bdecode(d, i); v, i = bdecode(d, i); out[k] = v
        return out, i+1
    j = d.index(b':', i); n = int(d[i:j]); return d[j+1:j+1+n], j+1+n

meta, _ = bdecode(open("persub.torrent", "rb").read())
files = meta[b'info'][b'files']

# ---- EDIT THIS: which communities do you want? ----
CURATED = set("india indiasocial indiaspeaks delhi mumbai bangalore bakchodi "
              "JEENEETards Btechtards IndianDankMemes IndianTeenagers".lower().split())
def wanted(sub):
    s = sub.lower()
    if s in CURATED: return True
    # prefix rule (catches indian*, but exclude US false-positives)
    if s.startswith("indiana") or s.startswith("indianapolis"): return False
    return s.startswith("india") or s.startswith("indian")
# ---------------------------------------------------

picked = []
for idx, f in enumerate(files):                       # idx is 0-based...
    fn = "/".join(p.decode("utf-8", "replace") for p in f[b'path']).rsplit("/", 1)[-1]
    if fn.endswith("_comments.zst") and wanted(fn[:-len("_comments.zst")]):
        picked.append((idx + 1, fn[:-len("_comments.zst")], f[b'length']))  # ...aria2 is 1-based

picked.sort(key=lambda x: -x[2])
print(f"{len(picked)} files, {sum(s for _,_,s in picked)/1e9:.1f} GB total")
for _, name, size in picked[:50]:
    print(f"  {size/1e6:8.1f} MB  {name}")
open("indices.txt", "w").write(",".join(str(i) for i, _, _ in picked))
```

```bash
python pick_subs.py        # review the list + total GB before downloading
```

> **Watch for keyword false positives:** "desi" matches "de**si**gn", "india" matches
> "**India**na"/"**India**napolis". Curate the list until it's clean.

## Step 3 — download ONLY those files

```bash
aria2c --dir=./reddit_dumps \
  --select-file="$(cat indices.txt)" \
  --file-allocation=none \            # ⚠️ REQUIRED — without this aria2 preallocates the WHOLE torrent size first
  --continue=true --seed-time=0 \
  --enable-dht=true --bt-enable-lpd=true --bt-max-peers=200 --max-connection-per-server=16 \
  --summary-interval=120 \
  persub.torrent
```

Resumable — safe to stop/restart. Speed depends on seeders (expect a few MB/s; ~20 GB ≈ ~2h).
Run it in the background for big pulls.

## Step 4 — decompress + extract the text

⚠️ These `.zst` files use **long-distance matching** — a normal decompressor fails with
"frame requires too much memory". You **must** set a large `max_window_size`. Each file is
newline-delimited JSON, one comment per line; the text is in the `body` field.

```python
import json, zstandard

def read_lines_zst(path):
    dctx = zstandard.ZstdDecompressor(max_window_size=2**31)   # ⚠️ the critical flag
    with open(path, "rb") as fh:
        reader = dctx.stream_reader(fh)
        buf = ""
        while True:
            chunk = reader.read(2**24)                          # 16 MB at a time (never load whole file)
            if not chunk: break
            buf += chunk.decode("utf-8", "ignore")
            lines = buf.split("\n"); buf = lines.pop()
            yield from lines
        if buf.strip(): yield buf

for path in ["reddit_dumps/.../india_comments.zst"]:
    for line in read_lines_zst(path):
        if not line: continue
        try: c = json.loads(line)
        except json.JSONDecodeError: continue
        body = c.get("body", "")
        author = c.get("author", "")
        if body in ("[removed]", "[deleted]", "") or str(author).lower().endswith("bot"):
            continue
        # body is your training text -> clean / dedup / write out as you like
        print(body)
```

(In this repo, Steps 4's logic already exists, tested, in `src/v3gpt/data/reddit_dumps.py`
— `read_lines_zst()` and `iter_comments()`.)

---

## The gotchas that wasted time (so the next agent skips them)

1. **Monthly vs per-subreddit** — the most common mistake. By-month torrents can't give you one community.
2. **`--file-allocation=none`** — otherwise aria2 spends ages preallocating the full torrent size before downloading a byte.
3. **`max_window_size=2**31`** when decompressing — Pushshift dumps need it; default fails.
4. **Keyword false positives** — `desi`→`design`, `india`→`Indiana`. Curate.
5. **aria2 `--select-file` indices are 1-based**, but a Python `enumerate` is 0-based — add 1.
6. **Submissions vs comments** — `_comments.zst` = the conversational bulk; `_submissions.zst` = post titles/selftext (smaller, optional).

---

## To target different communities

Just change `CURATED` / `wanted()` in Step 2 (e.g. for Pakistani subs, gaming subs, etc.).
Everything else is identical.
