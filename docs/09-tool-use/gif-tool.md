# GIF tool — `<gif>phrase</gif>`

The GIF tool is a **trailing decoration**, not a protocol. The model appends a single
`<gif>phrase</gif>` to the *end* of an otherwise normal reply, in the **same generation** (no
round-trip, no second turn). The runtime strips the tag from the visible text, uses the `phrase` to
fetch a short looping video, and renders it inline under the reply.

## Tag format

```
<some normal in-character reply> <gif>phrase</gif>
```

- Plain BPE, **no new vocabulary** (same 32k vocab as everything else; max token id 31999 < 32000).
- Always a **single trailing** tag at the end of a reply (per `app/SPEC.md`: *"gif is ALWAYS a
  single trailing `<gif>phrase</gif>` at the end of a reply"*).
- Detected at runtime by regex anchored to end-of-string:
  `/<gif>([\s\S]*?)<\/gif>\s*$/`.

## Training-data baking — ALL tags kept, no downsampling

In SFT, **every** LLM-added `<gif>` tag is baked into the data as-is (user demand — no downsampling,
no ratio-meshing). From `scripts/build_sft_v4.py`:

```python
# gif: bake EVERY LLM-added <gif> tag (no downsampling) — skip only if the phrase has devanagari.
for r in qa:
    g = r.get("gif")
    if g and not DEV.search(g):
        r["_gif"] = True
```

and in `to_tokens`, the phrase is appended to the assistant reply (so it gets loss like the rest of
the reply):

```python
a = rec["a"] + (f" <gif>{rec['gif']}</gif>" if rec.get("_gif") else "")
```

Only single-turn `qa` records (distill + convo) carry gifs; multi-turn and calc records do not get
gifs appended.

### Baking rate

| Dataset | Replies carrying `<gif>` | Source |
| ------- | ------------------------ | ------ |
| **SFT v4** | **38.7% (≈39%)** | `data/processed/sft_v4/meta.json` → `"gif_frac": 0.387` |
| **DPO chosen** | **41%** (6008 / 14805) | `dpo/pairs/dpo_pairs.jsonl` (verified count) |
| DPO rejected | 11% (1661 / 14805) | same — a gif correlates with the *better* response |

The ~39% (SFT) and 41% (DPO chosen) match the project anchor. Note DPO *training* itself **stripped**
gif tags as a confound (`scripts/build_dpo_kernel.py`: *"`<gif>` tags stripped (confound)"*) — the
41% figure describes the *chosen-response distribution before stripping*, i.e. how often the better
of a pair happened to end in a gif, not what DPO optimized on.

## Browser runtime — Klipy proxy

The gif is fetched server-side through a Next.js route handler so the API key stays off the client.

### Why Klipy (not Tenor)

The notebooks (`inference_sft_v4_final.ipynb`) and an early SPEC draft reference **Tenor** ("the
frontend sends the phrase to Tenor"), but the **shipped runtime uses Klipy** — Tenor closed its API
to new clients, so Klipy is the replacement provider. (Anchor-confirmed: *"Tenor closed to new
clients."*) Where docs/notebooks say "Tenor," read "Klipy" for the actual deployment.

### Flow

```
reply text … <gif>phrase</gif>
   │  worker: stripToolTags() removes the tag from visible text;
   │          extractGifPhrase() pulls out `phrase`, reports it on the `done` message
   ▼
GifPlayer (client) → GET /api/gif?q=<phrase>
   ▼
/api/gif route (nodejs runtime) → GET
   https://api.klipy.com/api/v1/${KLIPY_API_KEY}/gifs/search?q=<enc>&per_page=8&rating=pg-13
   ▼
pick first result, file preference:  file.md.mp4 → file.md.webp → file.md.gif → file.sm.mp4
   ▼
return { url, width, height, title }    (or { url: null } on no-result/error/missing-key)
   ▼
GifPlayer renders:
   <video src autoPlay loop muted playsInline width height
          className="rounded-xl object-cover" style={{maxWidth: 240px, display: block}} />
```

### Runtime details

- **`app/web/src/app/api/gif/route.ts`** — `GET /api/gif?q=<phrase>`, `runtime = 'nodejs'`,
  `revalidate = 60`. Calls Klipy `gifs/search` with `per_page=8&rating=pg-13`, 5-second timeout
  (`AbortSignal.timeout(5000)`). Returns the **first** item via `pickVariant()`, preferring
  `md.mp4` → `md.webp` → `md.gif` → `sm.mp4`. Sets `Cache-Control: public, s-maxage=60,
  stale-while-revalidate=300`.
- **`app/web/src/components/chat/GifPlayer.tsx`** — fetches `/api/gif?q=…` on mount; while loading
  shows a tiny 3-dot spinner; on `url: null` (no match / error) renders **nothing**; on success
  renders the `<video autoPlay loop muted playsInline>` (rounded, `max-width: 240px`). Never blocks
  or delays the text reply.
- **Streaming suppression** — in the worker, once `<gif` appears in the accumulating reply text,
  token emission to the UI stops (`gifSuppressed = true`), so the raw tag is never streamed into the
  chat bubble. The clean text is finalized at the end via `stripToolTags`/`stripGifTags`.

### Key management

- `KLIPY_API_KEY` lives **server-side only** (`process.env.KLIPY_API_KEY`, set in
  `app/web/.env.local`). It is embedded in the upstream Klipy URL path inside the route handler and
  **never reaches the browser** — the client only ever calls the same-origin `/api/gif` proxy.
- If the key is unset, the route logs a warning and returns `{ url: null }` → `GifPlayer` silently
  renders nothing (graceful degradation; the text reply is unaffected).

## Bottom line

gif is the low-risk, high-payoff tool: one trailing tag, no protocol, ~39–41% of replies carry one,
all baked in by user demand. The only operational dependency is the Klipy key (server-side), and
every failure mode — no match, timeout, missing key — degrades silently to "no video, text still
shown."
