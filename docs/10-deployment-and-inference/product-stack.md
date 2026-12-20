# Product stack — web app + logging backend

The shippable product around the model: a Next.js web app (chat + admin) and an
Express/Mongo backend that **only logs**. Built via multi-agent orchestration
against `app/SPEC.md` (the single source of truth) and `app/DESIGN.md` (the UI
spec). Source: `app/web/`, `app/server/`.

```
Next.js (app/web) on Vercel ──▶ Web Worker (transformers.js, WASM)   [inference: free, on-device]
        │  fire-and-forget analytics (visit / event / message / rating)
        ▼  HTTPS + CORS
Node+Express+Mongo (app/server) on AWS ──▶ logs ──▶ /admin dashboard + SFT/DPO export
```

No user auth — visitors are identified by fingerprint + IP geo. **The backend
never runs inference**; chat works even with the server completely down
(analytics silently no-ops).

---

## 1. Web app (`app/web/`)

Next.js 15 (App Router) + TypeScript + Tailwind v4. Deploys to **Vercel**.
Inference runs in a Web Worker (see
[export-and-browser-runtime.md](export-and-browser-runtime.md)).

### Routes

| Route | What |
|---|---|
| `/` | Chat UI (`src/app/page.tsx`). ChatGPT-faithful dark redesign per `app/DESIGN.md`. |
| `/admin` | Admin dashboard (`src/app/admin/page.tsx`), key-gated. |
| `/api/gif?q=` | Next route handler — Klipy GIF proxy (keeps the key server-side). |

> Test routes `/demo`, `/infer-test`, `/analytics-test` have been **removed**
> (verified — no such dirs under `src/app`). `DEPLOY.md` marks this done.

### Chat UI (`page.tsx` + `src/components/chat/`, `src/hooks/useChad.ts`)

- **ChatGPT-faithful dark** (`DESIGN.md`): 260px sidebar (bg `#141416`) with
  IndexedDB-backed recents (`src/lib/conversations.ts`), New-chat / Search rows,
  delete-on-hover; canvas `#1c1c1e`; centered greeting empty-state ("kya scene
  hai? bol."); user bubbles right-aligned rounded-3xl `#2b2b2e`, assistant text
  left with no bubble/avatar; one rounded-pill composer (radius 26px) with a
  32px send circle that turns accent `#e8b84b` on hover. The one signature
  accent: a 2px left bar on the active recent + the send-button hover.
- **Boot flow:** `idle → BootCard ("Load chad") → loading (progress bar) →
  ready`. The model is **not** auto-downloaded; the user clicks to start the
  ~119–472 MB download.
- **`useChad` hook** wraps the worker lifecycle: `load / switchModel / generate /
  stop`, exposing `status`, `device`, `isolated`, `activeModelId`. `generate`
  streams clean tokens via `onToken`, surfaces calc state via `onStatus`, gif
  phrase via `onGif`, and resolves `{ text, gifPhrase, calc? }`.
- **Model selector** (header `<Select>`) hot-swaps checkpoints from
  `src/lib/models.ts` (`chad-dpo`, `chad-dpo450`, `chad-v4f`, `chad-v2`) while
  keeping the conversation — disabled mid-load/generate.
- **Device label:** "WASM · multi-thread ⚡" (isolated) / "WASM · single-thread".
- **GIF toggle:** slim `Switch` below the composer, persisted in
  `localStorage['chad_gif_enabled']` (default ON). When OFF, `gifPhrase` is
  ignored, `/api/gif` is never fetched, and `GifPlayer` never renders.
- **Offline-first outbox** (`src/lib/sync.ts`): all analytics + chat persistence
  survive offline / backend-down and upsync on reconnect (see §4).

### GIF rendering (`GifPlayer.tsx`)

When a reply ends with `<gif>phrase</gif>` (stripped from the visible text), the
UI fetches `/api/gif?q=<phrase>` and renders the first result as
`<video autoPlay loop muted playsInline>`, rounded, **max-width 240px**. Fetching
→ tiny spinner; `{ url: null }` → render nothing. Never blocks the text reply.

---

## 2. Logging backend (`app/server/`)

Node + Express + MongoDB Atlas (db **`chad`**). Deploys to **AWS**. Entry
`src/index.mjs` (port `8080`, `trust proxy`, CORS from `CORS_ORIGIN`, 512 kb JSON
limit). **Logs only — never inference.** No server README; the API contract
lives in `app/SPEC.md`.

### Collections (db `chad`)

| Collection | Key fields |
|---|---|
| `visitors` | `visitorId` (unique), `firstSeen/lastSeen`, `visitCount`, `geo{ip,country,region,city,lat,lon}`, `device{ua,browser,browserVersion,os,deviceType,isMobile}`, `screen`, `language`, `timezone`, `hardwareConcurrency`, `deviceMemory`, `source{referrer,utm_*}` (first-touch), `modelDownloaded` |
| `sessions` | `sessionId` (unique), `visitorId`, `startedAt/endedAt`, `modelDownload{started,completed,durationMs}`, `threadMode`, `messageCount`, `errors[]` |
| `messages` | `messageId` (unique sparse), `sessionId`, `visitorId`, `turnIndex`, `prompt`, `response`, `modelVersion`, `params`, `latencyMs`, `tokPerSec`, `rating(1..5\|null)`, `createdAt`, + optional `gifPhrase`/`calcExpr`/`calcResult` |
| `events` | `eventId` (unique sparse), `visitorId`, `sessionId`, `type`, `data`, `ts` |

Indexes ensured at startup (`src/db.mjs`): unique on `visitorId`,
`sessions.sessionId`, `messages.messageId` (sparse), `events.eventId` (sparse),
plus time/lookup indexes.

### API (Express, base `/api`)

**Public** (no auth; fire-and-forget; all upserts idempotent on client ids):

| Endpoint | Body → effect |
|---|---|
| `GET /api/health` | `{ ok:true }` |
| `POST /api/visit` | upserts `visitors` (first-touch source kept) + `sessions` by client `sessionId`. Server derives geo (`geoip-lite`, offline) + parses UA (`ua-parser-js`) from the request. Returns `{ ok, visitorId, sessionId }`. |
| `POST /api/event` | type ∈ `download_start\|download_complete\|first_message\|error\|session_end`. Upserts by `eventId`; side-effects (download flags, `session_end`, error push) fire **only on new insert**. |
| `POST /api/message` | upserts `messages` by `messageId`; increments `sessions.messageCount` **only on new insert**. |
| `POST /api/rating` | upserts `messages` by `messageId` setting `rating` (works even if it arrives before the message — stub doc fills in later). |

**Admin** (`src/routes/admin.mjs`, header `x-admin-key: <ADMIN_KEY>`):

| Endpoint | Returns |
|---|---|
| `GET /api/admin/stats` | totals, new users (today/d7/d30), messages, sessions, model downloads, `avgRating` + `ratingDist`, top `sources`, `geo`, `devices`, `messagesOverTime`, `downloadsOverTime` (single concurrent aggregation). |
| `GET /api/admin/messages?limit=&skip=&minRating=` | recent conversations, newest first (limit capped at 200). |
| `GET /api/admin/visitors?limit=&skip=` | visitors, newest first. |

### Env (`server/.env`, gitignored)

`MONGODB_URL` · `ADMIN_KEY` · `PORT=8080` · `CORS_ORIGIN` (`*` or comma list).

---

## 3. Admin dashboard (`/admin`)

Client page at `src/app/admin/page.tsx`, components in `src/components/admin/`:

- **Key gate** (`key-gate.tsx`): enter `ADMIN_KEY`, stored in `sessionStorage`,
  sent as `x-admin-key`. Validated by a probe call to `/api/admin/stats`
  (401 → "Invalid admin key").
- **Panels** (all reuse the component library): KPI cards (`@number-flow/react`),
  time-series charts (recharts), breakdown charts (rating/sources/devices),
  geo map (dotted-map), paginated conversations table
  (`@tanstack/react-table`).

> Note: the admin key is held client-side and sent to the AWS backend directly.
> `DEPLOY.md` flags optional future hardening: proxy admin calls through a Next
> route so the key never reaches the browser.

---

## 4. Offline-first outbox (`src/lib/sync.ts` + `src/lib/analytics.ts`)

So no chat/analytics data is lost when offline or the backend is down. **The
frontend owns identity** — all ids are client-generated so retries are safe:

- `visitorId` — FingerprintJS (`@fingerprintjs/fingerprintjs`), cached in
  localStorage (random-uuid fallback if FP fails).
- `sessionId` — `crypto.randomUUID()`, persisted in localStorage.
- `messageId` — uuid per assistant turn, returned **synchronously** by
  `logMessage` so the bubble gets it immediately (used by both message + rating).
- `eventId` — uuid per event.

`analytics.ts` routes visit/event/message/rating **through** `sync.enqueue()` (a
durable FIFO outbox in `localStorage['chad_outbox']`), not direct fetch. The
outbox flushes on app load, the `online` event, a ~30 s interval, and right
after enqueue; drops on HTTP 2xx, keeps + backs off on network failure.
`session_end` is the one exception — sent via `navigator.sendBeacon` so it
survives page unload. Chat history is persisted to **IndexedDB**
(`conversations.ts`) so a refresh restores the conversation. The UI shows an
"offline — will sync" badge + a pending count. Everything is SSR-safe and
never-throws — the backend being down can't break chat.

---

## 5. The data flywheel — feedback → SFT re-export

5-star feedback per reply → `messages.rating`. `server/scripts/export-sft.mjs`
turns the logged conversations back into finetuning data:

```bash
cd app/server
node scripts/export-sft.mjs > chad_sft.jsonl                 # all turns
node scripts/export-sft.mjs --min-rating 4 > chad_good.jsonl # only 4★+
```

- **SFT mode (default):** one JSONL line per turn,
  `{"text":"<|user|>{prompt}<|assistant|>{response}<|endoftext|>"}` — exactly the
  trainer's SFT format. `--min-rating N` filters on the star rating.
- **DPO mode (`--dpo`):** currently a **stub** — prints a placeholder; the
  intended logic pairs `(sessionId, turnIndex)`, picks highest-rated `chosen` /
  lowest-rated `rejected`. Not yet implemented.

Real chats → ratings → JSONL → next finetune → publish `chad-<newver>`. That
closes the loop.

---

## 6. GIF integration (Klipy)

Tenor is closed to new clients, so chad uses **Klipy** via a Next route handler
(`src/app/api/gif/route.ts`, `runtime = 'nodejs'`) that keeps the key
server-side: `GET /api/gif?q=<phrase>` →
`https://api.klipy.com/api/v1/<KLIPY_API_KEY>/gifs/search?q=…&per_page=8&rating=pg-13`.
Returns the **first** result, preferring `file.md.mp4` → `md.webp` → `md.gif` →
`sm.mp4`, as `{ url, width, height, title }`. No result / error / missing key →
`{ url: null }` (client drops silently). **The key is never exposed to the
browser** — set `KLIPY_API_KEY` in `web/.env.local` (and in Vercel env on
deploy). 5-second fetch timeout; light CDN cache.

---

## 7. Deploy & security checklist

**Status (2026-06-24): prepped, NOT yet deployed.** Backend runs locally;
frontend is Vercel-ready. Source: `app/web/DEPLOY.md`.

**Frontend → Vercel:** `cd app/web && vercel login && vercel deploy --prod`.
Set `NEXT_PUBLIC_API_URL` to the AWS backend URL (leave unset until AWS is up —
chat still works). The gitignored `public/models/` is uploaded from disk by
`vercel deploy`; cached immutable for 1 year via `next.config.ts`.

**Backend → AWS:** host `app/server` (EC2/App Runner/Lightsail/ECS); set
`MONGODB_URL` (Atlas, db `chad`), `ADMIN_KEY`, `PORT`,
`CORS_ORIGIN=https://<vercel-domain>`; then point the frontend's
`NEXT_PUBLIC_API_URL` at it and redeploy.

| Item | Status |
|---|---|
| Rotate MongoDB Atlas password (shared in chat) + update `server/.env` | ☐ pending |
| Rotate Klipy `KLIPY_API_KEY` (pasted in chat) | ☐ pending |
| Set `NEXT_PUBLIC_API_URL` (Vercel) + `CORS_ORIGIN` (backend) once AWS is up | ☐ pending |
| Remove test routes `/demo` `/infer-test` `/analytics-test` | ✅ done |
| Cross-engine inference verified (Chromium/Firefox/WebKit) | ✅ done |
| Vercel login + AWS host | ☐ pending |

> **Local-dev port gotcha (from project memory, not in repo):** port `3000` is
> taken by the author's Hermes WhatsApp bridge — run `app/web` on `3100+`
> locally. (The backend defaults to `8080`, the prototype to Vite `5173`.)
> **Secrets** live only in gitignored `.env` / `.env.local`; never hardcoded
> (verified — no Mongo URI or admin key in source).
