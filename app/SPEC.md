# chad — product build spec (single source of truth)

This is the shared contract for all sub-agents building the **chad** product.
Read this fully before doing anything. Do not deviate from the contract without
flagging the orchestrator.

## What we're building

A browser-based chat app for a 100M-param Hinglish model ("chad") plus a logging
backend + admin dashboard. **Inference runs 100% in the user's browser** (free,
on-device). The backend ONLY logs analytics + conversations (for observability and
future finetuning). No user auth — visitors identified by fingerprint + IP geo.

```
Next.js (web/) on Vercel ──▶ Web Worker (transformers.js, WASM+int8)   [inference: free, on-device]
        │  analytics events (visit, download, message, rating)
        ▼  HTTPS + CORS
Node+Express+Mongo (server/) on AWS ──▶ logs ──▶ admin dashboard (/admin in web) + SFT/DPO export
```

## Repo layout

- `app/web/` — Next.js 15 (App Router) + TypeScript + Tailwind v4. Chat at `/`, admin at `/admin`.
- `app/server/` — Node + Express + MongoDB.
- `app/SPEC.md` — this file.

Reference material (read, don't modify):
- `browser-chat/` — the VERIFIED Vite prototype. `browser-chat/src/worker.js` is the
  source of truth for inference logic. `browser-chat/test_browser.mjs` is the e2e test.
- `browser-chat/public/models/chad-v2/` — the model files (config.json, tokenizer.json,
  tokenizer_config.json, generation_config.json, onnx/model_quantized.onnx ≈125MB).
- `/Users/vermarjun/Desktop/ComponentLibrary/` — the component library to REUSE from.

## HARD RULES

1. **Reuse components from `/Users/vermarjun/Desktop/ComponentLibrary`. NEVER build a
   UI component from scratch.** Vendor (copy) the files you need into `web/` and install
   their npm deps. The library is shadcn-style: base primitives in
   `ComponentLibrary/src/components/ui/*.tsx`; blocks in `ComponentLibrary/registry/<source>/*.tsx`;
   `cn` util in `ComponentLibrary/src/lib/utils.ts`; Tailwind v4 theme/globals in
   `ComponentLibrary/src/app/globals.css` (or wherever the theme tokens live).
2. **Do not change the inference behavior.** Keep WASM + int8 (`dtype: 'q8'`, `device: 'wasm'`),
   the warmup, the chat format, the sampling params. No WebGPU (it produces garbage with int8).
3. **Secrets only in gitignored `.env`.** Never hardcode the Mongo URI or admin key in source.
4. If something is ambiguous or blocked, STOP and report to the orchestrator with specifics.
   Do not invent product behavior.

## Inference (port from `browser-chat/src/worker.js`)

- Model served as static asset at `web/public/models/chad-v2/` → fetched from `/models/chad-v2/...`.
  In the worker: `env.allowRemoteModels=false; env.allowLocalModels=true; env.localModelPath='/models/';`
- Load: `AutoModelForCausalLM.from_pretrained('chad-v2', { dtype:'q8', device:'wasm' })` +
  `AutoTokenizer`. Set `env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? undefined : 1`.
- Warmup: generate 1 token after load (pre-compile kernels), then post `ready` with
  `{ device, isolated: self.crossOriginIsolated }`.
- Chat format (manual; tokenizer post_processor is null so encode adds nothing):
  build string `<|user|>{u}<|assistant|>{a}<|endoftext|>...<|user|>{u}<|assistant|>` and
  encode with `add_special_tokens:false`. Special ids: user=2, assistant=3, eos=0.
- Generate: `{ max_new_tokens:200, do_sample:true, temperature:0.8, top_p:0.9,
  repetition_penalty:1.3, eos_token_id:0, streamer }`. Stream tokens with `TextStreamer`
  (skip_prompt, skip_special_tokens). Support interrupt via `InterruptableStoppingCriteria`.
- Context 1024: drop oldest turn-pairs to fit (~960 token budget).
- Next.js specifics: worker via `new Worker(new URL('./worker.ts', import.meta.url))`.
  Set COOP/COEP headers in `next.config` for multi-thread WASM:
  `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: credentialless`.
  Avoid bundling node-only onnxruntime (follow the HF transformers.js + Next.js guidance).
- MUST still pass an e2e browser test (adapt `browser-chat/test_browser.mjs`): correct
  Hinglish output in Chromium/Firefox/WebKit. The orchestrator runs this.

## Component reuse map (use these, vendor as needed)

Base primitives (from `ComponentLibrary/src/components/ui/`): button, textarea, input,
input-group, card, scroll-area, avatar, badge, tooltip, dialog, sheet, dropdown-menu,
sonner, progress, skeleton, separator, tabs, table, select, calendar, command, chart,
pagination, switch, label.

Chat surface: card/scroll-area (shell), textarea+button (composer), avatar/badge/skeleton
(messages + typing), `sonner`+tooltip+progress (status/download), origin-ui rating block
`comp-315`/`comp-316`/`comp-317` (5-star feedback), code-block (render code in replies).

Admin surface: stats blocks (`registry/dashboards/` + `stats-minimal/stats-section/
stats-bento/stats-banner/advanced-stats`) for KPI cards, `chart.tsx`+recharts for
time-series, `table`+@tanstack/react-table for recent chats/visitors, `world-map`/
`dotted-map` for geo, `number-flow`/`CountUp` for live counters, date-picker/select/tabs
for filters.

## Backend API contract (Express, base `/api`)

All POST bodies JSON. Admin routes require header `x-admin-key: <ADMIN_KEY>`.

- `GET  /api/health` → `{ ok:true }`
- `POST /api/visit` → body `{ visitorId, fingerprint?, screen:{w,h,dpr}, language, timezone,
  hardwareConcurrency, deviceMemory, referrer, utm:{source,medium,campaign} }`. Server derives
  geo from request IP (use `geoip-lite`, offline, no API key) + parses UA (use `ua-parser-js`).
  Upserts `visitors` (first-touch source kept), creates a `sessions` row.
  Returns `{ ok, visitorId, sessionId }`.
- `POST /api/event` → `{ visitorId, sessionId, type, data? }` where type ∈
  `download_start|download_complete|first_message|error|session_end`. Inserts `events`;
  side-effects: download_complete sets visitor.modelDownloaded + session.modelDownload.
- `POST /api/message` → `{ visitorId, sessionId, turnIndex, prompt, response, modelVersion,
  params:{temperature,top_p,repetition_penalty,max_new_tokens}, latencyMs, tokPerSec }`.
  Inserts `messages`, increments session.messageCount. Returns `{ ok, messageId }`.
- `POST /api/rating` → `{ messageId, rating(1..5) }`. Sets `messages.rating`.
- `GET  /api/admin/stats` → `{ totalUsers, newUsers:{today,d7,d30}, totalMessages,
  totalSessions, modelDownloads, avgRating, ratingDist:{1..5}, sources:[{source,count}],
  geo:[{country,count}], devices:[{type,count}], messagesOverTime:[{date,count}],
  downloadsOverTime:[{date,count}] }`
- `GET  /api/admin/messages?limit=&skip=&minRating=` → recent conversations (newest first)
- `GET  /api/admin/visitors?limit=&skip=` → visitors (newest first)

### Mongo collections (db `chad`)
- `visitors`: visitorId(unique), firstSeen, lastSeen, visitCount, geo{ip,country,region,city,lat,lon},
  device{ua,browser,browserVersion,os,deviceType,isMobile}, screen{w,h,dpr}, language, timezone,
  hardwareConcurrency, deviceMemory, source{referrer,utm_source,utm_medium,utm_campaign}, modelDownloaded
- `sessions`: sessionId, visitorId, startedAt, endedAt, modelDownload{started,completed,durationMs},
  threadMode, messageCount, errors[]
- `messages`: sessionId, visitorId, turnIndex, prompt, response, modelVersion, params, latencyMs,
  tokPerSec, rating(1..5|null), createdAt
- `events`: visitorId, sessionId, type, data, ts

### Env (`server/.env`, gitignored)
`MONGODB_URL=<provided by orchestrator>`  ·  `ADMIN_KEY=<random>`  ·  `PORT=8080`  ·  `CORS_ORIGIN=*`

### Export script (`server/scripts/export-sft.mjs`)
Query `messages` → JSONL. SFT mode: one line per turn `{"text":"<|user|>{prompt}<|assistant|>{response}<|endoftext|>"}`,
optional `--min-rating N`. DPO mode (stub ok): high vs low rated pairs. Document usage in a comment.

## Frontend analytics client (`web/lib/analytics.ts`)
Thin module using `NEXT_PUBLIC_API_URL`. On app load → `POST /visit` (get sessionId, use
`@fingerprintjs/fingerprintjs` OSS for visitorId; capture screen/lang/tz/cores/memory/referrer/UTM).
Model download start/complete → `/event`. Each completed assistant turn → `/message` (store the
returned messageId on that bubble). Star click → `/rating`. Fire-and-forget; never block the UI or
break chat if the backend is down (catch + ignore).

## Conventions
TypeScript everywhere in web/. Match the component library's style. Tailwind v4. Dark theme to
match the library. Keep diffs focused. Each agent: build, typecheck, and confirm it runs before
reporting done.

## Offline-first sync (outbox)  [ADDED]
Goal: never lose chat/analytics data when the user is offline or the backend is down; persist the
conversation locally; upsync automatically when the network/backend is reachable.

CLIENT-GENERATED IDS (so retries are safe — this is the crux): the frontend owns identity.
- `visitorId` — fingerprint (already).
- `sessionId` — uuid (crypto.randomUUID), persisted in localStorage.
- `messageId` — uuid per assistant turn, generated client-side (used by BOTH message + rating).
- `eventId` — uuid per event.

FRONTEND (`web/`):
- New `src/lib/sync.ts` — a durable OUTBOX in localStorage (key `chad_outbox`). API:
  `enqueue(op)` persists `{opId, type:'visit'|'event'|'message'|'rating', path, payload, attempts}`
  and triggers a flush; `flush()` drains FIFO — POST each op, remove on HTTP 2xx, on network
  failure keep it + stop (don't hammer), retry later with backoff. Triggers: app load,
  `window` `'online'` event, a ~30s interval, and immediately after enqueue. Cap attempts and
  total size; `log()`/console-warn if forced to drop. SSR-safe (guard `window`).
- `src/lib/analytics.ts` — route visit/event/message/rating THROUGH the outbox (enqueue, not
  direct fetch). `logMessage` returns the client `messageId` synchronously (no await needed).
  Keep it never-throws.
- Chat persistence — persist the conversation array in localStorage (`chad_chat_history`);
  hydrate on load so a refresh restores the chat; clear on "new chat".
- Small offline indicator (reuse a Badge): when `!navigator.onLine` show "offline — will sync";
  show pending-count if the outbox is non-empty. Optional but nice.

BACKEND (`server/`) — make endpoints IDEMPOTENT on the client ids (retries must not duplicate):
- `/visit`: upsert `sessions` by client `sessionId` (`$setOnInsert` startedAt; `$set`
  device/threadMode/lastSeen). Visitor upsert by `visitorId` unchanged.
- `/message`: require client `messageId`; upsert `messages` by `messageId` (`$setOnInsert`
  createdAt; `$set` the rest). Increment `sessions.messageCount` ONLY when newly inserted
  (check the upsert result's upsertedId/upsertedCount).
- `/rating`: upsert `messages` by `messageId` setting `rating` (so a rating that arrives before
  its message still records; message fields fill in when it syncs).
- `/event`: require client `eventId`; upsert `events` by `eventId` (dedup).
- New unique indexes: `messages.messageId` (unique), `events.eventId` (unique); `sessions.sessionId`
  already unique. Keep responses backward-compatible (`{ok, ...}`).

## v4 tools runtime (calc + gif)  [ADDED]
v4 (model id `chad-v4`, same arch/tokenizer/export pipeline) emits two PLAIN-TEXT tool tags
(not special tokens — detect via regex on decoded text). Verified over 100 samples: calc fires on
~all math prompts and is ALWAYS `<calc>expr</calc>` then EOT (no trailing text, never chained,
never self-emits `<result>`); gif is ALWAYS a single trailing `<gif>phrase</gif>` at the end of a reply.

CALC PROTOCOL (driven in the worker):
- Generate turn 1. If it contains `<calc>(.*?)</calc>` → DON'T show turn 1 (it's just the calc);
  emit status 'calculating'. Evaluate `expr` with an ARITHMETIC-SAFE evaluator: whitelist chars
  `[0-9 + - * / ( ) . %]`, reject anything else (no JS `eval` of untrusted input; tiny parser or
  whitelisted Function). On reject → result = "ERR".
- Re-prompt: `ctx + encode(textUpToAndIncluding</calc>) + [EOT, USER] + encode("<result>"+res+"</result>") + [ASSISTANT]`,
  then generate turn 2 = the user-facing reply (stream THIS). (Mirror the v4 notebook exactly.) Feed the
  result even if "ERR" (rare ~3%; model copes).
GIF PROTOCOL:
- The final reply (turn 2, or turn 1 if no calc) may end with `<gif>phrase</gif>`. STRIP all gif tags
  from displayed text; report `phrase` separately. Suppress streaming of the tag (when `<gif` appears
  in the accumulating text, stop emitting to onToken; finalize clean text at end).

HOOK API (worker/useChad):
- `generate(messages, opts, cb?: { onToken?(t:string), onStatus?(s:'generating'|'calculating'), onGif?(phrase:string) }): Promise<{ text:string, gifPhrase:string|null, calc?:{expr:string,result:string} }>`
- onToken streams ONLY clean user-facing text. Update MODEL_ID 'chad-v2' → 'chad-v4'.

KLIPY GIF PROXY (Next route — keeps key server-side):
- `GET /api/gif?q=<phrase>` (route handler, nodejs runtime) → fetch
  `https://api.klipy.com/api/v1/${process.env.KLIPY_API_KEY}/gifs/search?q=<enc>&per_page=8&rating=pg-13`.
  Response: `data.data[].file.{hd,md,sm}.{gif,webp,mp4,webm}.{url,width,height}`. Return the FIRST result as
  `{ url, width, height, title }` using `file.md.mp4` (fallback md.webp → md.gif → sm.mp4). No result/error →
  `{ url:null }` (client drops silently). NEVER expose the key to the client. Set `KLIPY_API_KEY` in `web/.env.local`.
GIF RENDER (chat UI):
- Under the reply: `<video src autoPlay loop muted playsInline>` rounded, `max-width:240px`. Fetching → tiny
  spinner; null → render nothing. Don't block the text reply on the gif.

LOGGING: extend `analytics.logMessage` payload + backend `/message` `$set` with optional `gifPhrase`,
`calcExpr`, `calcResult` (backward-compatible — Mongo needs no migration). Surface in admin later.
