# chad — deploy runbook

Status: **prepped, not yet deployed.** Backend runs locally for now; frontend is
ready for Vercel whenever you are.

## Frontend → Vercel (when ready)

The chat works even with no backend (analytics is fire-and-forget and silently
no-ops), so you can deploy the frontend before AWS is up.

```bash
cd app/web
# 1. log in (interactive)
vercel login
# 2. deploy
vercel deploy --prod
```

Set this env var in the Vercel project (Project → Settings → Environment Variables):

```
NEXT_PUBLIC_API_URL = https://<your-aws-backend-url>     # leave unset until AWS is up
```

Notes:
- The 125 MB int8 model ships in `public/models/chad-v2/` and is bundled by Vercel.
  It's gitignored, but `vercel deploy` uploads it from disk. Cached hard via
  `next.config.ts` headers (immutable, 1 year).
- COOP/COEP headers (for multi-thread WASM) are set in `next.config.ts`.
- Inference is 100% client-side (WASM+int8). Verified PASS on Chromium/Firefox/WebKit.

## Backend → AWS (later)

Currently local: `cd app/server && npm start` (reads `server/.env`, port 8080).

When deploying to AWS:
1. Host `app/server` (EC2 / App Runner / Lightsail / ECS — your call).
2. Set env on the host: `MONGODB_URL` (Atlas, db `chad`), `ADMIN_KEY`, `PORT`,
   and `CORS_ORIGIN=https://<your-vercel-domain>` (so the browser can call admin + log).
3. Point the frontend's `NEXT_PUBLIC_API_URL` at the AWS URL and redeploy.

## Admin dashboard

`https://<frontend>/admin` → enter `ADMIN_KEY` (from `server/.env`) at the gate.
Kept in `sessionStorage`, sent as `x-admin-key`. (Optional future hardening: proxy
admin calls through a Next route so the key stays server-side.)

## Finetuning export

```bash
cd app/server
node scripts/export-sft.mjs > chad_sft.jsonl              # all turns
node scripts/export-sft.mjs --min-rating 4 > chad_good.jsonl   # only 4★+
```

## Pre-launch checklist
- [ ] Rotate the MongoDB Atlas password (it was shared in chat) + update `server/.env`
- [ ] Set `NEXT_PUBLIC_API_URL` (Vercel) + `CORS_ORIGIN` (backend) once AWS is up
- [x] Test routes (/demo, /infer-test, /analytics-test) removed
- [x] Cross-engine inference verified (Chromium/Firefox/WebKit)
