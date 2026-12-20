# 10 — Deployment & Inference

How the ~99M Hinglish model **chad** is exported and served. The whole design
rests on one thesis: **a 100M model is small enough to ship to the user's device
and run live in their browser, so inference costs us nothing.** No GPU, no
inference server, no per-request bill — the model downloads once (cached
forever), and every token is generated on the visitor's own CPU.

> Re-reading this in a few months? The mental model is: a custom `best.pt`
> (or DPO `ckpt.pt`) is rewritten into a HuggingFace Llama, exported to ONNX,
> and run by transformers.js inside a Web Worker behind a Next.js app. A
> separate Express/Mongo backend **only logs** — it never touches inference.

## The two halves

```
EXPORT (offline, one-time per checkpoint)
  best.pt / dpo ckpt.pt
    └─ scripts/export/convert_to_hf.py  → HF LlamaForCausalLM  (parity-checked)
         └─ scripts/export/export_onnx.py → ONNX fp32 + int8
              └─ app/web/public/models/chad-<ver>/   (gitignored, bundled at deploy)

SERVE (live, in the visitor's browser)
  Next.js page  ─▶  Web Worker (transformers.js / onnxruntime-web, WASM)  ─▶ tokens
        │ fire-and-forget analytics (visit / event / message / rating)
        ▼ HTTPS + CORS
  Express + MongoDB (logs only)  ─▶  /admin dashboard  +  SFT re-export (flywheel)
```

Two documents go deeper:

- **[export-and-browser-runtime.md](export-and-browser-runtime.md)** — the
  export pipeline, the WASM runtime, the WebGPU/fp16 dead-ends, the chat
  format + decode settings, the multi-turn gap, and model-swap/cache-busting.
- **[product-stack.md](product-stack.md)** — the Next.js web app + Express/Mongo
  backend: collections, admin dashboard, feedback→SFT flywheel, GIF proxy,
  and the deploy/security checklist.

## Why on-device (the zero-cost thesis)

| | Server inference | On-device (chad) |
|---|---|---|
| Marginal cost / user | GPU $$ per token | **$0** (user's CPU) |
| Scaling | provision/autoscale GPUs | scales for free (each device is its own server) |
| Privacy | prompts hit our server | prompts never leave the device |
| Latency floor | network round-trip + queue | local; ~78 tok/s on author's Mac |
| One-time cost | — | ~119–472 MB model download (cached, 1×/visitor) |
| Backend role | inference + logging | **logging only** |

The trade is download size and a CPU-bound speed ceiling. For a 100M model that
trade is worth it: the int8 graph is ~119 MB (fp32 ~472 MB), small enough to
cache once and never re-fetch.

## Export formats (what gets produced per checkpoint)

`export_onnx.py` writes both an fp32 and an int8 ONNX into each model dir.
Verified file sizes (`app/web/public/models/<ver>/onnx/`):

| File | dtype | Size | transformers.js `dtype` | Status |
|---|---|---|---|---|
| `model.onnx` | fp32 (KV-cache) | **472 MB** | `'fp32'` | **shipped runtime in app/web** |
| `model_quantized.onnx` | int8 dynamic | **119 MB** | `'q8'` | shipped in `browser-chat/` prototype |

> **Important nuance (differs from early notes):** the early `browser-chat/`
> prototype ran **int8 (`q8`)**. The shipped **`app/web`** product runs
> **fp32** — int8 wrecks the calc tool (digit-copying precision drops to ~2/10
> vs ~7/10 fp32), so the worker loads `model.onnx` at full precision. Both
> files are still exported and present; the int8 path is correct for plain chat
> but parked in production for calc accuracy. See
> [export-and-browser-runtime.md](export-and-browser-runtime.md#dtype).

## Runtime platform (one shipped path)

| Backend | dtype | Works? | Notes |
|---|---|---|---|
| **WASM (multi-thread)** | fp32 / int8 | ✅ shipped | needs COOP/COEP for `crossOriginIsolated`; ~78 tok/s on author's Mac |
| WASM (single-thread) | fp32 / int8 | ✅ correct, slower | automatic fallback when headers absent |
| WebGPU | int8 | ❌ **garbage** | onnxruntime-web mis-runs `DynamicQuantizeLinear`/`MatMulInteger` — word-salad. **Parked.** |
| WebGPU | fp16 | ❌ won't load | fp16 graph fails (`Cast` mismatch from RMSNorm's fp32 cast); optimum native fp16 is CUDA-only |

**WASM is the only shipped path.** Multi-thread needs cross-origin isolation,
set via COOP/COEP response headers (`next.config.ts` for the product;
`vercel.json` + `vite.config.js` for the prototype). Without them the app still
runs, just single-threaded.

## Product map (two deployable components)

| Component | Stack | Deploy target | Job |
|---|---|---|---|
| `app/web/` | Next.js 15 (App Router) + TS + Tailwind v4 | **Vercel** | chat UI (`/`), admin (`/admin`), GIF proxy (`/api/gif`); **runs inference in a Web Worker** |
| `app/server/` | Node + Express + MongoDB Atlas (db `chad`) | **AWS** | **logs only** — visitors/sessions/messages/events + admin stats + SFT export |

The web app is self-sufficient: chat works with **no backend** at all (analytics
is fire-and-forget and silently no-ops if the server is down). The server is
purely for observability and the data flywheel.

## The data flywheel

Every real conversation is a future training example:

```
visitor chats in browser  →  /api/message logs {prompt, response, modelVersion, params}
       →  visitor rates reply 1–5★  →  /api/rating sets messages.rating
              →  server/scripts/export-sft.mjs --min-rating 4  →  JSONL
                     →  next SFT/DPO finetune  →  publish chad-<newver>  →  loop
```

`export-sft.mjs` emits one JSONL line per turn,
`{"text":"<|user|>{prompt}<|assistant|>{response}<|endoftext|>"}` — exactly the
SFT format the trainer consumes — with an optional `--min-rating N` filter so
only well-rated turns feed the next round. Real chats become finetuning data.

## Status (as of 2026-06-24)

- Live default model: **`chad-dpo`** (DPO on v4-final). Registry also carries
  `chad-dpo450`, `chad-v4f`, `chad-v2` — selectable in the header (A/B switcher).
- Cross-engine inference **verified PASS** on Chromium / Firefox / WebKit.
- **Deploy still pending** — frontend prepped for Vercel, backend runs locally;
  needs a Vercel login + an AWS host. See the checklist in
  [product-stack.md](product-stack.md#deploy--security-checklist).
