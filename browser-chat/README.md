# chad — browser chat (MVP)

Chat with the v3GPT **chad** model (100M params, base→v2 SFT) **entirely in the
browser**. No backend, no inference cost: the int8 model (~125 MB) downloads
once, is cached, and runs on-device via [transformers.js](https://github.com/huggingface/transformers.js)
on **multi-threaded WebAssembly** (~78 tok/s on a modern laptop).

> **Why WASM and not WebGPU?** onnxruntime-web's WebGPU backend mis-runs the
> dynamic-int8 ops this model uses (`DynamicQuantizeLinear`/`MatMulInteger`) and
> emits garbage tokens. Multi-threaded WASM + int8 is verified correct and already
> fast, so the MVP ships that. A WebGPU "turbo" path would need a WebGPU-safe
> quantization (q4/MatMulNBits or a clean fp16 graph) — not worth the risk/size yet.

## How it was built

```
best.pt  (fp32, 471 MB, custom v3gpt)
  └─ scripts/export/convert_to_hf.py   → HF LlamaForCausalLM  (parity-checked, max diff 3e-5)
       └─ scripts/export/export_onnx.py → ONNX fp32 + int8     (int8 = 125 MB)
            └─ public/models/chad-v2/   → served to transformers.js
```

The architecture is the Llama recipe (RMSNorm + RoPE rotate-half + GQA 12/3 +
SwiGLU + tied embeddings, 12L×768, vocab 32k, ctx 1024), so it maps 1:1 onto
`LlamaForCausalLM` — conversion is a pure key-rename, no weight permutation.

Chat format (matches SFT): `<|user|>{msg}<|assistant|>{reply}<|endoftext|>`
(special-token ids 2 / 3 / 0). Sampling: temp 0.8, top-p 0.9, rep-penalty 1.3.

## Run locally

```bash
cd browser-chat
npm install
npm run dev          # http://localhost:5173
```

Regenerate the model files (if `public/models/chad-v2` is missing):

```bash
# from repo root, with .venv active
.venv/bin/python scripts/export/convert_to_hf.py
.venv/bin/python scripts/export/export_onnx.py
```

## Deploy to Vercel (static)

The 125 MB model is gitignored (over GitHub's 100 MB limit), so deploy with the
Vercel CLI, which bundles `public/` directly:

```bash
cd browser-chat
npm run build        # outputs dist/ (includes models/)
npx vercel deploy --prod
```

Send friends the resulting URL. First visit downloads the model; afterwards it
runs offline.

### Optional: host weights on the HF Hub instead of bundling

Cleaner for bandwidth. Upload `public/models/chad-v2` to a HF repo, then in
`src/worker.js` set `env.allowRemoteModels = true`, `env.allowLocalModels = false`,
and `MODEL_ID = '<user>/<repo>'`.

## Notes / limits

- Quality is the 100M persona model as-is — browser inference doesn't change it.
- Context is 1024 tokens; the app drops oldest turns to fit.
- COOP/COEP headers (`vercel.json`, `vite.config.js`) enable multi-threaded WASM
  (the `crossOriginIsolated` fast path). Without them the app still works, just
  single-threaded (slower). Vercel serves them via `vercel.json`.
