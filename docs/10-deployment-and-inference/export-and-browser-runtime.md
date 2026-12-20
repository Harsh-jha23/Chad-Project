# Export pipeline & in-browser runtime

End-to-end: how a custom `best.pt` (or DPO `ckpt.pt`) becomes a web-served ONNX
model, and exactly how the browser runs it. Source files:
`scripts/export/convert_to_hf.py`, `scripts/export/export_onnx.py`,
`browser-chat/src/worker.js` (verified prototype),
`app/web/src/worker/chad.worker.ts` (shipped product worker).

---

## 1. Export pipeline

```
best.pt / dpo ckpt.pt   (custom v3gpt Transformer, fp32 ~471 MB)
   └─ convert_to_hf.py  → HF LlamaForCausalLM   (pure key-rename, parity-checked)
        └─ export_onnx.py → ONNX fp32 + int8     → app/web/public/models/chad-<ver>/
```

### 1a. `convert_to_hf.py` — custom → HF Llama

The v3gpt architecture **IS** the Llama recipe (RMSNorm + RoPE rotate-half + GQA
+ SwiGLU + tied embeddings), so conversion is a **pure key-rename — no weight
permutation**. Confirmed arch (from exported `config.json`):

| Param | Value |
|---|---|
| `hidden_size` (d_model) | 768 |
| `num_hidden_layers` | 12 |
| `num_attention_heads` | 12 |
| `num_key_value_heads` | 3 (GQA 12/3) |
| `head_dim` | 64 |
| `intermediate_size` (d_ff) | 2048 |
| `max_position_embeddings` (ctx) | 1024 |
| `vocab_size` | 32000 |
| `rope_theta` | 10000.0 |
| `rms_norm_eps` | 1e-05 |
| `tie_word_embeddings` | true |
| `hidden_act` | silu (SwiGLU) |
| dtype | float32 |

**Key-rename map** (`remap_state_dict`): `tok_emb.weight` →
`model.embed_tokens.weight`; `norm.weight` → `model.norm.weight`; `lm_head`
tied to embeddings; per layer `attn_norm`→`input_layernorm`,
`attn.w{q,k,v,o}`→`self_attn.{q,k,v,o}_proj`, `ffn_norm`→`post_attention_layernorm`,
`ffn.w_{gate,up,down}`→`mlp.{gate,up,down}_proj`.

**Checkpoint handling:** loads `torch.load(..., weights_only=False)`, reads
`ckpt["config"]` + `ckpt["model"]`. `build_model_config` filters the saved
config dict down to `ModelConfig`'s real dataclass fields, so extra keys in a
DPO checkpoint are ignored. Works for `best.pt` **or** a DPO `ckpt.pt`;
fp16-saved checkpoints cast fine.

**Parity check (the proof):** builds the original `Transformer` with
`use_sdpa=False` (deterministic manual attention), runs both models on random
ids `(1,64)`, compares logits.

> **Numeric note:** the README/notes cite an *observed* `max_abs_diff ≈ 3e-5`.
> The script's hard **gate** is looser — it raises only if
> `max_abs > 1e-3 OR argmax_agreement < 0.999`. So "parity 3e-5" is the
> measured result, not the threshold. Conversion aborts (doesn't save) if it
> fails.

**Special tokens:** `EOS_ID = 0`, `PAD_ID = 1`. Writes `tokenizer.json`,
`tokenizer_config.json`, `generation_config.json`, plus a Jinja `chat_template`
mirroring the SFT format (the app builds prompts manually anyway — the template
is for HF tooling completeness).

Run:
```bash
.venv/bin/python scripts/export/convert_to_hf.py \
  --ckpt runs/sft/sft_base_to_v2_logs/out/best.pt \
  --tokenizer artifacts/tokenizer.json \
  --out export/hf_chad_v2
```

### 1b. `export_onnx.py` — HF → ONNX fp32 + int8

1. **fp32 export** via `optimum.exporters.onnx.main_export`,
   `task="text-generation-with-past"` (KV-cache), `opset=14`,
   `no_post_process=True`. Intermediate output → `export/_onnx_tmp/`, then the
   chosen `.onnx` (+ any `*.onnx_data` sidecar) copied to `<out>/onnx/model.onnx`.
2. **int8 dynamic quantization** via
   `onnxruntime.quantization.quantize_dynamic`,
   `weight_type=QInt8, per_channel=True, reduce_range=False` →
   `<out>/onnx/model_quantized.onnx`.
3. Copies `config.json`, `generation_config.json`, `tokenizer.json`,
   `tokenizer_config.json` into `<out>/`.

**Verified output sizes** (`app/web/public/models/<ver>/onnx/`):

| File | Size |
|---|---|
| `model.onnx` (fp32) | **472 MB** |
| `model_quantized.onnx` (int8) | **119 MB** |

(Early notes said "~471 MB fp32 / ~125 MB int8" — measured today is 472 / 119.)

Run:
```bash
.venv/bin/python scripts/export/export_onnx.py \
  --hf export/hf_chad_v2 \
  --out app/web/public/models/chad-v2
```

### 1c. Where exports live & how they ship

- `export/hf_*` — staged HF dirs (`hf_chad_v2`, `hf_chad_v4`, `hf_chad_v4f`,
  `hf_chad_dpo`, `hf_dpo450`, …) plus fp32 ONNX backups
  (`onnx_*_fp32_backup/`).
- `app/web/public/models/chad-<ver>/` — the **served** dirs. Present today:
  `chad-v2`, `chad-v4f`, `chad-dpo`, `chad-dpo450`. Each has `config.json`,
  `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, and
  `onnx/{model.onnx, model_quantized.onnx}`.
- **Gitignored** — `app/web/.gitignore` ignores `public/models/`; root
  `.gitignore` ignores `*.pt`/`*.pth`. The ~119–472 MB ONNX files exceed
  GitHub's 100 MB limit, so they are **not** committed. They reach production
  by `vercel deploy` uploading `public/` from disk (or, alternatively, hosting
  weights on the HF Hub and flipping `env.allowRemoteModels`).

---

## 2. In-browser runtime

The model runs in a **Web Worker** (off the UI thread) via
`@huggingface/transformers` (transformers.js, `^3.8.1`), which uses
onnxruntime-web underneath.

### 2a. Loading <a id="dtype"></a>

```js
env.allowRemoteModels = false;        // no HF Hub fetch
env.allowLocalModels  = true;
env.localModelPath    = '/models/';   // absolute, so it resolves from any worker URL
// multi-thread only when cross-origin isolated:
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? undefined : 1;
const model = await AutoModelForCausalLM.from_pretrained(modelId, { dtype, device: 'wasm' });
```

**dtype differs between prototype and product:**

| App | dtype | File loaded | Why |
|---|---|---|---|
| `browser-chat/` (prototype) | `'q8'` (int8) | `model_quantized.onnx` (119 MB) | smaller, verified correct for plain chat |
| `app/web/` (shipped) | `'fp32'` | `model.onnx` (472 MB) | int8 **wrecks the calc tool** (digit-copying 2/10 vs fp32 7/10) |

The shipped worker comment is explicit: *"int8 wrecks calc digit-copying (2/10
vs 7/10), so we run full precision. ~471MB/model, one resident at a time."*
For **plain chat**, int8 ≈ fp32 under proper decode (the int8 penalty is only in
precision-sensitive arithmetic).

**Warmup:** after load, generate **1 token** (`max_new_tokens:1, do_sample:false`)
to pre-compile WASM kernels, then post `ready` with
`{ modelId, device, isolated: self.crossOriginIsolated }`.

**One model resident at a time:** on a model switch the worker calls
`model.dispose()` (defensive — not in public typings but present at runtime),
nulls the refs, then loads the new one. Avoids two fp32 graphs in WASM memory.

### 2b. Cross-origin isolation (COOP/COEP)

Multi-threaded WASM needs `SharedArrayBuffer`, which needs
`crossOriginIsolated === true`, which needs two response headers on **every**
document/asset:

| | COOP | COEP |
|---|---|---|
| `app/web` (`next.config.ts`) | `Cross-Origin-Opener-Policy: same-origin` | `Cross-Origin-Embedder-Policy: credentialless` |
| `browser-chat` (`vercel.json` + `vite.config.js`) | same-origin | credentialless |

Without them → single-thread WASM (correct, slower). The UI device label
reflects this: **"WASM · multi-thread ⚡"** when isolated, **"WASM ·
single-thread"** otherwise. Both `next.config.ts` and `vercel.json` also send
`Cache-Control: public, max-age=31536000, immutable` on `/models/*` so the big
download happens once per visitor.

`next.config.ts` additionally keeps node-only onnxruntime out of the browser
bundle: `serverExternalPackages: ["onnxruntime-node"]` and a webpack alias
setting `onnxruntime-node: false, sharp: false` on the client.

### 2c. WebGPU & fp16 dead-ends (do not retry without changes)

- **WebGPU + dynamic-int8 = WORD-SALAD.** onnxruntime-web's WebGPU backend
  mis-runs `DynamicQuantizeLinear` / `MatMulInteger`. It runs **without
  throwing** — the 1-token warmup passes — then emits garbage on real
  generation. Bit us live. WebGPU is **parked**; a WebGPU path would need q4 /
  `MatMulNBits` or a clean fp16 graph.
- **fp16 won't load.** fp16 via `onnxconverter_common` fails to load (`Cast`
  type-mismatch stemming from RMSNorm's *intentional* fp32 cast). optimum's
  native fp16 export is CUDA-only. So **WASM is the shipped path**, full stop.

### 2d. Chat format & decode (manual, not the tokenizer template)

The tokenizer's `post_processor` is **null**, so encoding adds nothing — the app
builds the prompt string by hand:

```
<|user|>{u}<|assistant|>{a}<|endoftext|> … <|user|>{u}<|assistant|>
```
Encoded with `add_special_tokens: false`. Special ids: **user = 2, assistant =
3, EOS/`<|endoftext|>` = 0** (PAD = 1).

Decode settings (worker default + `generation_config.json`, identical):

| Param | Value |
|---|---|
| `do_sample` | true |
| `temperature` | 0.8 |
| `top_p` | 0.9 |
| `repetition_penalty` | 1.3 |
| `max_new_tokens` | 200 |
| `eos_token_id` | 0 |

> **There is NO decoding bug.** The worker **does** pass
> `do_sample/temperature/top_p/repetition_penalty` into `generate()`. An earlier
> "missing rep-penalty" claim was **wrong** — it only appeared under a vanilla
> decode that omitted these params. Streaming via `TextStreamer`
> (`skip_prompt`, `skip_special_tokens`); interrupt via
> `InterruptableStoppingCriteria` (the `stop()` button).

The shipped `chad-dpo` worker also salvages the v4 **calc** and **gif** tool
tags (plain-text, regex-detected — not special tokens) and strips them from
user-facing text via `stripToolTags`; the DPO model degraded the calc-tag
format, so the worker reconstructs a clean `<calc>expr</calc>` before the
round-trip. (Tool protocol details belong to `docs/09-tool-use`.)

### 2e. Context window & the multi-turn gap

ctx = **1024**. The worker tokenizes the full history and, while it exceeds
`MAX_CTX = 960` (headroom for new tokens), **drops the oldest user+assistant
pair** (`history.slice(2)`) and re-encodes. This is **token-budget eviction**,
not a short rolling window.

> **Real browser-vs-notebook gap = multi-turn context accumulation.** The
> notebook sends one fresh prompt; the browser sends the **whole growing
> conversation**, and the 100M model degrades as history grows. The shipped
> `page.tsx` sends `fullHistory` (every prior turn, up to the 960-token cap).
>
> **The "cap to a short rolling window" mitigation is NOT shipped** (verified —
> no rolling-window logic in `app/web/src`). It remains the recommended fix
> (A/B last-1-exchange vs full; do **not** hard-cap to 1 turn — v4_3 was trained
> multi-turn and 1-turn breaks real follow-ups). It raises the floor; the 100M
> ceiling (~1/3 whiff, no facts) is unfixable at inference time.

---

## 3. Model-swap & cache-busting (recurring footgun)

transformers.js caches weights in the browser's **Cache Storage keyed by URL**.
Overwriting files at the **same** `/models/chad-<ver>/` path serves the **STALE**
model even after a hard refresh. So:

**Always publish a new checkpoint under a NEW path** and bump the id in code:

1. Export to `app/web/public/models/chad-<newver>/`.
2. Add it to `src/lib/models.ts` `MODELS` (and set `DEFAULT_MODEL_ID` if it's the
   new default).
3. The worker reads `modelId` from the `load`/switch message (default fallback
   `'chad-dpo'`); the page passes `DEFAULT_MODEL_ID`. No file is overwritten in
   place.

> Earlier single-app instructions said "update `MODEL_ID` in the worker +
> `modelVersion` in `page.tsx`." In the **current** `app/web` that's now a
> typed registry: `src/lib/models.ts` (`MODELS` array + `DEFAULT_MODEL_ID`),
> consumed by `page.tsx` (header `<Select>`) and `useChad`. The worker no longer
> hardcodes a `MODEL_ID` const — it takes the id per message. The `browser-chat`
> prototype still hardcodes `const MODEL_ID = 'chad-v2'`.

**Version history:** `chad-v2` (base→v2 SFT) → `chad-v4`/`chad-v4f` (added calc +
gif tools) → `chad-dpo` (DPO on v4-final), plus a `chad-dpo450` variant. Live
default as of 2026-06-24 = **`chad-dpo`**. The in-app model selector lets you
hot-swap between all four resident-one-at-a-time for A/B comparison while keeping
the conversation intact.

---

## 4. End-to-end browser test

`browser-chat/test_browser.mjs` drives the **real app in headless Chromium**
(also supports `firefox`/`webkit` via `ENGINE=`) with Playwright — the part
Python can't cover (worker + tokenizer special-tokens + generate + streaming).
It loads the model, sends a Hinglish prompt (default `"tu kaisa hai bhai"`),
waits for a non-empty reply, and prints a rough tok/s. **This is where ~78 tok/s
on the author's Mac was measured**, and where the WASM+int8 path was verified
correct end-to-end. The `app/web` product adapts the same test; cross-engine
(Chromium/Firefox/WebKit) is verified PASS.
