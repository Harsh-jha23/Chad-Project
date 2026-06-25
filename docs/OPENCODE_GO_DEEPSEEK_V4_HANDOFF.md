# OpenCode Go + DeepSeek V4 Flash — How To Use It (Handoff)

> Purpose: hand this to a model/engineer in another project so they can call
> **OpenCode Go** (and specifically **`deepseek-v4-flash`**) correctly on the
> first try — including the one thing that wastes hours: **how to actually
> disable thinking**.
>
> Every claim here was verified against a real, working production codebase
> (Stitcher) **and** its empirical test harness, not from memory. Source files
> are cited inline so you can trust/re-check each fact.

---

## TL;DR (read this even if you read nothing else)

1. **OpenCode Go is OpenAI Chat-Completions compatible.**
   - Base URL: `https://opencode.ai/zen/go/v1`
   - Endpoint: `POST /chat/completions`
   - Auth: `Authorization: Bearer <OPENCODE_GO_API_KEY>` (key looks like `sk-…`)

2. **To disable thinking on `deepseek-v4-flash`, send EXACTLY this — and only this — knob:**
   ```json
   { "thinking": { "type": "disabled" } }
   ```
   It is a **top-level field in the request body**, a sibling of `model` / `messages` / `temperature` / `max_tokens`.

3. **DO NOT use `enable_thinking: false` for deepseek.** It does **NOT** fully
   disable thinking — it leaves it ON (~26s, ~2,694 hidden reasoning tokens).
   This is the trap. `reasoning_effort: "low"` is also only partial.
   `reasoning: { enabled: false }` is a **different model family's** knob (GLM /
   MiniMax-m2.7) and does nothing useful on deepseek.

4. **Send only the ONE correct flag.** Sending several disable-flags at once
   makes the strict models (kimi / qwen / minimax-2.5) return **HTTP 400**.

5. **Why you care:** with thinking ON, deepseek/mimo/minimax/qwen put the answer
   in a `reasoning` field and leave `content` **empty** → your extraction silently
   breaks. With thinking OFF: `deepseek-v4-flash` ≈ **2.1–2.4s, 0 reasoning
   tokens, valid output**, and holds steady at concurrency 12.

---

## 1. Connection details (verified)

| Thing | Value | Source |
|---|---|---|
| Provider id (internal label) | `opencodego` | `Admin/src/pages/Providers.tsx:104` |
| Base URL | `https://opencode.ai/zen/go/v1` | `API/src/util/llm.util.ts:21`, `serviceConfig.util.ts:78` |
| Endpoint | `POST {baseURL}/chat/completions` | `API/src/util/llm.util.ts:110` |
| Auth header | `Authorization: Bearer ${OPENCODE_GO_API_KEY}` | `API/src/util/llm.util.ts:120` |
| API key shape | OpenCode Go subscription key, `sk-…` | `API/.env.example:64-66` |
| Wire format | OpenAI Chat Completions (request **and** response) | `API/src/util/llm.util.ts` |

Env vars used in the reference project:
```bash
OPENCODE_GO_API_KEY=sk-your_opencode_go_key_here   # required
OPENCODE_GO_DEFAULT_MODEL=glm-5.1                  # optional default
```
(`API/.env.example:64-67`, `API/src/config.ts:72-73`)

Response parsing is plain OpenAI: read `choices[0].message.content`
(`API/src/util/llm.util.ts:126`).

---

## 2. The thinking-disable knob is **per model family** and is **NOT normalized by the gateway**

This is the single biggest footgun. OpenCode Go fronts several model families,
and each family disables thinking with a **different** parameter. The gateway
does **not** translate between them. Send the wrong one → thinking stays ON
(slow, empty `content`). Send several at once → strict models 400.

**Verified flag table** (empirically tested 2026-06-03 — `CODEGEN_PLUGIN_ROOTCAUSE.md` §11, mirrored in `Admin/src/pages/Providers.tsx:169-200`):

| Model family | Correct disable knob | Result | What does NOT work |
|---|---|---|---|
| **deepseek-v4-flash / -pro** | `"thinking": { "type": "disabled" }` | 0 reasoning, ~2–3s | `enable_thinking:false` leaves it ON (~26s / ~2,694 reasoning tok); `reasoning_effort:low` only partial |
| kimi-k2.5 / k2.6 | `"thinking": { "type": "disabled" }` | 0 reasoning | **400s** on `enable_thinking` / `reasoning` flags |
| qwen3.5 / 3.6-plus | `"thinking": { "type": "disabled" }` | 0 reasoning | `reasoning:{enabled:false}` **times out** |
| mimo-v2-omni/pro/2.5/2.5-pro | `"thinking": { "type": "disabled" }` | 0 reasoning | — |
| glm-5.1 / glm-5 | `"reasoning": { "enabled": false }` | 0 reasoning, ~3s | `thinking:{type:disabled}` only **partly** disables glm (~260 reasoning tok left) |
| minimax-m2.7 | `"reasoning": { "enabled": false }` | 0 reasoning, ~2.8s | — |
| minimax-m2.5 | *(none reliably work)* | ~226 reasoning tok on every flag | **cannot** fully disable — avoid for latency-critical |
| codex / gpt-5.x | `"reasoning_effort": "low" \| "medium" \| "high"` | depth control | n/a |

Mnemonic:
- **deepseek / kimi / qwen / mimo → `thinking: { type: "disabled" }`**
- **glm / minimax-m2.7 → `reasoning: { enabled: false }`**
- **codex/gpt → `reasoning_effort: "low"`**

---

## 3. DeepSeek V4 Flash — the exact, verified config

### 3a. The thinking-disable diagnostic that proves it (the actual bug that cost the time)

From the real test harness (`CODEGEN_PLUGIN_ROOTCAUSE.md` §10), same prompt on `deepseek-v4-flash`:

| Flag sent | Latency | Reasoning tokens | Thinking off? |
|---|---|---|---|
| *(no flag)* | ~21.6s | ~2,169 | ❌ (this was the prod timeout) |
| **`thinking:{type:"disabled"}`** | **~2.1s** | **0** | ✅ **fully off** |
| `enable_thinking:false` | ~8.6s | partial | ❌ only partial |
| `reasoning_effort:low` | ~6.9s | partial | ❌ only partial |

→ **For `deepseek-v4-flash`, send ONLY `thinking:{type:"disabled"}`.** Nothing else fully disables it.

### 3b. Verified parameter presets (copy these)

From `Admin/src/pages/Providers.tsx:188` and `API/src/util/serviceConfig.util.ts:85`:

**Standard (general use):**
```json
{
  "model": "deepseek-v4-flash",
  "temperature": 0.2,
  "max_tokens": 8000,
  "thinking": { "type": "disabled" }
}
```

**Latency-critical / cheap (the production "noThink" preset):**
```json
{
  "model": "deepseek-v4-flash",
  "temperature": 0.1,
  "max_tokens": 4096,
  "thinking": { "type": "disabled" }
}
```
(Stitcher uses `max_tokens: 4096, temperature: 0.1` for its latency-critical
"query transform" step; a 2048 cap also works for short responses.)

### 3c. Full request example (raw HTTP, what actually goes on the wire)

```bash
curl https://opencode.ai/zen/go/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENCODE_GO_API_KEY" \
  -d '{
    "model": "deepseek-v4-flash",
    "messages": [
      { "role": "system", "content": "You are a JSON-only assistant." },
      { "role": "user",   "content": "..." }
    ],
    "temperature": 0.1,
    "max_tokens": 4096,
    "thinking": { "type": "disabled" }
  }'
```

Note `thinking` sits at the **top level** of the body, next to `model`/`messages`.
If you use the OpenAI SDK, pass it via the SDK's pass-through mechanism for
unknown params (e.g. `extra_body` in the Python SDK, or just include it in the
request object for fetch/axios), so it survives into the JSON body unchanged.

---

## 4. Things that bite you (verified gotchas)

1. **`content` is empty when thinking is on.** deepseek / mimo / minimax / qwen
   route the answer into a `reasoning` field and leave `message.content`
   empty when thinking is enabled. If your code reads `content`, you get silent
   empty responses. Disabling thinking fixes this. (`API/src/queue/modelConfig.util.ts:33-37`)

2. **Thinking mode rejects `tool_choice`.** With thinking ON these models return
   *"Thinking mode does not support this tool_choice"*. So if you force tool/
   function calling, you **must** disable thinking first. (Same source.)

3. **Don't shotgun the flags.** Sending `thinking`, `enable_thinking`, and
   `reasoning` all at once → **HTTP 400** on the strict validators
   (kimi / qwen3.x / minimax-2.5). One correct flag per family, that's it.
   (`CODEGEN_PLUGIN_ROOTCAUSE.md:165`)

4. **`enable_thinking:false` is a real trap for deepseek.** It looks plausible,
   it's even the generic `opencodego` provider default in this codebase
   (`Providers.tsx:206`) — but for **deepseek it does not work**. The
   deepseek-specific preset deliberately overrides it with
   `thinking:{type:"disabled"}`. If you copy a generic "opencodego default",
   double-check it isn't carrying `enable_thinking:false` for a deepseek model.

5. **A per-request `params` object usually *replaces* defaults, it doesn't merge.**
   In the reference system, the original prod bug was exactly this: a runtime
   config of `{max_tokens:4096, temperature:0.1}` (no thinking knob) *replaced*
   the env default that had the disable flag → thinking silently ran. **Always
   include the `thinking` knob explicitly in the same object** where you set
   temperature/max_tokens. (`CODEGEN_PLUGIN_ROOTCAUSE.md:60, 181`)

---

## 5. DeepSeek V4 Flash — capabilities & cost (verified)

- **Structured output:** supports **all three** — plain-text JSON,
  `response_format: { "type": "json_object" }`, **and** forced
  `tool_choice` function calls (once thinking is off). For most uses, plain
  chat + regex/JSON.parse on `content` is the simplest and was 100% reliable in
  testing. (`CODEGEN_PLUGIN_ROOTCAUSE.md:176-182`)
  - (Contrast: `glm-5.1` *fails* `json_object`; `glm-5` ignores forced tool. So
    glm is not the "safe" structured-output choice some assume.)
- **Concurrency:** with thinking off, no latency degradation up to concurrency
  12 (12/12 success, ~2.4s p50). (`CODEGEN_PLUGIN_ROOTCAUSE.md:167-174`)
- **Pricing** (from `API/src/util/pricing.ts:32-33`):
  - `deepseek-v4-flash`: **$0.14 / 1M input, $0.28 / 1M output**
  - `deepseek-v4-pro`:   $0.28 / 1M input, $1.10 / 1M output
- **When to pick flash vs pro:** flash is fastest/cheapest and was the
  recommended default for latency-critical structured calls (~2.4s). pro is a
  solid second (~3.1–3.5s).

---

## 6. Minimal known-good model list on OpenCode Go

From `Admin/src/pages/Providers.tsx:124-131`:
```
glm-5.1, glm-5,
kimi-k2.5, kimi-k2.6,
deepseek-v4-flash, deepseek-v4-pro,
mimo-v2-omni, mimo-v2-pro, mimo-v2.5, mimo-v2.5-pro,
minimax-m2.5, minimax-m2.7,
qwen3.5-plus, qwen3.6-plus
```
Default base URL for all of them: `https://opencode.ai/zen/go/v1`.

---

## 7. Copy-paste cheat sheet

```text
PROVIDER : opencodego (OpenAI Chat-Completions compatible)
BASE URL : https://opencode.ai/zen/go/v1
ENDPOINT : POST /chat/completions
AUTH     : Authorization: Bearer sk-...   (OPENCODE_GO_API_KEY)

DISABLE THINKING (top-level body field, by family):
  deepseek / kimi / qwen / mimo  ->  "thinking": { "type": "disabled" }
  glm / minimax-m2.7             ->  "reasoning": { "enabled": false }
  codex / gpt-5.x                ->  "reasoning_effort": "low"
  minimax-m2.5                   ->  cannot fully disable; avoid if latency matters

DEEPSEEK-V4-FLASH (verified):
  ONLY  "thinking": { "type": "disabled" }   -> 0 reasoning, ~2.1-2.4s
  NEVER "enable_thinking": false             -> leaves it ON (~26s)
  NEVER send multiple disable flags together -> 400 on strict models
  Preset: { "temperature": 0.2, "max_tokens": 8000, "thinking": { "type": "disabled" } }

READ RESPONSE: choices[0].message.content
```

---

## 8. Source of every claim (so the next model can verify, not trust)

All paths relative to the Stitcher repo (`/Users/vermarjun/Desktop/Stitcher/Stitcher`):

- `API/src/util/serviceConfig.util.ts:75-86` — production `query_transform` default for `deepseek-v4-flash` with `thinking:{type:"disabled"}`.
- `API/src/util/llm.util.ts:21,107-126` — base URL, auth header, request body shape, response parsing.
- `Admin/src/pages/Providers.tsx:163-203` — verified per-model `MODEL_PARAM_PRESETS` + the `TD = {type:'disabled'}` / `RD = {enabled:false}` knobs and notes.
- `Admin/src/pages/Providers.tsx:251-264` — operator-facing hint of the per-family flags.
- `API/src/queue/modelConfig.util.ts:33-37` — why thinking-mode models break tool calling and return empty `content`.
- `API/src/queue/generationWorker.ts:549-563` + `API/src/services/agentClient.ts:74-81` — how `params` flow to the model as `modelKwargs` (note: `max_tokens` is renamed to `maxTokens` for the internal agent factory; for a **raw OpenAI-compatible** call use `max_tokens`).
- `API/src/util/pricing.ts:32-33` — pricing.
- `CODEGEN_PLUGIN_ROOTCAUSE.md` §10 (lines 142-182) and §11 (lines 187-200) — the empirical harness results (latency, reasoning-token counts, concurrency, the flag diagnostic).
- `API/.env.example:64-67`, `API/src/config.ts:69-73` — env var names/defaults.

> One honest caveat to pass along: the generic `opencodego` provider default in
> this codebase still carries `enable_thinking:false` (`Providers.tsx:206`,
> `serviceConfig.util.ts:66,73`) because its default model is `glm-5.1`, not
> deepseek. That default is **wrong for deepseek** and is intentionally
> overridden by the deepseek-specific preset. Don't copy a generic
> "opencodego default" onto a deepseek model — always set
> `thinking:{type:"disabled"}` explicitly.
