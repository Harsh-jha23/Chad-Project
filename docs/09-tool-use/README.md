# 09 — Tool Use (calculator + GIF)

Chad (~99M Hinglish chatbot, runs 100% in-browser) has exactly **two tools**, and both are
implemented as **plain-text tags in the existing 32k BPE vocabulary** — no tokenizer surgery,
no new special tokens.

| Tool        | Tag form                | What it is                                   |
| ----------- | ----------------------- | -------------------------------------------- |
| Calculator  | `<calc>expr</calc>`     | A multi-turn *compute loop*: model emits the expression, the runtime computes it, model gives the final reply using the result. |
| GIF         | `<gif>phrase</gif>`     | A *trailing decoration*: a search phrase appended to the end of a reply, turned into an inline video by the runtime. |

## Why plain-text tags (no tokenizer surgery)

The tags are written with the **base 32k BPE vocab** (the four bytes `<`, `c`, `a`, `l`, `c`, `>`
etc. tokenize into ordinary subword tokens). The largest token id the model can use is **31999**,
which fits inside the base `vocab_size = 32000` — adding `<calc>`/`<gif>`/`<result>` as *new*
special tokens would have meant new embedding rows, a resized `lm_head`, and re-doing the whole
export/quantization pipeline. Instead the tags are detected at runtime via **regex on the decoded
text** (`/<calc>(.*?)<\/calc>/`, `/<gif>([\s\S]*?)<\/gif>\s*$/`). The model only had to learn the
*sequence* of ordinary tokens, which it already could produce.

(The role markers `<|user|>` = 2, `<|assistant|>` = 3, `<|endoftext|>` = 0 ARE real special
tokens — those predate the tools. The tool tags are not.)

## calc vs. gif — the structural difference

- **calc is a protocol.** The assistant emits *only* `<calc>expr</calc>` then EOT and **stops**.
  Control returns to the runtime, which computes the expression and re-prompts the model with a
  masked `<result>N</result>` user turn. The model then writes its in-character reply. Two model
  generations, one round-trip. The number is **never produced by the model** — the runtime is the
  source of truth (see `calculator-tool.md`).
- **gif is decoration.** A single `<gif>phrase</gif>` is appended to the *end* of an otherwise
  normal reply, in the same generation. No round-trip, no second turn. The runtime strips the tag
  from the visible text and fetches a video for the phrase (see `gif-tool.md`).

## Reliability summary

| Metric | Result | Source |
| ------ | ------ | ------ |
| calc — fires `<calc>` on a math prompt | **16/16** | `scripts/test_calc_v4.py` (16 prompts) |
| calc — expression is a valid evaluable arithmetic string | **16/16** | same |
| calc — uses the `<result>` in a coherent in-character reply | **16/16** | same |
| calc — **arithmetic is actually correct** | **~9/16 (≈56%)** | same (eyeballed; operand-extraction is the failure) |
| gif — fraction of SFT v4 replies carrying a `<gif>` tag | **38.7% (≈39%)** | `data/processed/sft_v4/meta.json` (`gif_frac` 0.387) |
| gif — fraction of DPO **chosen** responses carrying a `<gif>` tag | **41%** (6008/14805) | `dpo/pairs/dpo_pairs.jsonl` |

The calc *mechanism* is perfect (16/16 on all three protocol checks). The only failure is the
**arithmetic itself** — direct "A op B" works, but word-problems / percentages / sqrt mangle the
operands. This is the 100M math-reasoning ceiling, **not** a data or training bug; the protocol,
masking, and runtime are all correct. See `calculator-tool.md` for the breakdown.

## Files

- `calculator-tool.md` — the calc tool in full (protocol, masking, runtime, ceiling).
- `gif-tool.md` — the gif tool (tag, baking rate, Klipy proxy runtime).

## Source of truth (verified files)

- Training-data generators: `data/aux/calc/{gpt,deepseek}/generated.jsonl`,
  `data/aux/calc/system_prompt.md`, `scripts/aux_gen.py` (the safe evaluator + parser).
- Packer: `scripts/build_sft_v4.py` (`calc_records`, `to_tokens`, gif baking).
- Test harness: `scripts/test_calc_v4.py`.
- Local protocol driver: `notebooks/inference_sft_v4_final.ipynb` (and `..._base_to_v4.ipynb`).
- Browser runtime: `app/web/src/worker/chad.worker.ts` (calc state machine + recursive-descent
  parser + salvage), `app/web/src/app/api/gif/route.ts` (Klipy proxy),
  `app/web/src/components/chat/GifPlayer.tsx` (`<video>` render).
- Spec: `app/SPEC.md` (§ "v4 tools runtime").
