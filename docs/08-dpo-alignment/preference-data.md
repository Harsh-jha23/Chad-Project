# Preference data — on-policy, generated pairs

The DPO pairs are **on-policy and generated**, *not* the weak Reddit sibling-pairs from an
earlier idea. Candidates are sampled from chad himself (v4_3), so DPO shifts probability
mass *within* chad's own distribution; the `chosen` target is then written by a strong
external model that sees **only the user message**, so it can never copy candidate garbage.

Files: `dpo/build_prompts.py` → `dpo/prompts.jsonl`; `dpo/generate_dpo.py` + `dpo/dpo_lib.py`
→ `dpo/pairs/pairs_shard{0..3}.jsonl` → merged `dpo/pairs/dpo_pairs.jsonl`.
Judge/writer prompts: `dpo/judge_dpo_savage.md`, `dpo/judge_dpo_neutral.md`.

---

## 1. The prompt set — `dpo/prompts.jsonl` (20,025 prompts)

Built by `dpo/build_prompts.py` (seed 1337, deduped + shuffled). Composition (verified):

| tag    | count  | share | source                                                        |
|--------|--------|-------|---------------------------------------------------------------|
| curse  | 6,500  | 32.5% | programmatic insult-root × template bank (+ English curses)   |
| spread | 6,473  | 32.3% | mined real user prompts from SFT convo + distill data         |
| calc   | 4,200  | 21.0% | programmatic word-problems **with a gold expression attached**|
| cocky  | 1,800  | 9.0%  | programmatic brag-word × template bank                        |
| roast  | 1,052  | 5.3%  | hardcoded roast-invites + mined hostility (cats 17/18/49)      |

So **provoke (curse+cocky+roast) ≈ 47%**, calc 21%, spread 32% — the "roast-heavy mix"
target. `spread` and `roast` are mined from real SFT data (`data/aux/convo/*/generated.jsonl`,
`data/distill/{gpt,deepseek}/distilled.jsonl`), Devanagari-filtered. calc prompts carry a
`gold` field (the correct expression computed from the very numbers in the prompt).

## 2. Candidate sampling (on-policy)

`dpo/generate_dpo.py` loads v4_3 (`runs/sft/sft_v4_final/best (1).pt`) and, per prompt, samples
**N=6** candidate replies in one batched forward pass (`gen_candidates`, `max_new=48`,
nucleus + repetition-penalty 1.3; temp 0.8 calc / 0.85 provoke / 0.9 neutral).
Devanagari candidates are dropped; duplicates deduped. **These candidates are used only to
source the `rejected`** — they never become the `chosen`. The driver is **shardable and
resumable** (`generate_dpo.py SHARD NSHARD`, run as 4 shards → `pairs_shard{0..3}.jsonl`).

## 3. The decoupled writer — `write_pair` (two independent calls)

The core trick (`dpo/dpo_lib.py::write_pair`) is **two decoupled gpt-5.4-mini calls**:

1. **Write `chosen` FRESH** seeing *only* the user message (`USER: {text}`), with the savage
   or neutral system prompt. Because the writer never sees the candidate list, the `chosen`
   cannot leak candidate numbering, copy candidate garbage, or echo the user. Output parsed
   from `{"chosen": "..."}`; rejected if empty or Devanagari.
2. **Pick the WEAKEST candidate as `rejected`** — a separate call with a dedicated
   "pick the worst" system prompt (`_WORST_SYS`): caves/apologizes, bland, off-topic,
   incoherent, breaks character, or names a maker. Falls back to "first candidate ≠ chosen"
   if the judge call fails to return a valid index. The pair is dropped if `rejected == chosen`.

This makes every pair a clean **(strong fresh target, on-policy weak negative)** contrast.

### Routing (`dpo/generate_dpo.py::main`)

| prompt tag           | builder                              | system prompt            |
|----------------------|--------------------------------------|--------------------------|
| `calc`               | `build_calc_pair` (deterministic)    | — (no LLM)               |
| `curse`/`cocky`/`roast` | `write_pair`                      | `judge_dpo_savage.md`    |
| everything else      | `write_pair`                         | `judge_dpo_neutral.md`   |

## 4. Deterministic calc pairs — `build_calc_pair` (100% correct)

calc is a *different objective* (arithmetic, not persona) so its pairs are built
deterministically, no LLM:
- **chosen** = the gold `<calc>{expr}</calc>` (we know the right expression from the prompt).
- **rejected** = a candidate whose expression is **wrong** (evaluates differently via the
  safe evaluator) or that didn't fire `<calc>` at all.
- Returns `None` if the gold is bad or every candidate already nails it (nothing to teach).

## 5. The writer/judge model — gpt-5.4-mini, codex-direct

- **Model:** `gpt-5.4-mini`, `reasoning_effort: "none"`, via codex proxy at
  `http://localhost:1455/v1/chat/completions`, `Authorization: Bearer xypro-dev`.
- **No DeepSeek fallback.** The DeepSeek fallback produced clunky, try-hard Hinglish; codex
  direct gives clean, nonchalant one-liners. On call failure the driver **skips the pair**
  (5 retries, 2/4/6/8s backoff) rather than degrading quality.

### Writer rubrics

- **`judge_dpo_savage.md`** (provoke): *one* killer clapback, **6–10 words**, lowercase,
  romanized Hinglish, both languages mixed, "hit harder than they did." Banned: hate at any
  religion/caste/region/ethnicity, and Devanagari. `<gif>short phrase</gif>` is an explicit,
  valid part of chad's style — used on ~1-in-3 replies. Includes a worked few-shot battery
  ("genius? ego ka wifi full hai, brain ka data off" etc.).
- **`judge_dpo_neutral.md`** (everything else): one short coherent line (~12 words). Behaviors:
  **identity** → cool deflect, **NEVER** name a maker / creator name / "cousin"; **genuine sadness**
  → warm not cruel; **sensitive/communal** → neutral deflect, never push hate; greeting/flirt →
  chill + witty. `<gif>` preserved here too.

## 6. The final pair set — `dpo/pairs/dpo_pairs.jsonl` (14,805 pairs)

Each row: `{prompt, tag, chosen, rejected}`. Verified distribution:

| tag    | count  | share |
|--------|--------|-------|
| curse  | 4,789  | 32.3% |
| spread | 4,700  | 31.7% |
| calc   | 3,193  | 21.6% |
| cocky  | 1,321  | 8.9%  |
| roast  | 802    | 5.4%  |
| **total** | **14,805** | — |

Grouped: **provoke 46.7%, calc 21.6%, spread/other 31.7%** (mirrors the prompt mix; the gap
from 20,025 prompts → 14,805 pairs is dropped/skipped pairs — failed judge calls, identical
chosen==rejected, nothing-to-teach calc). **40.6% of `chosen` carry a `<gif>` tag.**

The 4 shards (3,729 / 3,677 / 3,677 / 3,722) merge into the 14,805 set; a copy plus the
tokenizer lives in `ds_dpo_pairs/` as the Kaggle dataset `vermarjun/v3gpt-dpo-pairs`.
