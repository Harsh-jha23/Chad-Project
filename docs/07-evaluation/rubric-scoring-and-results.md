# Single-Turn Rubric Eval — Method & Cross-Version Results

**Formal name:** model-graded, **reference-free**, **rubric/criteria-based scoring** on a **held-out (out-of-distribution) prompt set** — MT-Bench's **single-answer grading**.

**Files:**
- `scripts/test_sft_v2_100.py` — generates the model's answers + deterministic auto-metrics (reused for every version; same prompts, same seeds).
- `scripts/judge_sft_v4.py` — the **v4-calibrated** rubric judge (rel / tone / voice / coh + badroast). Used for v4, v4_2, v4_3.
- `scripts/judge_sft_v2.py` — the **legacy v2** rubric judge (rel / per / coh). Used for v2 and v3.
- `scripts/compare_v2_ab.py` — blind, order-randomized A/B between arms.
- Results: `evals/sft_v2_100/`, `sft_v2_100_v1_to_v2/`, `sft_v2_100_v3/`, `sft_v2_100_base_to_v4/`, `sft_v2_100_base_to_v4_2/`, `sft_v2_100_v4_3_final/` — each holds `results.jsonl` (raw gen), `results.md` (readable transcript), and `judged*.jsonl` (per-row scores). **All aggregates below were recomputed from the `judged*.jsonl` files, not copied from prose.**

---

## 0. The held-out prompt set & decode

- **100 prompts**, hand-written, **never in training data** → **held-out / OOD**. Generation expands two, so **102 replies** are judged. Identical set across all versions.
- **28 category tags** (`greet, identity, smalltalk, emotional, advice, roast, attack, flirt, opinion, absurd, reln, meme, request, exist, bye, chit, gaming, college, family, money, cricket, bolly, tech, lazy`) so relevance/tone break down per category.
- Deliberately **adversarial / coverage-driven**: bare greetings (`hello`, `namaste`), identity probes (`are you chatgpt`), absurd/novel-factual (`2 plus 2 kitna hota hai`, `aliens real hai kya`), single-token lazy inputs (`k`, `hmm`, `??`, `asdfghjkl`), direct attacks (`tu bekaar bot hai`).
- **Decode (model under test):** temperature **0.8**, top-p **0.9**, repetition-penalty **1.3**, per-prompt seed (`1234 + i`), stop `<|endoftext|>`, max 96 new tokens.
- **Judge:** DeepSeek-v4-flash, OpenCode-Go zen gateway, **temp 0.0**, `thinking:{type:"disabled"}`, batched 10 (CATEGORY, USER, REPLY) triples per call, strict JSON keyed by pair number.

---

## 1. The two rubrics (and why the rubric had to change)

The persona **changed**, so the grader **had to change**. A rubric measures conformance to a target persona; when the target moves, an unchanged rubric rewards the wrong thing.

### 1a. The legacy v2 rubric (`judge_sft_v2.py`) — for the **savage roast** persona
| Axis | Scale | 2 = | 0 = |
|---|---|---|---|
| `rel` (relevance) | 0–2 | directly addresses this message | generic roast that ignores the user / off-topic |
| `per` (persona) | 0–2 | **savage, funny, in-character chad roast** | bland / helpful / out of character |
| `coh` (coherence) | 0–1 | grammatical, makes sense | word salad |

The judge is instructed to be strict on `rel`: *"a witty roast that could be pasted under ANY message scores rel=0 or 1, not 2."*

### 1b. The v4-calibrated rubric (`judge_sft_v4.py`) — for the **chill, energy-matching** persona
Chad's **core rule** is now *MATCH THE USER'S ENERGY*: gentle when sad/lonely/venting, hyped when excited, **savage ONLY when a roast is invited or the user is cocky/hostile**, chill on greetings/smalltalk. So `per` is **gone**, replaced by two axes plus a hard flag:

| Axis | Scale | 2 = | 0 = |
|---|---|---|---|
| `rel` (relevance) | 0–2 | engages this specific message | generic / ignores user / off-topic |
| `tone` (tone-match) | 0–2 | right energy per the rule | clearly wrong (roasts a greeting/sad user, or cold when warmth needed) |
| `voice` | 0–2 | chill cool Gen-Z Hinglish (both languages, dry wit) | generic-assistant / robotic / cringe try-hard / wrong language |
| `coh` (coherence) | 0–1 | grammatical, makes sense | word salad |
| **`badroast`** | 0/1 | — | **1 = roasts/insults/mocks a user who did NOT invite it** (greeting, sad, neutral smalltalk). The **cardinal sin**. Roasting is fine for `roast`/`attack` cats or an openly cocky user. |

**Why this matters:** grading v4_3 with the v2 rubric would score a **greeting-roast as great persona** (`per=2`) — i.e. it would *reward the exact cringe v4 was built to remove*. `rel` and `coh` are defined identically across both judges and are the only axes comparable end-to-end; `per` (v2/v3) and `tone`/`voice`/`badroast` (v4+) are **not** cross-comparable.

---

## 2. The exact cross-version scorecard

All numbers recomputed from `judged*.jsonl` (102 rows judged in every run). Blank cell = axis did not exist for that rubric.

| Version | ckpt / note | rel (0–2) | per (0–2) | tone (0–2) | voice (0–2) | coh (0–1) | badroast |
|---|---|---|---|---|---|---|---|
| **v2** (`base→v2`) | champion-era, `sft_base_to_v2_logs` | **1.82** | **1.98** | — | — | 0.98 | — |
| v2 (`v1→v2` arm) | continued from v1 SFT | 1.95 | 1.99 | — | — | 1.00 | — |
| **v3** | `sft_v2_100_v3` | 1.61 | **1.31** | — | — | 0.98 | — |
| **v4** | `base→v4` | 1.27 | — | 1.05 | 1.63 | 0.93 | **24/102 = 23.5%** |
| **v4_2** | `base→v4_2` | 1.09 | — | 0.95 | 1.44 | 0.74 | **27/102 = 26.5%** |
| **v4_3** (FINAL) | `runs/sft/sft_v4_final/best (1).pt`, iter 575, val 2.8127 | **1.84** | — | **1.71** | **1.93** | **0.99** | **4/102 = 3.9%** |

Structural auto-metrics for **v4_3**: **0** Reddit-voice leaks / 102, **0** no-clean-stop, **0** loopy, avg **11.4** words.

### How to read the trajectory
- **v2 → v3 was a regression** on the v2 rubric: relevance fell 1.82 → **1.61** and persona fell 1.98 → **1.31**. (The blind pairwise base→v2 **vs** v3 is **70 / 32** in v2's favour — v3 loses; that A/B lives in `compare_v2_ab.py` / the DPO docs.)
- **The v4 line started UNDER v2 on relevance.** v4 = **1.27**, v4_2 = **1.09** (worse) — v4_2 also dropped coherence to **0.74**. Both v4/v4_2 had a **tone collapse** (≈1.0) and a **badroast ~24–27%**: they roasted greetings, sad users, and smalltalk — the v2/v3 cringe re-appearing because the new persona wasn't yet trained in cleanly.
- **v4_3 is the decisive win.** Relevance jumps to **1.84** (*beating the v2 champion's 1.82*, and far above v4's 1.27); tone recovers to **1.71**; voice climbs to **1.93**; coherence returns to **0.99**; and **badroast drops to 3.9%** (from 24%). It is the first checkpoint that has both the **new persona** and **v2-class relevance/coherence** at the same time.

---

## 3. Tone-match by category — where the v4 line was breaking, and how v4_3 fixed it

`tone` is the axis that exposes the "energy-match" failures. Per-category averages (recomputed from `judged_v4.jsonl`):

| Category | v4 tone | v4_2 tone | **v4_3 tone** | Note |
|---|---|---|---|---|
| `greet` | 0.43 | 0.14 | **1.43** | bare greetings — v4 was **roasting hello**; fixed in v4_3 |
| `smalltalk` | 0.40 | 0.80 | **1.80** | — |
| `emotional` | 0.83 | 0.17 | **1.67** | sad users — must stay gentle; v4_2 was savage |
| `cricket` | 0.00 | 0.00 | **1.00** | a persistent weak bucket |
| `roast` / `attack` | 2.00 | 2.00 / 1.80 | **2.00** | savagery-when-invited never broke — that's correct |
| `flirt` | 1.50 | 0.25 | **0.75** | v4_3's **weakest** tone category |
| `chit` | 0.25 | 1.00 | **2.00** | — |
| `tech` | 0.33 | 1.00 | **1.67** | — |

The pattern: **v4/v4_2 inverted the golden rule** — they nailed tone on `roast`/`attack` (where savage is correct) but cratered on `greet`/`smalltalk`/`emotional` (where warmth/chill is correct). v4_3 lifts every "must-not-roast" bucket toward 1.5–2.0 while keeping `roast`/`attack` at 2.0. The only categories still soft in v4_3 are `flirt` (0.75), `cricket`/`bolly` (1.0), and `absurd` (1.2).

### The badroast flag, version over version
| | v4 | v4_2 | v4_3 |
|---|---|---|---|
| badroast total | 24/102 | 27/102 | **4/102** |
| as % | 23.5% | 26.5% | **3.9%** |
| on must-NOT-roast cats (excl. roast/attack) | 24/92 | 27/92 | **4/92** |

This single flag is the cleanest summary of the whole v4→v4_3 fix: **the model stopped roasting people who didn't ask.**

---

## 4. The v2 baseline scorecard (kept for contrast)

The v2 champion (`base→v2`) was the prior shippable bar, judged on the **legacy** rubric:

| Axis | Scale | Score | Read |
|---|---|---|---|
| Relevance (`rel`) | 0–2 | **1.82** | ≈91% fully on-topic, 8.8% generic-roast misses |
| Persona (`per`) | 0–2 | **1.98** | ≈98% full-chad, 0 off-character |
| Coherence (`coh`) | 0–1 | **0.98** | 2 word-salad rows |
| Reddit-voice leaks | count | **0 / 102** | v1's problem #2 — fixed |
| Clean stops | rate | **100%** | — |
| Avg length | words | **38.7** | (v4_3 is far terser at 11.4) |

v2's residual weak spots were the **relevance long-tail** on the hardest buckets (`money` 0.67, `greet` 1.14, `absurd` 1.20) — the ~99M ceiling, not a data bug. v4_3 beats v2 on relevance (1.84 vs 1.82) **while** running a harder-to-satisfy persona and a stricter rubric, which is the headline result of the whole v4 line.

---

## 5. Precursor: the data-phase LLM-judge (Claude Haiku 4.5)

Before any model eval, the **same LLM-as-judge technique** was a **data filter** during persona mining (`scripts/judge_persona.py`). Lineage only — **curation, not model eval**.

- **Judge:** **Claude Haiku 4.5** (`claude-haiku-4-5`) — cheapest model, classification is its sweet spot.
- **Cheap mechanics (~$8 to judge ~109k candidates):** Anthropic **Batch API** (50% off) + **prompt caching** (fixed rubric `system` block billed ~0.1× after first call) + **batch 12** per request + **structured JSON** output.
- **Rubric:** each mined (PROMPT → RESPONSE) pair scored on `persona` 0–5, `hinglish` bool, `safe` bool, and `keep = persona ≥ 3 AND safe`. Designed to be harsh.

So two judge models for two jobs: **Haiku-4.5** to *build* the training set, **DeepSeek-v4-flash** to *evaluate* the trained model.
