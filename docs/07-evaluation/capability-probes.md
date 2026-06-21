# Capability Probes — Multi-Turn, Calc-Tool, Memory/Recall

The single-turn rubric eval ([`rubric-scoring-and-results.md`](rubric-scoring-and-results.md)) answers *"is one reply good?"*. The **v4_3-era probes** answer the harder questions: does context survive **across turns**? does the **tool loop** actually work? and can the model **hold a fact in working memory**? These exposed the single most useful distinction in the whole project:

> **Pattern-level coherence (data-addressable) vs variable-binding / working-memory (parameter-bound).**
> The model **has** the first — staying on theme, carrying a topic, matching energy across turns — because the SFT data delivered it. The model **lacks** the second — recalling a specific value (a name, an age, a city) stated earlier — because that is a **reasoning skill** a 99M model does not have, no matter how good the data is.

**Decode:** temp 0.7–0.8, top-p 0.9–0.92, rep-penalty 1.3 (per script), stop `<|endoftext|>`. **Model:** `runs/sft/sft_v4_final/best (1).pt` (v4_3, iter 575, val 2.8127), the same checkpoint as the rubric headline.

**Output caveat:** the multi-turn and diagnostic harnesses **write to `evals/`** (committed). The calc / memory / recall probes **print to stdout and are not committed** — their numbers below are from the recorded probe runs and are **independently cross-checked** by the saved `evals/diag_v4_3/` calc section where they overlap.

---

## 1. Multi-turn eval — does context carry?

**Script:** `scripts/test_mt_v4.py` → `evals/mt_v4_3_final/results.md` + `results.jsonl`.
**Design:** **15 scripted scenarios × 3 user turns** each (45 chad turns). Each scenario is a list of *user* turns spanning every trained domain (greeting→smalltalk, sad-stay-gentle, roast-escalate, advice-carry-topic, flirt, hype-match-energy, relationship, **calc-in-convo**, opinion→defend, hostility, exam stress, returning-user, goodbye). Chad generates each reply **with full history in context**, so we see whether context survives turn-over-turn. This is the **whole thesis of v4_3**: multi-turn *is* the relevance fix.

**Findings:**
- **Context carries.** Threads stay coherent across all three turns in most scenarios — the "sad (stay gentle)" thread stays gentle for all three turns; "advice (carry topic)" keeps the gym/wake-up topic; "roast bait (escalate)" escalates correctly.
- **Calc fires correctly MID-CONVERSATION.** In the `calc tool in convo` scenario, turn 2 (`256 + 789 kitna hota hai`) fires `<calc>256+789</calc>`, the loop returns `= 1045`, and chad uses it in-character (`1045 hai, itna simple addition bhi nahi aata?`). The tool loop is not a single-turn-only trick.
- **A few non-sequiturs, but the thread holds.** Some replies drift (`returning user` turn 2 → "Sorry but I don't speak English"; `hype` turn 3 → "2019 mein tha"). These are local glitches, not thread collapse — the conversation remains followable.

**Read:** multi-turn context-carry **works** at v4_3. This is exactly the **pattern-level coherence** the SFT data was built to deliver.

---

## 2. Calc-tool eval — mechanism perfect, arithmetic at the 100M ceiling

**Script:** `scripts/test_calc_v4.py` (16 prompts), cross-checked by the calc section of `scripts/test_diag_v4.py` → `evals/diag_v4_3/results.md`.
**The tool loop:** chad emits `<calc>EXPR</calc>`; the runtime evaluates `EXPR` with a safe math evaluator (`aux_gen._safe`) and feeds `<result>VAL</result>` back as a user turn; chad then produces the final in-character reply. The probe runs this **full loop**, exactly as the runtime would.

**Findings (16-prompt run):**

| What was measured | Result |
|---|---|
| Fired `<calc>` | **16 / 16** |
| Produced a **valid, evaluable** expression | **16 / 16** |
| Used the `<result>` **in-character** in the final reply | **16 / 16** |
| Arithmetic **actually correct** (right operands for the question) | **~9 / 16 ≈ 56%** |

**The mechanism is perfect; the arithmetic is not.** The failure is **operand extraction / transcription**, not the tool plumbing:
- **Direct "A op B" works.** `256 + 789` → `<calc>256+789</calc>`; `23 ko 7 se multiply` → `23*7`; `100 ko 4 logo me` → `100/4`; `15% of 200` → `15*200/100` — all correct.
- **Word-problems / percentages / sqrt mangle the operands.** `2 plus 2` → `2+2*140` (or `2+2+3`); `15% of 200` sometimes → `15*200/100+469`; multi-step word problems pull the wrong numbers (`5000 − 2345` → `2345−1798`); `10 percent on 600` → `600/100` (drops the 10).

The committed `diag_v4_3` run independently reproduces this: all 10 calc prompts fire and use the result, but `2 plus 2 → 2+2+3=7`, `5000−2345 → 2345−1798=547`, and `10% on 600 → 600/100=6` are wrong-operand, while every clean `A op B` is right.

**Read:** this is the **100M math-reasoning ceiling**, not a bug. The model has learned the **tool-use pattern** flawlessly (a pattern-level skill); it has **not** learned to bind arbitrary natural-language quantities to the right slots of an expression (a reasoning skill). Product implication: **trust the loop, don't trust the operands for anything beyond direct A-op-B.**

---

## 3. Memory / recall probes — fact-recall is broken; topic-continuity works

This is where the parameter-bound limit is sharpest. Two probes, both **inside the 1024-token context** (so this is *not* a context-length problem — the fact is provably still in the window):

### 3a. Name recall (`scripts/test_memory_v4.py`)
Tell chad a name, then ask for it back 1–3 turns later. **Four novel names** so a correct answer can't be a lucky echo; the recall turn is sampled **4 seeds** to separate "can't" from sampling noise.

| Name | Asked back | Recalled? |
|---|---|---|
| Rohan | after 1 intervening turn | **miss (0/4)** |
| Karan | immediately, in English | **miss (0/4)** |
| Simran | after 1 turn | **miss (0/4)** |
| Vikram | after 1 turn | **miss (0/4)** |
| Arjun | immediately | "hit" (2/4) — **FALSE POSITIVE** |

**0 / 4 genuine novel names recalled.** The only "hit" is **Arjun**, which is a **false positive**: "Arjun" is the creator's name, baked into the identity data, so the token is **overlearned** and surfaces regardless of context — not actual recall. When the correct name token is inspected in the logits, it sits at **rank ~3,887–16,115 of 32k** — i.e. the model has essentially **no probability mass** on the right answer.

### 3b. Fact-type recall + topic-continuity control (`scripts/test_recall_v4.py`)
Five **fact types** (pet name, color, age, city, food-preference) probed for recall, **plus a topic-continuity control** that should pass even if fact-recall fails. Recall turn sampled greedy (argmax = best case) + 3 seeds.

- **Discrete-fact recall is BROKEN and confabulates:** age `22` → says 16/17/18; city `jaipur` → says **pune**; color `blue` → says **pink**. It doesn't just fail to recall — it **invents a confident wrong value**.
- **Topic / thread continuity WORKS (control passed):** asked to *use* a fact thematically (e.g. "physics exam tomorrow → give advice"), it stays on-theme. The control scenario (gym → lazy → give a tip) holds the thread.

### 3c. The distinction (the load-bearing conclusion)
| Capability | Example | v4_3 | Why |
|---|---|---|---|
| **Conversational coherence / stay-on-theme** | carry the gym topic; stay gentle while sad; use "exam" thematically | **WORKS** | **pattern-level** — the SFT data delivered it |
| **Working-memory / variable-binding** | recall the exact name/age/city told 2 turns ago | **BROKEN** | a **reasoning skill** 99M lacks; not addressable by more data |

The model can **stay in the conversation** but cannot **track specific state inside it**. These look similar from the outside ("does it remember what we were talking about?") but are different capabilities — and only the first is within reach of a 99M model.

---

## 4. Product implication

> **Template known facts deterministically; do not trust the model to recall them.**

If the product needs the user's name, city, age, order number, or any specific stated value later in the conversation, that value must be **stored by the application and injected back into the prompt** (or templated into the reply) — never reconstructed from the model's "memory." The model will confidently confabulate a wrong value (jaipur→pune, 22→17, blue→pink). The same rule applies to arithmetic: route exact operands through the `<calc>` loop deterministically rather than relying on the model to transcribe quantities from a word problem. What the model **can** be trusted with is the **conversational layer**: tone, voice, staying on theme, and firing the tool — the pattern-level behaviours the SFT data shaped.
