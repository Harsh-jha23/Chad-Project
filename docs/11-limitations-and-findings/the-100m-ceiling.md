# The 100M ceiling — the four parameter-bound failures

The single most important finding of the project is that a ~99M-param model has a **hard
capability ceiling** that is **orthogonal to data quality**. Four capabilities sit on the wrong
side of it: **funny, facts, math-from-prose, and memory/variable-binding**. Across six SFT data
generations and a DPO stage, *none* of them moved. This file is the deep dive on each — the exact
probe numbers, and **why each is a reasoning skill, not a pattern**.

The unifying claim:

> **Pattern-level coherence is data-addressable; variable-binding / reasoning is
> parameter-bound.** The model *has* the first (it stays on theme, carries a topic, matches energy,
> and fires the tool) because the SFT data delivered it. It *lacks* the second (recall a specific
> value, bind prose quantities to operator slots, construct a genuine joke) because those are
> reasoning skills a 99M model does not have, **regardless of how good the data is.**

Source evals: `docs/07-evaluation/capability-probes.md`, `evals/diag_v4_3/results.md`, and the
probe scripts `scripts/test_memory_v4.py` / `test_recall_v4.py` / `test_calc_v4.py`. Model under
test throughout: **SFT v4_3** (`runs/sft/sft_v4_final/best (1).pt`, iter 575, masked val 2.8127).

---

## 1. FUNNY — the costume of a joke without the substance

**The finding.** Across the entire lineage **v1 → v4_3**, *every* roast read as **"uncanny /
try-hard."** The model produces the *shape* of a joke — the rhythm, the slang, the gif tag, the
clapback cadence — but not the *content* of one. It is the costume of a joke without comedic
substance.

**Why it's reasoning, not pattern.** A genuine joke requires three things the model cannot supply:

| Ingredient of "funny" | Why 99M lacks it |
|---|---|
| **World-knowledge** | the setup/twist needs real facts to subvert; the base has near-zero reliable world-knowledge (see §2) |
| **Theory-of-mind** | a roast must model *what the target finds cutting*; that is reasoning about another agent's state |
| **Constructed surprise** | humor is a controlled violation of an expectation the model itself must set up and then break — a multi-step plan, not a next-token pattern |

You can teach the **format** of a roast (the SFT data did — voice 1.93/2). You **cannot** teach the
*generation* of wit by example, because each new joke is a fresh reasoning problem, not a template
to fill.

**The workaround (the only thing that worked).** Rather than ask the model to *generate* humor,
**distill REAL Reddit humor as answers** — i.e. borrow human wit and have the model reproduce it
in-voice. This is the recurring escape hatch for every ceiling-bound skill: *source the capability
from outside the 99M model and let the 99M model only do the Hinglish styling.*

**DPO confirmation.** The DPO/RPO stage was the cleanest possible test of "can a preference
objective add funny?" — its `chosen` set was the savage one-liners. Result: the **"funny"
step-change was absent** (`docs/08-dpo-alignment/training-and-the-100m-razor.md` §6). DPO sharpened
tone and closed leaks but added **zero** comedic capability.

---

## 2. FACTS — factual queries are word-salad

**The finding.** Factual / instruction queries — "explain photosynthesis," novel-factual prompts —
degrade to **word-salad**. This was flagged as a residual weakness as early as v2 ("absurd /
novel-factual prompts drift to word-salad," `docs/05-training/sft-runs.md` §2) and persisted
unchanged through v4_3.

**Why it's reasoning, not pattern.** There is simply **no world-knowledge to add via SFT**. The
base was pretrained on **4B tokens of Hinglish Reddit** — a conversational, low-resource, factually
sparse corpus. SFT changes *register and behavior*, not *stored knowledge*; you cannot fine-tune in
facts the base never learned. A 99M model trained on chat banter has neither the parameters to
store a broad fact base nor the pretraining exposure to have learned one.

**Implication.** Treat chad as **knowledge-free**. Any factual answer the product needs must come
from a retrieval layer or a larger model — never from chad's weights.

---

## 3. MATH-FROM-PROSE — perfect mechanism, ceiling-bound arithmetic

This is the **clearest** demonstration of the pattern-vs-reasoning split, because the two halves
are measured separately on the same 16-prompt probe (`scripts/test_calc_v4.py`).

| What was measured | Result |
|---|---|
| Fired `<calc>` | **16 / 16** |
| Produced a **valid, evaluable** expression | **16 / 16** |
| Used the `<result>` **in-character** in the final reply | **16 / 16** |
| Arithmetic **actually correct** (right operands for the question) | **~9 / 16 ≈ 56%** |

**The mechanism is perfect; the arithmetic is not.** The failure is **operand
extraction/transcription**, not the tool plumbing:

- **Direct "A op B" works** — every clean case is right: `256 + 789` → `<calc>256+789</calc>`;
  `23 ko 7 se multiply` → `23*7`; `100 ko 4 logo me` → `100/4`; `15% of 200` → `15*200/100`.
- **Word-problems / percentages / sqrt mangle the operands** — `5000 − 2345` →
  `<calc>2345-1798</calc>` (pulls the wrong numbers); `10 percent on 600` → `600/100` (drops the
  10); `2 plus 2` → `2+2+3` / `2+2*140`. The committed `evals/diag_v4_3/results.md` independently
  reproduces all three wrong-operand cases while every clean `A op B` is right.

**Why it's reasoning, not pattern.** Emitting `<calc>…</calc>` and consuming `<result>` is a
**pattern** the model learned flawlessly. **Binding an arbitrary natural-language quantity to the
correct slot of an arithmetic expression** ("I had 5000, bought a 2345 phone, how much left" →
`5000-2345`) is a **reasoning** step: parse the prose, identify the operands, choose the operator.
That step is at the ceiling. The tool-use scaffold can be taught; the word-problem comprehension
cannot.

**Product implication.** **Trust the loop, don't trust the operands** for anything beyond direct
`A op B`. Where exact arithmetic matters, the application should extract the operands and feed the
expression deterministically, using the model only to fire the tool and style the result.

---

## 4. MEMORY / VARIABLE-BINDING — the sharpest ceiling

This is where the parameter-bound limit is most decisive, and the most counter-intuitive: it fails
**even with the fact still inside the 1024-token context window.** This is **not** a context-length
problem — the fact is provably in the window.

### 4a. Name recall (`scripts/test_memory_v4.py`)

Tell chad a name, ask for it back 1–3 turns later. Four **novel** names so a correct answer cannot
be a lucky echo; recall turn sampled **4 seeds** to separate "can't" from sampling noise.

| Name | Asked back | Recalled? |
|---|---|---|
| Rohan | after 1 intervening turn | **miss (0/4)** |
| Karan | immediately, in English | **miss (0/4)** |
| Simran | after 1 turn | **miss (0/4)** |
| Vikram | after 1 turn | **miss (0/4)** |
| Creator's name | immediately | "hit" (2/4) — **FALSE POSITIVE** |

**0 / 4 genuine novel names recalled.** The only "hit," the creator's name, is a **false positive**: it is
the creator's name baked into the identity SFT data, so the token is **overlearned** and surfaces
regardless of context — not actual recall. When the correct name token is inspected in the logits,
it sits at **rank ~3,887–16,115 of 32k** — i.e. essentially **no probability mass** on the right
answer.

### 4b. Fact-type recall + topic-continuity control (`scripts/test_recall_v4.py`)

Five fact types (pet name, color, age, city, food-preference) probed for recall, **plus a
topic-continuity control** that should pass even if fact-recall fails. Recall turn sampled greedy
(argmax = best case) + 3 seeds.

- **Discrete-fact recall is BROKEN and confabulates.** It does not merely fail — it **invents a
  confident wrong value**: age `22` → says **16/17/18**; city `jaipur` → says **pune**; color
  `blue` → says **pink**.
- **Topic / thread continuity WORKS (control passed).** Asked to *use* a fact thematically
  ("physics exam tomorrow → give advice"), it stays on-theme. The gym → lazy → give-a-tip control
  holds the thread.

### 4c. The load-bearing distinction

| Capability | Example | v4_3 | Why |
|---|---|---|---|
| **Conversational coherence / stay-on-theme** | carry the gym topic; stay gentle while sad; use "exam" thematically | **WORKS** | **pattern-level** — the SFT data delivered it |
| **Working-memory / variable-binding** | recall the exact name/age/city told 2 turns ago | **BROKEN** | a **reasoning skill** 99M lacks; not addressable by more data |

The two look identical from the outside ("does it remember what we were talking about?") but are
**different capabilities**. The model can **stay in the conversation** but cannot **track specific
state inside it** — and only the first is within reach of a 99M model.

---

## Product implications (the operating rules)

These follow directly from the four failures and are the rules the product must encode:

1. **Template known facts deterministically; never trust the model to weave them in.** If the
   product needs the user's name, city, age, order number, or any specific stated value later, the
   **application** must store it and inject it back into the prompt (or template it into the reply).
   The model will confidently confabulate a wrong value (jaipur→pune, 22→17, blue→pink).
2. **Distill real humor; don't ask the model to generate it.** Source wit from a curated bank or a
   larger model and let chad reproduce it in-voice.
3. **Best-effort calc only.** Trust the `<calc>` loop's *mechanism*; route exact operands through
   it deterministically rather than relying on the model to transcribe quantities from prose.
4. **Knowledge-free by default.** Factual answers come from retrieval or a bigger model, not from
   chad's weights.

What the model **can** be trusted with is the **conversational layer** — tone, voice, staying on
theme, and firing the tool. Those are the pattern-level behaviors the SFT data shaped, and they are
genuinely solved. See [`scaling-and-next-steps.md`](scaling-and-next-steps.md) for how to actually
lift the ceiling.
