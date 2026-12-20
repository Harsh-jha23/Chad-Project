# 11 — Limitations & Findings (what a 99M Hinglish model can and cannot do)

This is the **synthesis chapter**: the hard-won conclusions of the whole **chad** project
(~99M-param, decoder-only Hinglish roast-bot, pretrained on **4B tokens ≈ 40 tokens/param**),
distilled across **6 SFT data versions (v1 → v2 → v3 → v4 → v4_2 → v4_3)** plus a **DPO/RPO**
stage. If you read only one file months from now, read this one.

> **The thesis in one line.** Everything that is **pattern, format, style, or routing** was won
> with data; everything that is **reasoning or world-knowledge** hit a hard **parameter-count
> ceiling** that *no amount of SFT data, and no clever objective, ever moved.* Voice, relevance,
> format, manners, and tool-call syntax are **solved**; **funny, facts, math-from-prose, and
> memory** are **ceiling-bound** at 99M.

The deep dives:
- [`the-100m-ceiling.md`](the-100m-ceiling.md) — each parameter-bound failure (funny / facts /
  math-from-prose / memory) with its exact probe numbers, *why* each is reasoning not pattern, the
  **pattern-coherence vs variable-binding** distinction, and the product implications.
- [`iteration-lessons.md`](iteration-lessons.md) — the methodological lessons learned the hard way
  (blend→split-personality, ratio-is-not-the-lever, data-earns-epochs, upvotes≠savage,
  DPO=cleanup-not-capability).
- [`scaling-and-next-steps.md`](scaling-and-next-steps.md) — the scaling reality (40 tok/param,
  Hinglish is low-resource, free-TPU-limited) and the honest paths to actually break the ceiling.

---

## The central distinction — DATA-ADDRESSABLE vs PARAMETER-BOUND

This is the project's **#1 lesson**. Every capability sorts into one of two columns. The left
column **moved with data** (better SFT corpus → measurably better). The right column **did not move
with data** — it is the 99M ceiling, and it is reasoning/knowledge, not pattern/format.

| **DATA-ADDRESSABLE** (pattern / format / style — **SFT moves these**) | Supporting number / eval |
|---|---|
| **Persona / voice** (chill Gen-Z Hinglish) | **voice 1.93/2** @ v4_3 (`evals/sft_v2_100_v4_3_final`) |
| **Relevance / input-binding** | **1.84/2** @ v4_3 — *beats* v2's 1.82; v4 was **1.27**. Fixed by input-coupled **mt_banter** multi-turn data |
| **Conversational coherence / stay-on-theme** | **coh 0.99**; topic-continuity **control PASSED** (`test_recall_v4.py`) |
| **Manners / match-energy** (don't roast the un-inviting) | **badroast 24% → 3.9%** (v4 → v4_3); RPO **2.0%** |
| **Output format / clean stops** | **0/102** no-clean-stop, **0/102** loopy @ v4_3 |
| **Tool-CALL format** (emit `<calc>…</calc>`, use `<result>`) | calc **fires 16/16**, valid expr **16/16**, used in-character **16/16** |
| **Reddit-voice leak suppression** | v2 **0/102** leaks; RPO closed the English-leak channel **13/103 → 1–2/103** |

| **PARAMETER-BOUND** (reasoning / knowledge — **data NEVER moved these → the 99M ceiling**) | Supporting number / eval |
|---|---|
| **FUNNY** | every roast v1→v4_3 read **"uncanny / try-hard"** — the costume of a joke, no comedic substance. Needs world-knowledge + theory-of-mind + constructed surprise. *Not* data-addressable |
| **FACTS** | factual / instruction queries ("explain photosynthesis") → **word-salad**; no world-knowledge to add via SFT |
| **MATH-FROM-PROSE** | calc mechanism perfect (**16/16 fire**) but arithmetic only **~9/16 ≈ 56%** — direct `A op B` works, word-problems / percentages mangle the operands |
| **MEMORY / VARIABLE-BINDING** | **0/4 novel names** recalled (correct token at **rank #3,887–16,115 of 32k**); discrete facts confabulated (jaipur→pune, 22→17, blue→pink); the one creator-name hit is a **false positive** |

> **The distinction in one sentence:** the model remembers **what you're talking about**
> (topic continuity — pattern-level — **works**) but not **the facts you told it**
> (variable-binding — reasoning — **fails**), even when the fact is provably still inside the
> 1024-token context window.

---

## The DPO corollary — preferences, not skills

DPO/RPO did exactly the **cleanup / tone / leak-suppression** it was asked to do
(`docs/08-dpo-alignment/`): offensive-English-under-provocation **13/103 → 1–2/103**, tone
**1.71 → 1.83**, bad-roast **3.9% → 2.0%**. But it produced **no capability gain** — the hoped-for
**"funny" step-change was absent**, and it **could not fix the recall failure**. DPO reshapes
preferences *within existing ability*; it cannot *create* a skill.

> **Data installs behavior via SFT, not via clever objectives.** On a 100M model, SFT (and the
> SFT-pull inside RPO's NLL-on-chosen term) is the only force that reliably installs new behavior.
> Preference objectives re-rank what is already there.

---

## How to read the rest of this chapter

- The **right column** of the central table is the subject of [`the-100m-ceiling.md`](the-100m-ceiling.md).
- The **methodology** that produced these conclusions — the failed experiments that taught the
  most — is [`iteration-lessons.md`](iteration-lessons.md).
- The **way out** (bigger base, or 100M-as-style-layer + bigger-model wit at inference) is
  [`scaling-and-next-steps.md`](scaling-and-next-steps.md).

Numbers above are cross-linked to their source evals; nothing here is re-derived — it is the
faithful synthesis of the per-stage records in `docs/05-training/`, `docs/07-evaluation/`, and
`docs/08-dpo-alignment/`.
