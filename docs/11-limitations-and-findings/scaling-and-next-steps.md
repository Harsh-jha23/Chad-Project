# Scaling reality & honest next steps

This file states the **scaling reality** of chad — why 4B tokens is a *modest, data-limited* first
run rather than overfeeding — and the **honest paths** to actually break the
[100M ceiling](the-100m-ceiling.md). It is the "where do I go from here" companion to the findings.

---

## 1. The scaling reality — under-trained, not overfed

chad's base is **~99M params pretrained on 4B tokens ≈ 40 tokens/param.** Against Chinchilla's
compute-optimal **~20 tok/param**, 40 looks like *plenty*. It is not — for a small model it is
**deliberately UNDER-trained:**

| Model | tokens/param | Read |
|---|---|---|
| Chinchilla compute-optimal | ~20 | the *training-compute* optimum, not the *quality* optimum |
| **chad (this project)** | **~40** | a modest first run — under-trained for a model this small |
| SmolLM-135M (reference) | **~4,400** | small LMs are overtrained **far past** Chinchilla because inference is cheap and quality keeps rising |

**Why small models are overtrained.** Chinchilla optimizes *training* compute; production small
models optimize *quality at fixed inference cost*, so they pour **orders of magnitude more tokens**
through a small network (SmolLM-135M ≈ **4,400 tok/param**, ~110× chad's 40). So **4B tokens for
99M is not overfeeding** — it is the opposite, a first pass that leaves quality on the table.

**But more of the *same* tokens would not lift the [ceiling](the-100m-ceiling.md).** More Hinglish
chat data buys lower perplexity and better *pattern* skills; it does **not** add world-knowledge,
math reasoning, or working memory. Under-trained or not, the **funny/facts/math/memory** failures
are about **capacity and knowledge**, not token count.

---

## 2. Why the run is this size — the real limits

The 4B-token, 99M-param scope was set by **two hard, external constraints**, not by a design
preference:

| Limit | Detail |
|---|---|
| **(1) Collectable quality Hinglish** | Hinglish is **low-resource**. The ceiling on *clean, in-register* romanized Hinglish that could be collected was **~4B tokens** (96% Reddit, per `docs/03-data-collection/`). You cannot 100× the corpus the way an English run can. |
| **(2) Free Kaggle TPU, 20h/week** | Pretrain ran on **free Kaggle TPU v5e-8**, capped at **~20h/week**, with cross-session resume stitched via published-checkpoint datasets. That budget bounds both model size and token count. |

So 4B is **data-limited and compute-limited**, not a deliberately small target. Calling chad
"overtrained" or "overfed" inverts the reality: it is a **data-limited, compute-limited first run.**

---

## 3. The honest paths to break the ceiling

The capability failures (funny/facts/math/memory) are **parameter-bound**. No SFT-data or
DPO-objective change touches them. To **genuinely** improve capability there are exactly two honest
routes:

### Path A — bigger base, then finetune (lift the ceiling)

Take a **1–3B** open base that already has world-knowledge, math, and working memory, and finetune
it for the Hinglish chad persona. This is the only route that **raises** the ceiling itself: the
reasoning/knowledge come *with* the bigger base; the SFT pipeline (which already works for
pattern/voice — voice 1.93/2, relevance 1.84/2) installs the persona on top.

- **Pro:** funny/facts/math/memory become reachable because the base actually has the capacity.
- **Con:** more compute; the free-TPU 20h/week budget is the binding constraint, and inference
  cost rises.

### Path B — 100M as a Hinglish style/voice LAYER + external wit/facts (route around it)

Keep the 99M model as what it is **provably excellent at** — a **Hinglish style/voice layer** — and
**source the capability it lacks from outside** at inference time:

- **Wit** ← a curated humor bank or a larger model (the "distill REAL Reddit humor as answers"
  workaround, generalized to inference-time retrieval).
- **Facts** ← retrieval or a bigger model.
- **Math** ← the deterministic `<calc>` loop with app-extracted operands.
- **Memory** ← the application templates known state into the prompt
  (the rule from [`the-100m-ceiling.md`](the-100m-ceiling.md) §product-implications).

- **Pro:** cheap; uses the 99M model only for what it does well (voice, tone, staying on theme,
  firing tools), and the heavy lifting lives in a layer you control.
- **Con:** it does not make *the model itself* smarter — it is an architecture choice, not a
  capability gain. The model stays at its ceiling; the *system* gets better.

---

## 4. The bottom line

> chad's base is **under-trained, not overfed** (40 vs ~4,400 tok/param), and the run is the size it
> is because Hinglish is **low-resource (~4B)** and the compute was **free-TPU-limited (20h/week)** —
> not by choice. More of the same data lowers perplexity but **cannot** lift the
> [parameter-bound ceiling](the-100m-ceiling.md). To genuinely improve **funny / facts / math /
> memory** you must either **(A) finetune a bigger base (1–3B)** to raise the ceiling, or **(B) keep
> 100M as a Hinglish voice layer and source wit/facts/state from a bigger model or curated bank at
> inference.** Everything else in this chapter is about getting maximum value *within* the 99M
> ceiling; this file is about the only two ways *past* it.
