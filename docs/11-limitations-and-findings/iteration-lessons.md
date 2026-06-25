# Iteration lessons — what the failed experiments taught

The capability conclusions in [`the-100m-ceiling.md`](the-100m-ceiling.md) were not free; they cost
**six SFT data generations and a DPO stage**, and several of those were *failed* experiments that
taught more than the successes. This file collects the **methodological** lessons — the ones about
*how to improve a small model*, learned the hard way. Each is a short titled lesson with its
evidence; the full per-run numbers live in `docs/05-training/sft-runs.md` and
`docs/08-dpo-alignment/`.

---

## Lesson 1 — Restyle, don't raw-blend (the split-personality failure)

**Hypothesis (v3):** add "roast as flavor" by **blending** the savage roast corpus with a large
generic Hinglish corpus (24.3M tokens, ~7× v2, roast loss share held at 22%).

**Result: FAILED → split-personality.** Relevance fell to **1.61** and persona to **1.31** (both
*down* from v2's 1.82 / 1.98); a blind pairwise lost **70–32** to v2. The blended generic Hinglish
**diluted the chad register** — the model oscillated between two voices instead of fusing them.

**Lesson.** A persona is not the *average* of two corpora. To add a flavor, **restyle** the data
into the target voice; do **not** raw-blend a foreign distribution and hope the ratio holds the
persona together.

---

## Lesson 2 — Ratio is not the lever; add data by volume (the v4_2 backfire)

**Hypothesis (v4_2):** v4's distill share (35k) dominated and hurt relevance, so **cut distill
35k → 8k** to rebalance the ratio.

**Result: FAILED on every axis.** Val *dropped* to **2.646** (lower than v4's 2.89 — because the
smaller corpus is *easier*) while the model got **worse**: relevance **1.09**, erratic tool use
(cutting distill *removed* the consistent tool examples without adding any relevance signal). This
is the project's **cleanest single example of "lower val, worse model."**

**Lesson.** **Ratio is not the lever.** Cutting fluent data to fix a ratio hurt coherence and voice
and bought nothing. The fix for a missing capability is to **ADD the right data by volume**, not to
**subtract** existing data to rebalance shares.

---

## Lesson 3 — Data earns epochs ("more epochs always overfit" was wrong)

**The prior belief:** more epochs always overfit. v1 *seemed* to confirm it — on **5.5M tokens,
unmasked**, val flat-lined and **memorization set in by ~iter 100** while train kept falling.

**The correction (v4_3):** with **4.14M loss tokens + input-coupled relevance data
(`mt_banter`)**, val **kept improving through ~iter 575 (≈4.5 of 5 epochs)** and only **flattened —
not diverged — afterward** (575→625: val 2.8127 → 2.8170, a +0.004 wobble; train still gently
falling, gap a tame ~0.37). Running the full **5 epochs was *productive*** — the exact opposite of
v1's verdict.

**Lesson.** "Epochs overfit" is conditional on *data*. On small/unmasked data, yes. With **enough**
data **and** the right (input-coupled) signal, **data earns epochs** — the corpus, not a fixed epoch
count, sets the budget. (The v4_3 run made this safe operationally by turning early-stop OFF and
letting `best.pt` keep the val-optimum.)

---

## Lesson 4 — Upvotes reward wholesomeness, not savagery (the mining dead-end)

**Hypothesis:** mine Reddit for high-upvote comments to get free "savage chad" training pairs.

**Result: dead-end.** Two findings killed it: (a) **upvotes reward WHOLESOMENESS, not savagery** —
the upvote-delta signal is anti-correlated with the chad target; and (b) top comments are **91%
orphaned top-level** posts with **no question/answer pair** to learn a *reply* from. (The v1 model,
trained closest to raw Reddit voice, was "wholesome, memorizes" and ranked **worst of 6**.)

**Lesson.** **Generation/distillation beat filtering.** You cannot *mine* the target persona out of
a corpus whose own reward signal points the wrong way; you have to **generate** it. This is why the
whole SFT pipeline pivoted to GPT-5.5 + DeepSeek-distilled conversations rather than filtered Reddit
pairs. (It is also why "borrow human wit as *answers*" — see the funny workaround in
[`the-100m-ceiling.md`](the-100m-ceiling.md) — is distillation, not mining.)

---

## Lesson 5 — DPO is cleanup, not capability

**What DPO/RPO bought:** real, valuable **cleanup** — offensive-English-under-provocation
**13/103 → 1–2/103**, tone **1.71 → 1.83**, bad-roast **3.9% → 2.0%**
(`docs/08-dpo-alignment/results-and-ship-decision.md`).

**What it did NOT buy:** any **capability**. The **"funny" step-change was absent**, and it
**could not fix the recall failure**. DPO operates on *pairs* — it re-weights mass *inside* the
model's existing distribution. It **cannot create a skill** that the SFT base did not have.

**Lesson.** Use a preference objective for **distribution-level cleanup** (tone, leak-suppression,
preference shaping) and expect **nothing** on capability. The 100M ceiling is identical before and
after DPO.

> **Bonus (the razor's edge).** Pure DPO has **no stable operating point on 100M**: textbook
> β=0.1/lr5e-6 **collapses to gibberish** (`<cal<<<<<<`, reward-margin +6→+19), while β=0.5 is
> **coherent but inert** (persona barely moves, bad-roast *rises* to ~8%). The fix that shipped was
> **RPO = DPO + NLL-on-chosen** — and the NLL term works precisely *because* it is **SFT**, the one
> force that reliably installs behavior on a small model. See `docs/08-dpo-alignment/training-and-the-100m-razor.md`.

---

## The meta-lesson — data installs behavior via SFT, not clever objectives

Every lesson above collapses into one principle:

> **On a 100M model, SFT (by example) is the only reliable way to install behavior.** Blending
> doesn't fuse personas, ratio-tuning doesn't add capability, mining can't extract a persona, and
> preference objectives can't create skills. What worked, every time, was **generating the right
> data and SFT-ing on it** — and even the working DPO recipe (RPO) succeeded by smuggling an SFT
> term inside.

Corollary for next time: when a behavior is missing, ask first **"is this pattern or
reasoning?"** (the [central distinction](README.md)). If pattern → generate data and SFT it in. If
reasoning → it is the [ceiling](the-100m-ceiling.md); no objective will fix it, so source it from
outside the model. See [`scaling-and-next-steps.md`](scaling-and-next-steps.md).
