# SFT Runs — v1 → v4_3 (the full ladder)

Six SFT data generations, nine training runs, one network (98,913,024 params, unchanged
throughout). Every run is a **warm-start** of the pretrained base (load weights only, fresh
AdamW + fresh cosine from iter 0) on the same SFT LR family (peak **5e-5**, floor **5e-6**),
differing only in **data**, **masking**, and **epoch/step budget**. The thread is
*dissatisfaction → regenerate the data → re-measure*, never *touch the architecture*.

All numbers below are read directly from each run's `out/log.csv` / `log.csv` and
`progress.txt`, and from each dataset's `data/processed/<v>/meta.json`. Eval rubric numbers
(relevance / persona / coherence / badroast %) are owned by `docs/07-evaluation/`; they appear
here only as one-line headlines. DPO is a separate stage — see `docs/08-dpo-alignment/`.

---

## Master table — every SFT run

| Run | Init from | Train tok (loss tok) | Masked? | Epochs / steps | iter-0 val | **Best val @ iter** | Eval headline | Rank |
|---|---|---|---|---|---|---|---|---|
| **v1** | base | 5,532,869 (—) | **no** | 3 / 504 | 5.0123 | **3.7769** @450 | wholesome, memorizes | 6 (worst) |
| **base→v2** | **base** | 3,434,948 (2,708,600) | yes | ~3 / 312 | 4.1124 | **2.7716** @275 | full chad, 0 leaks → ex-champion | **2** |
| **v1→v2** | v1-SFT | 3,434,948 (same) | yes | ~3 / 312 | 4.1768 | 2.7786 @275 | A/B loser (tie) | — |
| **base→v3** | base | 24,317,337 (13,210,783) | yes | 3 / 2,226 | 3.0925 | **2.1153** @2100 | rel/persona regressed | 5 |
| **v1→v3** | v1-SFT | 24,317,337 (same) | yes | 3 / 2,226 | 2.9471 | 2.0869 @1900 | A/B arm (v3 line dead) | — |
| **base→v4** | base | 1,751,889 (1,167,662) | yes | 3 / 159 | 4.4226 | **2.8934** @140 | tools+manners, cringe fixed; rel regressed | 3 |
| **base→v4_2** | base | 913,552 (579,766) | yes | 3 / 81 | 4.3891 | **2.6460** @70 | lower val, worse everywhere | 4 |
| **base→v4_3** | base | 4,139,793 (2,538,931) | yes | **5** / 625 | 4.6987 | **2.8127** @575 | THE relevance win → **final SFT** | **1 (best)** |

> **Lower val ≠ better model.** v4_2 (2.646) and v3 (2.115) have the *lowest* val numbers and are
> two of the *worst* models. Val is only comparable within the same data + masking; across
> different corpora a lower number usually means an *easier distribution*, not a better persona.
> See "Why SFT val is not comparable" below.

**Final ranking (by held-out eval, not val):**
**v4_3 > base→v2 > v4 > v4_2 > v3 > v1.**

---

## Warm-start: what it is, and why it matters here

Every SFT run sets `warm_start=True`. In both `train_tpu.py` and the per-run Kaggle kernels this
means: **load the model weights from the mounted checkpoint, discard its optimizer state, and
restart the LR schedule at iter 0.** A *full resume* (used in pretrain v22→v23) instead restores
optimizer + iter + best_val + patience; warm-start does none of that — it is a fresh fine-tune of
pretrained weights.

```python
# this session's OWN out_dir ckpt always wins -> full resume (mid-run restart safe)
if cfg.warm_start and resume_from != _own:      # external ckpt, not our own out_dir
    model.load_state_dict(ck["model"])          # WEIGHTS ONLY -> fresh AdamW + fresh cosine, iter 0
else:
    iter_num, best_val, patience = ck["iter_num"], ck["best_val"], ck.get("patience", 0)  # full resume
```

So every SFT run begins with the base (or v1) weights but a **clean optimizer and a fresh
warmup→cosine over its own short step budget**. The warm-start *source* is whatever single
`ckpt.pt` the `/kaggle/input/**/ckpt.pt` glob resolves — which is exactly how the A/B arms run:
identical config, only the mounted checkpoint changes (base `ckpt.pt` vs the v1-SFT `ckpt.pt`).

**The iter-0 val reads the warm-start gap.** Because the optimizer is fresh, iter-0 val is the
*pretrained model's loss on the new SFT distribution before any SFT update*. It jumps every time
the template/register changes: 5.01 (v1, base never saw the chat template) → 4.11 (base→v2) →
3.09 (base→v3, easier blended corpus) → 4.42/4.39 (v4/v4_2) → 4.70 (v4_3, hardest/most-diverse
corpus). The size of the iter-0 → iter-1-eval drop is the single largest learning delta in any
SFT run.

---

## Why SFT val is **not** comparable to pretrain val (or across SFT corpora)

The pretrain base bottomed at val **3.77**; SFT runs report 2.1–2.9. **None of these is a
"1-point improvement in language modeling."** Three things make SFT val a different, lower,
*corpus-specific* number:

1. **Narrower distribution.** SFT val is computed over the chat-template + chad-register corpus —
   a far smaller, more self-similar slice than the open Hinglish pretrain val. Predicting
   in-distribution chat is intrinsically lower-loss than predicting arbitrary internet text.
2. **Response-only masking (v2+).** With `train_mask.bin`, cross-entropy is taken **only on
   response tokens** (`y.masked_fill(~m, -100)`); user/prompt tokens are `-100` (ignored). The
   average covers only the structured response span — mechanically lower than an unmasked average.
3. **Different corpus per generation.** v3's 2.115 looks "great" only because the blended
   1M-Hinglish slice is an *easier* distribution to model than the dense generated-chad corpus —
   not because v3 is a better chad. Likewise v4_2's 2.646 is low because cutting distill to 8k
   left an *easier, less varied* corpus, while quality *fell*.

**Rule of thumb:** compare SFT val *only* to runs with the **same data and masking** — that is
what makes the base→v2 vs v1→v2 A/B (and the base→v3 vs v1→v3 A/B) legitimate. The cross-corpus
verdicts come from the held-out **eval** (`docs/07-evaluation/`), never from val.

---

## Shared SFT recipe (constant across all runs unless noted)

| Knob | Value | Per-run overrides |
|---|---|---|
| Accelerator | Kaggle TPU v5e-8 (`TpuV5E8`) | v3 also had a T4 GPU arm |
| LR peak / floor | 5e-5 / 5e-6, cosine | constant |
| tok/step | 32,768 (`world 8 × batch 4 × ctx 1024`) | constant |
| Optimizer | AdamW (0.9, 0.95), wd 0.1, grad-clip 1.0, dropout 0.0 | constant |
| Masking | response-only (`train_mask.bin`) | **v1 = none** |
| warmup_iters | 10–50 (sized to the run) | v1/v2 50, v4/v4_2 10, v4_3 20 |
| eval_interval | 10–100 | sized to the run |
| Best-ckpt policy | `best.pt` keeps the lowest-val checkpoint | always |

---

## 1. SFT v1 — the fast, lazy first attempt (no mask)

`runs/sft/sft_v1_logs/out/`. TPU. Warm-started from the base.

| Setting | Value |
|---|---|
| Data | `data/processed/sft_v1`, 132,717 pairs, **5,532,869 train tok** / 62,370 val tok |
| Loss mask | **none** — loss on the *whole* sequence (prompt + response) |
| LR / warmup | 5e-5 → 5e-6, warmup 50, cosine |
| Epochs / steps | 3 / **504** |
| **Best val** | **3.7769 @ iter 450** (≈ the base's own 3.77) |

Loss curve (`log.csv`):

| iter | train | val |
|---|---|---|
| 0 | 5.0086 | **5.0123** |
| 50 | 3.9110 | 3.9582 |
| 100 | 3.8190 | **3.8377** |
| 200 | 3.7035 | 3.8013 |
| 275 | 3.6224 | 3.7874 |
| 450 | 3.6386 | **3.7769** (best) |
| 500 | 3.5993 | 3.8106 |

- **iter-0 val 5.01** = the base had never seen the chat template; its loss on the new format
  starts ~1.2 nats *above* its natural 3.77.
- By **iter 100 val hit 3.84** — the model **learned the format**. That is the entire value v1
  delivered: the chat skin.
- After iter 100 **val flat-lines** (3.78–3.81) while **train keeps falling** (3.82 → 3.60). The
  widening gap is **memorization onset by ~iter 100** — small (5.5M tok) + unmasked, so the model
  memorizes user turns instead of generalizing.
- Best val **3.7769 ≈ base's 3.77**: SFT v1 bought **format + persona, not lower perplexity.**

**Verdict — reject (rank 6).** In-persona Hinglish but **relatable / self-deprecating, not savage
chad**, and it inherited the base's Reddit-voice leak (no clean data, no mask). This is the
disappointment that kicked off every later regeneration.

---

## 2. SFT v2 — loss-masked generated chad corpus (the first real win)

`runs/sft/sft_base_to_v2_logs/out/`. TPU. Warm-started from the **base**. `data/processed/sft_v2/meta.json`:
19,821 train convos, **3,434,948 train tok** (2,708,600 loss tok) / 256,291 val tok.

| Setting | Value |
|---|---|
| Loss mask | **ON** — loss only on **response** tokens |
| LR / warmup | 5e-5 → 5e-6, warmup 50 |
| Epochs / steps | ~3 / **312** |
| **Best masked val** | **2.7716 @ iter 275** → ppl ≈ **16.0** |
| train @ 275 | 2.6474 → **train/val gap ≈ 0.124** |

Curve: val falls monotonically 4.1124 (0) → 3.3491 (25) → 2.9237 (100) → 2.7921 (200) →
**2.7716 (275, best)**, train tracking just below (2.62–2.65 in the tail).

**A healthy fine-tune, the opposite of v1.** The train/val gap is **~0.12–0.15 and stable** — the
model **generalizes the persona, does not memorize**. Masking is what makes this work: the model
is never asked to reproduce user turns, so there is nothing to overfit there.

**Eval headline (full detail in `docs/07-evaluation/`):** relevance **1.82/2**, persona
**1.98/2**, coherence **0.98**, **0 Reddit leaks**, 100% clean end-of-turn stops. Both v1 failures
(irrelevance + Reddit-voice) fixed → **first shippable roast bot. Ex-champion (rank 2).**

**Residual weak spots (the 100M ceiling, not a data bug):** absurd/novel-factual prompts drift to
word-salad; bare greetings get generic template roasts. These motivated v3.

---

## 3. A/B: base→v2 vs v1→v2 — is the v1 SFT a useful intermediate?

Same masked v2 data, same config, **only the warm-start source differs** (base `ckpt.pt` vs the v1
SFT `ckpt.pt`, kernel `v3gpt-sftv2-v1cont`).

| iter | base→v2 val | v1→v2 val |
|---|---|---|
| 0 | **4.1124** | 4.1768 |
| 100 | 2.9237 | 2.9303 |
| 200 | 2.7921 | 2.7981 |
| 250 | 2.7748 | 2.7814 |
| **275 (best)** | **2.7716** | **2.7786** |
| 300 | 2.7775 | 2.7840 |

**Tie — base→v2 marginally ahead at every eval** (best 2.7716 vs 2.7786, a 0.007-nat gap), and
v1→v2 even **started worse** (iter-0 4.18 vs 4.11): routing through v1 gave *no* head start.

**Conclusion: use base→v2** — marginally better *and* one fewer SFT stage. **The v1 SFT branch is
a dead end for the multi-turn chad target.** Go straight from base to the clean masked corpus.

---

## 4. SFT v3 — scale + diversity (regressed; lower val, worse model)

`runs/sft/sft_base_to_v3_logs/out/`. TPU. Warm-started from the base. `ds_sftv3/meta.json`: 21,321 roast
convos + a diversity-selected slice of a ~1M-Hinglish CSV, **24,317,337 train tok** (≈7× v2,
13,210,783 loss tok) / 71,309 val tok, roast loss share held at **22%**.

| Setting | Value |
|---|---|
| Loss mask | ON |
| LR / warmup | 5e-5 → 5e-6, warmup 50 |
| Epochs / steps | 3 / **2,226** |
| **Best masked val** | **2.1153 @ iter 2100** (progress.txt: `DONE at iter 2227 \| best val 2.1153`) |
| iter-0 val | 3.0925 |

Curve: 3.0925 (0) → 2.4357 (100) → 2.2768 (400) → 2.1767 (1000) → 2.1293 (1700) → **2.1153
(2100, best)**. train tracks ~0.10 below val in the tail (2.00 / 2.11) — no overfit.

**A/B arm — base→v3 vs v1→v3** (kernel `v3gpt-sftv3-v1cont`): v1→v3 best val **2.0869 @ iter 1900**
actually edges base→v3's 2.1153 — but this **inverts the v2 A/B pattern only on val, not on
quality**. v3 regressed regardless of arm, so the lower v1→v3 val is moot.

**Eval headline:** relevance **1.61**, persona **1.31** — both *down* from v2 (1.82 / 1.98).
A blind pairwise base→v2 vs base→v3 went **70–32 against v3**. The 24M-token, low-2.x val is the
clearest proof that **lower val ≠ better persona**: the blended Hinglish CSV diluted the chad
register. **Verdict: regression (rank 5).** The "scale the corpus 7×" hypothesis failed — adding
generic Hinglish broadened coverage at the cost of the persona.

---

## 5. SFT v4 — tools + manners distill (cringe fixed, relevance regressed)

`runs/sft/sft_base_to_v4_logs/out/`. TPU. Warm-started from the base. `data/processed/sft_v4/meta.json`:
51,929 train convos, blend = **distill 35,392 + convo 12,023 + calc 6,014**, **1,751,889 train
tok** (1,167,662 loss tok) / 50,261 val tok.

| Setting | Value |
|---|---|
| Loss mask | ON |
| LR / warmup | 5e-5 → 5e-6, warmup 10 (tiny run) |
| Epochs / steps | 3 / **159** |
| eval_interval / early_stop | 10 / patience 6 |
| **Best masked val** | **2.8934 @ iter 140** |
| iter-0 val | **4.4226** (the biggest learning delta of any run) |

Curve: 4.4226 (0) → 3.4444 (10) → 3.0592 (30) → 2.9767 (50) → 2.9319 (70) → 2.9199 (90) →
**2.8934 (140, best)** → 2.8987 (150). train ends ~2.68, val ~2.89 → ~0.21 gap.

**iter-0 val 4.42** is the largest of any SFT run to date — v4 introduced **tool-call syntax and
calc data** the base had never seen, so the cold-start loss is high; the 4.42 → 3.44 drop at
iter 10 is the single steepest learning delta in the project.

**Eval headline:** the **cringe / cliché-roast problem is FIXED** and tools + manners land — but
**relevance regressed to 1.27** and **bad-roast rate rose to 24%**. The 35k distill share
**dominated** the persona: the model became a polite tool-using assistant that lost the savage edge.
**Verdict: mixed regression (rank 3)** — better than v3/v4_2, clearly below v2 on relevance.

---

## 6. SFT v4_2 — distill cut 35k→8k (backfired on every axis)

`runs/sft/sft_base_to_v4_2_logs/out/` (progress.txt) + `runs/sft/sft_v4_2_logs/log.csv` (same run). TPU.
`data/processed/sft_v4_2/meta.json`: 24,537 train convos, blend = **distill 8,000 + convo 12,023
+ calc 6,014**, **913,552 train tok** (579,766 loss tok) / 55,528 val tok.

| Setting | Value |
|---|---|
| Loss mask | ON |
| LR / warmup | 5e-5 → 5e-6, warmup 10 |
| Epochs / steps | 3 / **81** |
| **Best masked val** | **2.6460 @ iter 70** (LOWER than v4's 2.89 — and **worse**) |
| iter-0 val | 4.3891 |

Curve: 4.3891 (0) → 3.2610 (10) → 2.9080 (20) → 2.7643 (30) → 2.6494 (50) → **2.6460 (70, best)**.

**The hypothesis:** v4's distill dominance hurt relevance, so cut distill 35k→8k. **The result:**
val dropped to **2.646** (lower than v4's 2.89, because the smaller corpus is easier) but the model
got **worse on every axis** — **relevance 1.09**, **erratic tool use** (cutting distill *removed*
the consistent tool examples without adding relevance signal). **Verdict: backfired (rank 4).**
This is the cleanest single example in the project of **lower val with a worse model**: cutting
data lowered the loss and degraded behaviour simultaneously.

---

## 7. SFT v4_3 — FINAL SFT: more data earns more epochs (the relevance win)

`runs/sft/sft_v4_final/out/` (`best.pt`, also duplicated as `runs/sft/sft_v4_final/best (1).pt`; both 493,983,682 B).
Kernel `v3gpt-sftv4-3-base` (`TpuV5E8`), warm-start base. `data/processed/sft_v4_3/meta.json`:
**91,313 train convos**, blend = **distill 35,392 + convo 23,774 + calc 15,245 + mt_wholesome 3,396
+ mt_banter 15,006**, **4,139,793 train tok** (2,538,931 loss tok) / 68,964 val tok.

The new lever is **`mt_banter` (15,006 convos)** — multi-turn, **input-coupled** exchanges that
force the response to actually engage the user's turn. That is the **relevance** signal v4/v4_2
lacked.

| Setting | Value |
|---|---|
| Loss mask | ON |
| LR / warmup | 5e-5 → 5e-6, warmup 20 |
| **Epochs / steps** | **5 / 625** (user-insisted 5 epochs) |
| eval_interval / eval_iters | 25 / 20 |
| **early_stop_patience** | **1000 (OFF)** — run all 5 epochs; `best.pt` guards overfit |
| max_runtime_s | 28,800 |
| **Best masked val** | **2.8127 @ iter 575** (≈ 4.5 epochs) |
| iter-0 val | **4.6987** (highest of any run — hardest/most-diverse corpus) |

Full curve (`log.csv`, eval every 25):

| iter | train | val | | iter | train | val |
|---|---|---|---|---|---|---|
| 0 | 4.6587 | 4.6987 | | 325 | 2.6012 | 2.8389 |
| 25 | 3.3389 | 3.4098 | | 350 | 2.5396 | 2.8616 |
| 50 | 3.0987 | 3.1656 | | 375 | 2.5378 | 2.8479 |
| 75 | 2.9953 | 3.0648 | | 400 | 2.5394 | 2.8478 |
| 100 | 2.8807 | 3.0188 | | 425 | 2.5318 | 2.8160 |
| 125 | 2.8216 | 2.9650 | | 450 | 2.5053 | 2.8377 |
| 150 | 2.7930 | 2.9459 | | 475 | 2.4820 | 2.8462 |
| 175 | 2.7599 | 2.9183 | | 500 | 2.4880 | 2.8332 |
| 200 | 2.7175 | 2.9118 | | 525 | 2.4911 | 2.8135 |
| 225 | 2.6630 | 2.8869 | | 550 | 2.4752 | 2.8263 |
| 250 | 2.6512 | 2.8810 | | **575** | 2.4624 | **2.8127** (best) |
| 275 | 2.6036 | 2.8637 | | 600 | 2.4597 | 2.8180 |
| 300 | 2.5915 | 2.8667 | | 625 | 2.4488 | 2.8170 |

**The key lesson — "more epochs earned by more data."** On v1 (5.5M tok, unmasked) more steps
caused memorization by iter 100. Here, with **4.14M loss tokens and input-coupled relevance data**,
val **kept improving through ~iter 575 (≈4.5 epochs)** and only **flattened — not diverged —**
afterward (575→625: val 2.8127 → 2.8170, a +0.004 wobble; train still gently falling 2.46 → 2.45,
so the gap stays a tame ~0.37 and never blows open). **It did NOT overfit.** With enough data,
running 5 epochs was *productive*, exactly the opposite of v1's verdict. `best.pt` lands at **iter
575**, so the deployed model is the val-optimum regardless of the late flatten.

**Eval headline:** relevance **1.84** (beats v2's 1.82 — the relevance win), tone **1.71**, voice
**1.93**, coherence **0.99**, **bad-roast rate 3.9%** (vs v4's 24%). v4_3 keeps v4's cringe-fix and
tool/manner gains *and* recovers — slightly exceeds — v2's relevance. **Verdict: FINAL SFT
champion (rank 1).** This is the checkpoint DPO (`docs/08-dpo-alignment/`) starts from.

**Generalizable finding:** **relevance is data-addressable; factual recall is not.** Adding
input-coupled `mt_banter` fixed relevance with more epochs; the residual word-salad on
novel-factual prompts is the **100M parameter ceiling** and *no* amount of SFT data fixed it
across v2→v4_3.

---

## Full ranking, one line each

1. **base→v4_3** (val 2.8127) — relevance win (1.84 > v2), cringe fixed, tools land, badroast 3.9%; 5 epochs were productive because the data was large + input-coupled. **Final SFT.**
2. **base→v2** (val 2.7716) — first full-chad shippable, 0 leaks, healthy gap; ex-champion, beaten only on relevance breadth.
3. **base→v4** (val 2.8934) — cringe fixed + tools/manners, but distill dominance dropped relevance to 1.27 / badroast 24%.
4. **base→v4_2** (val 2.6460) — cutting distill 35k→8k lowered val but worsened everything (rel 1.09, erratic tools); the canonical "lower val, worse model."
5. **base→v3** (val 2.1153) — 7× scale + Hinglish blend diluted the persona; rel 1.61 / persona 1.31, lost a 70–32 blind pairwise to v2.
6. **v1** (val 3.7769) — learned only the chat skin, memorized by iter 100, wholesome-not-chad, Reddit leak. The disappointment that started the iteration loop.

(A/B arms v1→v2 (2.7786) and v1→v3 (2.0869) are not ranked — both confirm the **v1 SFT branch is a
dead end**: warm-starting from v1 never beat warm-starting from base on quality.)
