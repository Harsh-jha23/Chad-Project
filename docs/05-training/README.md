# v3GPT — Training Runs Overview

This document is the **end-to-end map of every training run** that produced v3GPT, from the
4B-token pretrain through **six SFT data generations** ending on the v4_3 final SFT champion. It is
the index; the two companion docs go deep:

- [`pretraining-run.md`](./pretraining-run.md) — the causal-LM pretrain (v18→v23 saga, hyperparams, loss curve, final val **3.7712** / ppl ~43.4).
- [`sft-runs.md`](./sft-runs.md) — every SFT run with exact numbers (v1, base→v2, v1→v2 A/B, base→v3 + v1→v3 A/B, v4, v4_2, **v4_3 = final**).

Scope note: this folder owns **schedule, hyperparameters, loss curves, and results (verdicts +
ranking)**. Hardware mechanics (TPU OOM internals, `mark_step`, checkpoint-writeback freezes) live
in `docs/06-compute/`; the *contents* of each SFT dataset live in
`docs/04-sft-data-and-distillation/`; the held-out generation eval (rubric scores) lives in
`docs/07-evaluation/`; **DPO alignment is `docs/08-dpo-alignment/`** (this doc stops at the SFT
checkpoint DPO starts from). This doc references those; it does not re-derive them.

---

## The arc, in one breath

> **Pretrain** gave a model that writes fluent grammatical Hinglish but has **no persona** and
> leaks raw Reddit. **SFT v1** (no mask, scraped pairs) learned only the chat *format* — came out
> **wholesome, not chad**, memorized by iter 100. Dissatisfaction drove **five more data
> regenerations**. **base→v2** (loss-masked generated chad) was the first real win (val **2.77**,
> 0 leaks, full chad) and an **A/B proved the v1 branch is a dead end**. **v3** scaled the corpus
> 7× with blended Hinglish and **regressed** (diluted the persona). **v4** added a tools/manners
> distill — **fixed the cringe but tanked relevance** (distill dominance). **v4_2** cut distill
> 35k→8k and **backfired on every axis** (lower val, worse model). **v4_3** kept the distill, added
> **input-coupled `mt_banter`** for relevance, and ran **5 epochs** on 4.14M tokens — val improved
> through ~4.5 epochs without overfitting → the **relevance win** (rel 1.84 > v2) and the **final
> SFT model**.

The network never changed (**98,913,024 params throughout**). Every step is *dissatisfaction →
regenerate the data → re-measure on the held-out eval* — never an architecture change.

---

## The full ladder — master table

| Stage | Init from | Data (train tok) | Masked? | Epochs / steps | Best val @ iter | Eval headline | Verdict / rank |
|---|---|---|---|---|---|---|---|
| **Pretrain** (v22+v23) | scratch | 4.00B Hinglish | no (all tokens) | 1.0 / 61,051 | **3.7712** @58.5k | fluent base, no persona, leaks Reddit | ships as SFT init |
| **SFT v1** | base | 5.53M (132,717 pairs) | **no** | 3 / 504 | 3.7769 @450 | wholesome, memorizes iter 100 | reject — rank 6 |
| **SFT base→v2** | **base** | 3.43M generated chad | yes | ~3 / 312 | **2.7716** @275 | full chad, 0 leaks, rel 1.82 | ex-champion — **rank 2** |
| **SFT v1→v2** (A/B) | v1-SFT | 3.43M (same) | yes | ~3 / 312 | 2.7786 @275 | tie → v1 branch dead | — |
| **SFT base→v3** | base | 24.3M (roast + Hinglish blend) | yes | 3 / 2,226 | 2.1153 @2100 | rel 1.61 / persona 1.31, loses 70–32 to v2 | regression — rank 5 |
| **SFT v1→v3** (A/B) | v1-SFT | 24.3M (same) | yes | 3 / 2,226 | 2.0869 @1900 | lower val ≠ better; v3 line dead | — |
| **SFT base→v4** | base | 1.75M (distill 35k+convo+calc) | yes | 3 / 159 | 2.8934 @140 | cringe FIXED, tools land, but rel 1.27 / badroast 24% | mixed — rank 3 |
| **SFT base→v4_2** | base | 0.91M (distill cut to 8k) | yes | 3 / 81 | 2.6460 @70 | lower val, **worse** (rel 1.09, erratic tools) | backfired — rank 4 |
| **SFT base→v4_3** | base | 4.14M (distill+convo+calc+mt_banter) | yes | **5 / 625** | **2.8127** @575 | rel 1.84 (beats v2), badroast 3.9% | **FINAL SFT — rank 1** |
| **DPO** | v4_3 | preference pairs | — | see `docs/08` | see `docs/08` | aligns v4_3 → final model | see `docs/08-dpo-alignment/` |

**Two things never to misread:**

1. **Pretrain val (3.77) and SFT val (2.1–2.9) are not comparable** — SFT val is over a narrower
   chat distribution and (v2+) **only on response tokens** (loss-masked). Lower ≠ better LM.
2. **Lower SFT val ≠ better model.** v4_2 (2.646) and v3 (2.115) have the *lowest* SFT val numbers
   and are two of the *worst* models — a lower number across different corpora means an *easier
   distribution*, not a better persona. Cross-corpus quality comes from the **held-out eval**
   (`docs/07-evaluation/`), and that is what the ranking below uses.

**Final ranking (by eval):** **v4_3 > base→v2 > v4 > v4_2 > v3 > v1.**

---

## Why each step happened (the dissatisfaction thread)

1. **Pretrain (v18→v23).** Build a Hinglish base from 4B romanized tokens on a free Kaggle TPU
   v5e-8. Five run-versions: the first three crashed (OOM, host-OOM SIGTERM), v22 hit Kaggle's 8h
   wall, v23 resumed it to iter 61,051. Result: a fluent code-switcher with **no persona, no
   document boundaries, and Reddit NSFW bleed-through**. *→ proved we have a base, exposed the data
   lessons.*

2. **SFT v1.** Fast first pass: dump 132k scraped pairs in the chat template, **no loss mask**,
   3 epochs. Learned the format in ~100 steps (val 5.01 → 3.84) then memorized while train fell.
   Output was in-persona but **self-deprecating, not savage chad**. *→ proved SFT buys format +
   persona, not perplexity; small + unmasked = memorization.*

3. **SFT v2 (+ A/B).** Throw out scraped data, **generate** a clean masked chad corpus. Masked val
   crashed to **2.77** with a healthy 0.12–0.15 gap; eval confirmed both v1 failures (irrelevance,
   Reddit-voice) were fixed → **first shippable bot**. The **base→v2 vs v1→v2 A/B** was a tie with
   base→v2 ahead. *→ proved masking + generated data work, and the v1 SFT branch is a dead end.*

4. **SFT v3.** v2 still drifted to word-salad on novel prompts (the 100M ceiling). v3 scaled the
   corpus 7× (24.3M tok) with a diversity-selected 1M-Hinglish blend. **Regressed** — rel 1.61 /
   persona 1.31, lost 70–32 to v2. *→ proved scale alone dilutes the persona; lower val ≠ better.*

5. **SFT v4.** New direction: a **tools + manners distill** (35k) plus calc data. **Fixed the
   cringe/cliché-roast problem** and added tool use — but the distill **dominated**, dropping
   relevance to 1.27 and pushing badroast to 24%. *→ proved distill helps behaviour but at a
   relevance cost when it dominates the blend.*

6. **SFT v4_2.** Hypothesis: cut distill 35k→8k to recover relevance. **Backfired** — val fell to
   2.646 (easier, smaller corpus) but the model got worse on every axis (rel 1.09, erratic tools).
   *→ proved you can't fix relevance by subtraction; the canonical "lower val, worse model."*

7. **SFT v4_3 — the final SFT.** Keep the full distill, but add the missing signal: **15k
   input-coupled `mt_banter`** multi-turn convos that force the response to engage the user's turn.
   91,313 convos / 4.14M tok, **5 epochs, early-stop OFF** (user-insisted). Crucially it **did not
   overfit** — val improved through ~iter 575 (≈4.5 epochs) then flattened (not diverged). Result:
   **relevance 1.84 (beats v2), badroast 3.9%**, cringe-fix and tools retained. **Rank 1, the final
   SFT champion.**

**The v4_3 lesson — "more epochs are earned by more data."** v1 memorized by iter 100 on 5.5M
unmasked tokens; v4_3 ran 5 epochs on 4.14M *masked, input-coupled* tokens and kept improving. On
*small* data more epochs overfit; with *enough* data plus **relevance-bearing (input-coupled) data**,
more epochs are productive. And the deeper finding: **relevance is data-addressable; factual recall
is not** — `mt_banter` fixed relevance, but the residual novel-factual word-salad is the 100M
parameter ceiling and survived every SFT generation.

---

## Run-version & checkpoint cheat-sheet

| Name | Where | Best ckpt @ iter | Best val | Notes |
|---|---|---|---|---|
| v18 | `runs/pretrain/v18_logs/` | — (crashed) | — | OOM: 24.91 GB of 15.75 GB HBM (batch 32, fp32 SDPA scores) |
| v19 | `runs/pretrain/v19_logs/` | — (crashed) | — | SIGTERM @ 460s (missing `mark_step`) |
| v20 | `runs/pretrain/v20_logs/` | — (probe) | — | 30-step smoke, passed all gates, ~0.34 s/step |
| v22 | `runs/pretrain/v22_logs/out/` | iter 55,000 | 3.7770 | Full run; Kaggle 8h graceful stop @ iter 56,500 |
| v23 | `runs/pretrain/v23_logs/out/` | iter 58,500 | **3.7712** | Resumed v22; finished @ iter 61,051 — **base ships** |
| SFT v1 | `runs/sft/sft_v1_logs/out/` | iter 450 | 3.7769 | TPU, no mask |
| SFT base→v2 | `runs/sft/sft_base_to_v2_logs/out/` | iter 275 | **2.7716** | ex-champion |
| SFT v1→v2 | `runs/sft/sft_v1_to_v2_logs/out/` | iter 275 | 2.7786 | A/B loser |
| SFT base→v3 | `runs/sft/sft_base_to_v3_logs/out/` | iter 2100 | 2.1153 | regressed |
| SFT v1→v3 | `runs/sft/sft_v1_to_v3_logs/out/` | iter 1900 | 2.0869 | A/B arm (v3 line dead) |
| SFT base→v4 | `runs/sft/sft_base_to_v4_logs/out/` | iter 140 | 2.8934 | cringe fixed, rel down |
| SFT base→v4_2 | `runs/sft/sft_base_to_v4_2_logs/out/` + `runs/sft/sft_v4_2_logs/` | iter 70 | 2.6460 | backfired |
| **SFT base→v4_3** | `runs/sft/sft_v4_final/out/best.pt` (dup `best (1).pt`) | **iter 575** | **2.8127** | **FINAL SFT** → DPO init |

All numbers above are read from each run's `out/log.csv` / `log.csv`, `progress.txt`, and the
matching `data/processed/<v>/meta.json`.
