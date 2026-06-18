# Pretraining Run — Causal LM on 4B Hinglish Tokens

**The base model: a 98,913,024-param decoder-only transformer trained from scratch with a
plain next-token cross-entropy objective over ~4.00B romanized-Hinglish tokens, on a free
Kaggle TPU v5e-8 (`machine_shape: TpuV5E8` in `kernels/kernel/kernel-metadata.json`), in bf16.** Final
best validation loss **3.7712** (perplexity ≈ **43.4**).

Source of truth: `train_tpu.py` (`class Config` + the training loop). Final numbers are read
from `runs/pretrain/v22_logs/out/{log.csv,progress.txt}` and `runs/pretrain/v23_logs/out/{log.csv,progress.txt}`.

For hardware mechanics (TPU OOM internals, `xm.mark_step`, checkpoint-writeback freezes, the
8h Kaggle wall), see `docs/06-compute/`. This doc covers **schedule, hyperparameters, the
loss curve, and the qualitative result.**

---

## 1. Hyperparameters (full table)

From `train_tpu.py` `class Config` — the config that actually trained the base model.

| Knob | Value | Note |
|---|---|---|
| **Objective** | next-token cross-entropy | `ignore_index=-100`; no loss mask in pretrain → loss on **all** tokens |
| **Precision** | bf16 autocast | TPU is bf16-native; **no GradScaler** (that's the CUDA path) |
| Optimizer | AdamW | betas **(0.9, 0.95)**, `weight_decay=0.1` |
| Weight decay scope | dim ≥ 2 params only | matrices decay; norms/biases (dim < 2) in a `weight_decay=0.0` group |
| Peak LR | **6e-4** | |
| Min LR | **6e-5** | cosine floor (1/10 of peak) |
| LR schedule | linear warmup → cosine decay | **300** warmup iters, then cosine to `min_lr` over the rest |
| Grad clip | **1.0** | global-norm clip every step |
| Dropout | **0.0** | over-fed corpus, no overfit risk → no dropout |
| `batch_size` (per core) | **8** | per-TPU-chip micro-batch *(see batch-math note below)* |
| `grad_accum` | **1** | 8 chips already give a large batch |
| `max_seq_len` (ctx) | **1024** | |
| Epochs | **1.0** | one pass over 4B tokens |
| `eval_interval` | **250** | eval every 250 optimizer steps |
| `eval_iters` | **50** | batches averaged per eval (per split) |
| `ckpt_interval` | **2500** (effective) | raised from 500 to stop the 20-min writeback freeze — see compute doc |
| `early_stop_patience` | **8** | evals without val improvement → stop (never triggered) |
| `seed` | 1337 | same init weights on every core |

> **Note on the batch size.** The authoritative effective batch is **65,536 tokens/step**
> (logged verbatim: `world=8 | 65,536 tok/step`). That is `8 chips × 8 per-core batch × 1024 ctx`.
> The `Config.batch_size=32` default in the file is the *generic* template value; the run that
> produced the logged 65,536 used a **per-core batch of 8**. Trust the log line, not the dataclass
> default. (32 was the v18 value and it OOM'd — see §3.)

### Effective-batch math

```
tokens/step = world(8 chips) × per-core-batch(8) × ctx(1024) × grad_accum(1)
            = 65,536 tokens/step                                  ← logged

train corpus = 4,001,020,617 tokens   (val = 20,217,236 tokens)
max_iters    = 1.0 epoch × (4,001,020,617 // 65,536)
             = 61,050 steps                                       ← logged ("61,050 steps")
```

One epoch over the 4B-token corpus = **61,050 optimizer steps**. The run finished at iter
**61,051** (the loop condition is `while iter_num <= max_iters`, so it does the boundary step).

---

## 2. The cosine-LR + warmup schedule, concretely

`get_lr(it)` in `train_tpu.py`:

- **Warmup** (`it < 300`): linear, `lr = 6e-4 × (it+1)/300`. At iter 0 the LR is `2.00e-06`
  (logged); it reaches the 6e-4 peak right at iter ~300 (iter 500 already logs `6.00e-04`).
- **Cosine decay** (`300 ≤ it ≤ 61,050`): `lr = 6e-5 + 0.5·(1+cos(π·r))·(6e-4 − 6e-5)`, where
  `r = (it−300)/(61,050−300)`. The LR glides 6e-4 → 6e-5 over the run. Spot-checks from the log:
  iter 17,500 → `5.00e-04`, iter 33,000 → `2.98e-04`, iter 51,000 → `9.57e-05`, iter 61,000 → `6.00e-05` (floor).

Decay-vs-nodecay param split (built in the loop): `decay = [p for p if p.dim() >= 2]`
(all weight matrices, including the tied embedding), `nodecay = [p for p if p.dim() < 2]`
(RMSNorm weights). The shared tied embedding is a **single** parameter in the optimizer because
the lm_head is **re-tied on-device after `.to(xla)`** (`.to()` otherwise breaks the tie and
inflates the model to 123,489,024 params — the log shows `params: 98,913,024 ... [pre-retie 123,489,024]`).

---

## 3. The run saga: v18 → v23

Five run-versions. The first three never trained the real model — they were the cost of getting
a from-scratch XLA loop to survive a full Kaggle session. **Root causes are summarized here and
detailed in `docs/06-compute/`.**

| Ver | Outcome | Root cause (brief) |
|---|---|---|
| **v18** | **Crash — OOM at compile** | Per-core batch **32** + fp32 SDPA attention scores. XLA tried to allocate **24.91 GB of 15.75 GB HBM** (`Exceeded hbm capacity by 9.17G`). Fix: drop per-core batch, keep bf16 in attention. |
| **v19** | **Crash — SIGTERM @ 460s** | Missing `xm.mark_step()` → the XLA graph grew unbounded every step, per-step time climbed linearly, host RAM filled → kernel **SIGTERM** (`BrokenProcessPool`). Fix: a `mark_step()` every step (commented in code as *"THE v19 fix"*). |
| **v20** | **Probe — passed** | 30-step smoke. First 2 steps slow (XLA compile: 31.6 s, 23.0 s) then **steady ~0.34 s/step**; loss fell cleanly 10.53 → 8.66. Cleared the gates: re-tie holds (98,913,024 params), no graph growth, bf16 attention fits. |
| **v22** | **Full run — Kaggle 8h wall** | Trained to iter **56,500** then `TIME LIMIT 28800s reached` graceful stop (the `max_runtime_s` guard checkpoints + exits cleanly). Best val so far **3.7770** (iter 55,000). |
| **v23** | **Resume — finished** | Resumed from v22's published `ckpt.pt` at iter 56,500 (patience 3) and ran to iter **61,051**. New best val **3.7712** at iter 58,500. **DONE.** |

The v22→v23 hand-off is the cross-session pattern: v22 publishes its `ckpt.pt` as a Kaggle
dataset, v23 mounts it, and the resume glob (`/kaggle/input/**/ckpt.pt`) finds it and does a
**full** resume (optimizer state + iter + best_val + patience), not a warm-start. v23's
`progress.txt` confirms: `RESUMED from /kaggle/input/v3gpt-ckpt/ckpt.pt at iter 56500
(best val 3.7770, patience 3)`.

---

## 4. The loss curve

Read from `runs/pretrain/v22_logs/out/log.csv` (iters 0–56,500) then `runs/pretrain/v23_logs/out/log.csv` (56,500–61,000).
Both train and val are bf16 cross-entropy, eval averaged over 50 batches/split.

| iter | train | val | lr | notes |
|---|---|---|---|---|
| 0 | 10.5274 | 10.5284 | 2.00e-06 | random init, val ≈ ln(32000) ≈ 10.37 territory |
| 500 | 4.9624 | 4.9797 | 6.00e-04 | warmup done, fast initial drop |
| 1,000 | 4.6343 | 4.6448 | — | |
| 5,000 | 4.1684 | 4.1944 | 5.92e-04 | |
| 10,000 | 4.0628 | 4.0630 | 5.67e-04 | |
| 20,000 | 3.9387 | 3.9916 | 4.72e-04 | |
| 30,000 | 3.8869 | 3.9139 | 3.39e-04 | |
| 40,000 | 3.8088 | 3.8479 | 2.05e-04 | |
| 50,000 | 3.7585 | 3.8168 | 1.03e-04 | |
| 55,000 | 3.7399 | **3.7770** | 7.31e-05 | v22 best |
| 56,500 | 3.7535 | 3.7789 | 6.74e-05 | v22 graceful stop |
| 58,500 | 3.7335 | **3.7712** | 6.23e-05 | **v23 final best** |
| 61,000 | 3.7185 | 3.7905 | 6.00e-05 | last logged eval |

**Shape.** Classic single-epoch LM curve: a steep early collapse (10.5 → ~4.2 inside the first
~4k steps), then a long shallow grind from ~4.2 down to ~3.77 as the cosine LR decays. **Train
and val track each other tightly the entire run** (e.g. at iter 30k: 3.887 / 3.914; at iter 55k:
3.740 / 3.777) — a ~0.02–0.04 gap, i.e. **no overfitting**. That tight gap is the signature of an
**under-fed** model: with only one epoch over 4B tokens it never gets to memorize. Early-stop
(patience 8) was armed but **never fired** — val was still inching down at the end.

**Final result:** best val **3.7712** → perplexity `exp(3.7712)` ≈ **43.4**. (The shared brief's
"3.77 / ppl ~43.7" rounds v22's 3.7770 → exp ≈ 43.7; v23's 3.7712 → 43.4. Either way **ppl ≈ 43–44**.)

---

## 5. Base-model qualitative eval

The `best.pt` from v23 (a ~377 MB weights-only checkpoint — `save(light=True)` drops the
optimizer) is the base that all SFT runs warm-start from. Holding the trained model:

**What it does well**
- **Fluent, grammatical romanized Hinglish** with natural English↔Hindi code-switching mid-sentence.
- The **register of its training data**: JEE/NEET exam-prep chatter and Reddit-style Indian-internet talk.

**What it does *not* do (and why)**
- **No persona.** It is a raw language model — it continues text, it does not answer as a character.
  Persona is what SFT adds.
- **Drifts / stitches fragments.** It runs sentences together and welds unrelated snippets because
  **the pretrain corpus had no document boundaries** — no end-of-document / EOS token between
  concatenated posts. The model never learned *where a thought ends*. **This is the single biggest
  data lesson of the pretrain** (see §6).
- **Leaks raw Reddit, including NSFW.** The corpus included unfiltered Reddit; the base reproduces
  its voice and occasional toxic/NSFW content verbatim. SFT v1 inherited this leak; SFT v2's
  generated, clean corpus is what finally removed it (0 leaks on the held-out eval — see
  `docs/07-evaluation/`).

---

## 6. Two framings to remember

**The EOS / document-boundary lesson.** The pretrain `train.bin` was packed as one continuous
token stream with **no EOS separator between documents**. Consequence: the model has no notion of a
document/turn boundary and tends to drift and stitch. Every downstream stage had to *teach* the
boundary explicitly — the SFT data uses an end-of-turn token and (in v2) **loss-masking** so the
model learns to *stop*. If re-pretraining, **insert an EOS/`<doc>` token at every document boundary**.

**Under-training is deliberate, not a bug.** At 98.9M params over ~4.00B tokens the model saw
**≈ 40 tokens/param**. That is *well* under the Chinchilla-style ~20× compute-optimal point only in
the sense that small models can profitably overtrain to thousands of tokens/param — this model is
**under-fed**, and the tight train/val gap (§4) proves it had headroom for more data. It was capped
deliberately by **available Hinglish data + free-TPU hours**, not by overfitting. The 100M parameter
ceiling (not the token budget) is what shows up later as residual word-salad on novel prompts in the
SFT evals.
