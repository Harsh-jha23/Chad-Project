# Training & the 100M razor's edge

Trainer: `train_dpo.py` (local smoke) → `kernels/kernel_dpo/v3gpt_dpo_kernel.py` (Kaggle).
The kernel is generated *from* `train_dpo.py` by `scripts/build_dpo_kernel.py`, which swaps
only the `__main__` entrypoint (`epochs=2.0, n_snapshots=6, out_dir=/kaggle/working/dpo_out`).
Pinned to an **NVIDIA T4** (`kernels/kernel_dpo/kernel-metadata.json`, slug `vermarjun/v3gpt-dpo`),
fed datasets `v3gpt-dpo-pairs` + `v3gpt-sftv4-3-model`.

---

## 1. The DPO objective

Both the **policy** and a **frozen reference** are initialized from the same SFT v4_3
checkpoint; the reference is `eval()` + `requires_grad_(False)`. Per pair the pairwise loss is

```
loss_dpo = -logsigmoid( beta * [ (logp_pol(chosen)  - logp_ref(chosen))
                                - (logp_pol(rejected) - logp_ref(rejected)) ] )
```

with the **implicit reward** = `logp_pol − logp_ref` and the **margin** `m` = chosen-reward −
rejected-reward. `acc = (m > 0)`, `rdiff = mean(m)`.

> **Implementation note (matters):** `_seq_logps` computes the **per-token MEAN log-prob over
> the completion tokens only** (length-normalized), **not the sum** — the prompt is masked.
> Length-normalization kills a length-hacking shortcut (`rejected` was ~3–4 words longer, so a
> *summed* score let the policy win the margin just by being short). The module docstring at
> the top of `train_dpo.py` still says "summed over COMPLETION tokens only" — that line is
> **stale**; the code and its inline comments are explicit about per-token mean.

## 2. The 100M razor's edge — pure DPO has no stable operating point

On a 100M model, *pure* DPO failed at both ends of the β/lr dial:

| recipe                         | result                                                       |
|--------------------------------|--------------------------------------------------------------|
| **β=0.1, lr=5e-6, 1 epoch** (textbook defaults) | **CATASTROPHIC COLLAPSE.** reward-margin exploded +6→+13→+19, loss→0, acc→1.0; generations became pure gibberish (`<cal<<<<<<`). The tiny model wins the chosen−rejected gap by **degenerate token-spam**, not by learning preferences. |
| **β=0.5, lr=1e-6**             | **COHERENT BUT INERT.** margin ~1.1, persona barely moved (rel 1.84→1.79, tone 1.71→1.61), bad-roast *rose* to ~8% and landed on **sad** users. The policy stays glued to the reference. |

There is no middle β that is both coherent and actually moves the persona — that's the razor.

## 3. The fix — RPO (DPO + NLL-on-chosen)

The working recipe adds a **per-token NLL-on-chosen** term:

```
loss = loss_dpo  +  lambda_nll * NLL(chosen)
```

where `NLL(chosen) = mean(-logp_pol(chosen))` (already per-token mean). This term does two
jobs at once:

1. **Blocks the gibberish collapse** — gibberish has terrible NLL, so the NLL anchor makes the
   degenerate token-spam solution expensive. It keeps the policy *producing coherent chosen text*.
2. **SFT-installs the savage chosen one-liners** — NLL-on-chosen *is* SFT, and **SFT is the one
   thing that reliably works on 100M.** This supplies the "force" that pure DPO lacked: it
   directly teaches the clapbacks instead of only re-ranking.

So RPO is "DPO push away from rejected + SFT pull toward chosen," and the SFT pull is what
makes it stable on a small model.

### Full shipped recipe (`DPOConfig`)

| knob          | value  | why                                                                 |
|---------------|--------|---------------------------------------------------------------------|
| `beta`        | 0.1    | contrast strength; SAFE *because* λ_nll anchors coherence            |
| `lambda_nll`  | 0.5    | the NLL anchor / SFT-install term                                   |
| `label_smooth`| 0.1    | **cDPO** — caps per-pair gradient → robust to noisy generated pairs |
| `lr`          | 2e-6   | conservative; with a real NLL gradient, 5e-6/epoch over-rotates 100M |
| `drop_calc`   | True   | calc is a different (arithmetic) objective → excluded from persona DPO|
| `strip_gif`   | True   | removes `<gif>…</gif>` → kills the gif confound (chosen 88% vs rej 23%)|
| `grad_accum`  | 2      | eff batch 32 → lower-variance margin gradient                       |
| `grad_clip`   | 0.5    | insurance against the collapse-spike gradients                      |
| `warmup_frac` | 0.10   | longer ramp — the first steps are where collapse ignites            |
| `batch_size`  | 16     |                                                                     |

### The coherence guard (the actual safety mechanism)

DPO reward/acc/rdiff are **useless as a stopping signal** — preference-acc saturates to 1.0
within ~5 steps. The real watched signal is **`val_nll`** (≈ the SFT loss; ~3.80 at init):

- **Snapshot only while coherent:** save `dpo_it{N}.pt` only while `val_nll < 1.15 × start`.
- **Hard-stop:** if `val_nll > 1.30 × start`, training halts (this is the guard against the +19
  collapse).
- Checkpoints are saved as **fp16** (~225 MB each) so all snapshots survive
  `kaggle kernels output` downloads.

## 4. The RPO run — a healthy curve

Output `runs/dpo/dpo_last_try/dpo_out/`, log `dpo_log.csv` (β0.1, λ_nll0.5, lr2e-6, cDPO ls0.1,
drop_calc, strip_gif, grad_accum2, 2 epochs, 6 coherence-gated snapshots). The curve is
**monotonically healthy** — `val_nll` goes **down** (the NLL anchor makes the run SFT-like),
never tripping the guard:

| iter | val_acc | val_rdiff | val_nll |
|------|---------|-----------|---------|
| 0    | 0.000   | 0.00      | 3.804   |
| 225  | 0.984   | +0.98     | 3.133   |
| 450  | 0.992   | +1.44     | 2.898   |
| 675  | 0.998   | +1.65     | 2.792   |
| 900  | 0.996   | +1.79     | 2.741   |
| 1125 | 0.998   | +1.86     | 2.718   |
| 1350 | 0.998   | +1.88     | 2.707   |
| 1375 | 0.998   | +1.89     | 2.705   |

Snapshots on disk: `dpo_it225/450/675/900/1125/1350.pt` + `ckpt.pt` (final). So:
**val_nll 3.80 → 2.71 (monotonic down), val_rdiff 0 → 1.88, val_acc 0.998** — exactly the
"healthy" profile. (Because rdiff/acc saturate, the *sweet-spot* checkpoint is chosen later by
generation judge + A/B, never from this table.)

## 5. The opener-tic — DPO mode-amplification

The RPO model's one real wart is a **"haan bro / arre bhai" opening tic**: it opens **38% of
replies** that way (already ~30% by it450). This is classic **DPO mode-amplification** — the
`chosen` set itself had ~13% such openers, and DPO *amplified* that mode to 38%. The per-reply
judge **misses it entirely** because each reply, read in isolation, is fine; the tic only shows
up when you read the *distribution* across many replies. (The β0.5 model has no such tic: 2%,
because it barely moved off the reference.)

## 6. DPO-on-100M lessons (the durable findings)

- **No stable pure-DPO operating point.** Use high-β + tiny-lr + early-stop at a small reward
  gap, **or** the RPO/NLL anchor. The anchor is what made our run stable.
- **Preference-acc is not a selector.** It saturates to 1.0 in ~5 steps. Watch generation
  **fluency** (`val_nll`) and pick the checkpoint by a **generation judge**, never by
  reward/acc/rdiff and never the final ckpt blindly.
- **Gains are cleanup/tone/leak-suppression, not capability.** The 100M ceiling is unchanged.
- **The "funny" step-change is absent** — DPO can't create skills, can't fix the recall failure.
