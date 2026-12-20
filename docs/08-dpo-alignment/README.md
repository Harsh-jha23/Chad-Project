# 08 — DPO Alignment (the final cleanup stage)

This chapter documents the entire preference-optimization / DPO chapter of **chad**
(~99M-param Hinglish roast bot), built and run **after SFT v4_3**. It is the last
training stage before shipping the browser model.

> **One-line summary.** Pure DPO has *no stable operating point on a 100M model*;
> the run that shipped is an **RPO** (DPO + NLL-on-chosen) recipe whose decisive win
> was **leak-suppression** (offensive-English-under-provocation 13/103 → 1–2/103) plus
> a real tone lift, with **zero new capability**.

---

## 1. Why DPO was the *final* stage, and what it was for

By SFT v4_3 the relevance problem was fixed; what remained were *residual,
distributional* problems that more SFT did not reliably remove:

| Residual problem (post-v4_3)        | What DPO was asked to do                          |
|-------------------------------------|---------------------------------------------------|
| identity-cringe ("creator made me") | cool deflect, never name a maker                  |
| offensive-English leaks under provocation | suppress them entirely                       |
| tone misses (caving when provoked)  | sharpen savage-when-provoked clapbacks            |
| roasting *sad* users                | stay warm to genuine sadness                      |
| communal bait                       | deflect, never push hate                          |

DPO is the right tool for this class of fix: it operates on *pairs* (a better and a
worse reply to the **same** prompt), so it re-weights mass *inside* the model's
existing distribution instead of teaching new skills. The explicit non-goal was
capability — the 100M ceiling is fixed; **DPO cannot create skills** (it does not
fix the recall failure, and the hoped-for "funny" step-change never appeared).

## 2. The pipeline

```
SFT v4_3 (runs/sft/sft_v4_final/best (1).pt)
   │
   │  on-policy candidate sampling (chad samples its own replies)
   ▼
dpo/prompts.jsonl  (20,025 prompts)  ──► dpo/generate_dpo.py  (sharded, gpt-5.4-mini writer/judge)
   │
   ▼
dpo/pairs/dpo_pairs.jsonl  (14,805 {prompt, chosen, rejected} pairs)
   │
   │  RPO trainer (kernels/kernel_dpo/v3gpt_dpo_kernel.py on Kaggle T4)
   │  frozen reference + policy both init from v4_3
   ▼
runs/dpo/dpo_last_try/dpo_out/  (snapshots it225 … it1375 + ckpt.pt)
   │
   │  pick the sweet spot by a GENERATION judge + 103-prompt A/B (never by reward/acc)
   ▼
SHIP  (browser model "chad-dpo", default in the web app)
```

- **Preference data** → [`preference-data.md`](preference-data.md)
- **Training + the 100M razor's edge** → [`training-and-the-100m-razor.md`](training-and-the-100m-razor.md)
- **Results + ship decision** → [`results-and-ship-decision.md`](results-and-ship-decision.md)

## 3. Headline outcome

Per-reply judge (100-prompt battery, rubric: rel/tone/voice on 0–2, coh/badroast on 0–1):

| model                         | rel  | tone | voice | coh  | badroast | opener-tic |
|-------------------------------|------|------|-------|------|----------|------------|
| v4_3 SFT (baseline)           | 1.84 | 1.71 | 1.93  | 0.99 | 3.9%     | 2%         |
| **RPO final ckpt** (shipped family) | **1.86** | **1.83** | **1.97** | 0.97 | **2.0%** | 38%   |
| β0.5 alternative (dpo_final)  | 1.79 | 1.61 | 1.93  | 0.99 | 7.8%     | 2%         |

The big movement is **tone (1.71 → 1.83)** and **bad-roast-on-sad-users (3.9% → 2.0%)**.
The side-by-side A/B (next file) shows the *real* prize: leak-suppression of off-topic /
offensive English when provoked. The cost was a stylistic wart — a **"haan bro / arre bhai"
opener tic on 38% of replies** (a DPO mode-amplification, see training doc).

## 4. THE FINAL SHIPPED CHECKPOINT (reconciliation)

There are two DPO narratives in the tree. The reconciliation:

| narrative              | what it is                                       | verdict |
|------------------------|--------------------------------------------------|---------|
| **RPO** `runs/dpo/dpo_last_try/`| β0.1 + λ_nll0.5 + cDPO; the *fix* that works     | **SHIPPED** |
| **β0.5** `runs/dpo/dpo_final/`  | pure DPO β0.5 lr1e-6, early-stop @ rdiff 3.88     | superseded alternative |

**The shipped model is the RPO model, served as `chad-dpo` (the web-app default, label
"DPO · ckpt (current)").** The RPO run produced coherent snapshots across the trajectory;
the **it450 snapshot is the per-reply sweet spot** (the A/B says "ship `dpo_it450.pt`")
because late snapshots over-rotate (hostile → friendly). The web app exposes **both**
`chad-dpo` (the RPO ckpt) and `chad-dpo450` (the it450 sweet spot), with `chad-dpo` as the
shipped default.

The β0.5 `runs/dpo/dpo_final/best.pt` (rdiff 3.88) was a genuine Pareto-improvement over v4_3
(it killed the identity-cringe and one communal-off reply) but is **inferior to RPO**
on tone (1.61 vs 1.83) and bad-roast (7.8% vs 2.0%), so it was not shipped.

> Caveat on the anchor: project memory described `train_dpo.py` as the "β0.5 path" and
> the kernel as the "RPO path." In the tree as it stands, **both `train_dpo.py` and
> `kernels/kernel_dpo/v3gpt_dpo_kernel.py` are the *same* RPO trainer** (the kernel is built from
> `train_dpo.py` by `scripts/build_dpo_kernel.py`, swapping only the `__main__` to
> `epochs=2.0, n_snapshots=6`). The β0.5 run was an *earlier* configuration of the same
> trainer whose output (`runs/dpo/dpo_final/`) survives; its exact trainer source is **not found**
> in the current `train_dpo.py`.
