# 04 — SFT Data & Distillation

> Scope of this folder: the **DATA** for supervised fine-tuning — how it was sourced, generated, structured, masked, and packed, across **all** SFT versions **v1 → v4_3** (v4_3 = the FINAL SFT pack). Training mechanics, hyperparameters, and eval numbers live elsewhere (training doc). DPO pairs are doc **08**. Tool (calc/gif) mechanics are doc **09** — referenced here, not duplicated.

| Doc | Covers |
|-----|--------|
| `README.md` (this) | Why SFT (base failures) → the distillation insight (instruction-backtranslation of real Reddit humor + generated convo/manners) → the persona pivot (savage cocky-bhai → chill Gen-Z) → **master table of all SFT data versions v1→v4_3**. |
| `generation-pipeline.md` | The full data-generation machinery: backtranslation distill, the 50-category convo taxonomy + CONSTITUTION persona, the multi-turn restyle path, the gpt-5.x codex-proxy engine + non-thinking + angles diversity, gif tags, and `build_sft_v4.py` packing/masking/safety-nets. |
| `sft-data-versions.md` | Deep version-by-version DATA comparison with exact counts and the lesson each taught, loss-masking rationale, and the 172±-line shipped-as-is identity-cringe note. |

> **Accuracy note.** Every count below was re-verified against the actual files on **2026-06-24**. Where a file contradicts the older project memory, the **file value is used** and the discrepancy is flagged inline (⚠). Anything not present in a file is marked *not found*.

---

## 1. The problem: what the base model could and couldn't do

The base model is a **~99M-param decoder-only transformer** (32k BPE vocab, `d_model` 768, 12 layers, 12 query / 3 KV heads GQA, 1024 ctx, weight-tied; RoPE + SwiGLU + RMSNorm) pretrained on **~4B romanized-Hinglish tokens** (Kaggle free TPU), reaching base val loss **≈3.77**. It writes **fluent, idiomatic Hinglish** but was pretrained on raw Reddit comments **concatenated with no document/turn boundary** (no EOS between comments). That produced the structural failures SFT must fix:

1. **No turn boundary → irrelevance and drift.** No `<|endoftext|>` between comments at pretrain → the model never learned input→relevant-output mapping, and has no learned stop signal, so generation **drifts** off-topic into gibberish.
2. **Generic Reddit-commenter voice + NSFW leakage.** Sounds like an average wholesome/hedged Reddit commenter, leaks raw NSFW from the dumps, no consistent identity.

**SFT's mandate:** teach (a) multi-turn structure, (b) response relevance, (c) clean turn boundaries (emit the assistant turn, then **stop** at `<|endoftext|>`), and (d) install the **"chad" persona**.

---

## 2. The distillation insight (the core technique)

Professionally framed, the corpus is built with two complementary techniques:

### 2a. Instruction backtranslation + sequence-level knowledge distillation ("distill")
A 100M model **cannot generate genuinely funny lines** — that quality ceiling is real. So the funny **answers are not generated at all**: they are **real, upvoted Reddit comments** (`upvotes > 50`). An LLM then writes a short, first-person **query** for each comment so the comment reads as a 1:1 chat reply — i.e. the *instruction is back-translated from the answer*. This injects **real human humor** the student could never invent, while the LLM only does the easy job (write a plausible setup), never the hard job (be funny).

- Source comments: `data/distill/{gpt,deepseek}/subset.jsonl` = **18,676 each** (37,352 total), the `upvotes>50` Reddit pool after hygiene filters.
- Output: `data/distill/{gpt,deepseek}/distilled.jsonl` = **18,676 records each** (one per input comment). The LLM returns up to 3 candidate queries per comment; the packer keeps **one query per record** (random pick) for **maximum answer/humor diversity**.
- Usable kept answers: gpt **17,243** / deepseek **18,220** → **35,463 single-turn answers**, **35,392 after dedup** in the final pack.

### 2b. Generated convo/manners (the DEFAULT voice)
Distill teaches *humor*; it does not teach *manners*, *match-energy*, or *deflection*. Those are **generated** across **50 broad categories** (`data/aux/convo/NN-slug/generated.jsonl`) by an LLM following a single persona **CONSTITUTION** (`scripts/convo_cases.py`). This is the chill default voice the model falls back to on greetings, sad users, smalltalk, identity, and homework/factual deflection.

> **calc** (calculator-tool training, multi-turn) and **gif tags** are part of the blend but are **doc 09's** subject — here they are only counted, not explained.

---

## 3. The persona pivot (the biggest non-numeric change)

SFT v1–v3 chased a **savage cocky desi-"bhai" roast machine** ("Kya re lund ke…"). It regressed: the model roasted greetings and sad users (the "v2/v3 cringe"). **v4 onward dumped that persona entirely** for a **chill, effortlessly-cool Gen-Z chad**:

| Old (v1–v3) | New (v4 → v4_3) |
|---|---|
| Loud cocky bhai, roast-first | Laid-back Gen-Z, funny-without-trying, warm under the aloofness |
| Roasts everything, every line | **GOLDEN RULE: match user energy** — gentle on sad/lonely, savage **only when invited** |
| Hindi-heavy, "bhai/tera" spam | English-forward Hinglish: **~45% english woven in, ~55% romanized hindi**, both in every reply |
| Caps/emoji/shayari, paragraphs | lowercase texting, dry understated humor, one-liners, slang **sprinkled** (ngl/fr/lowkey/bet) not stuffed |

The persona spec lives in the `CONSTITUTION` string in `scripts/convo_cases.py`.

---

## 4. Master table — all SFT data versions v1 → v4_3

All token/record counts read from each version's `meta.json` on 2026-06-24. `%loss` = `train_loss_tokens / train_tokens`. SFT ranking (separate eval doc): **v4_3 > base→v2 > v4 > v4_2 > v3 > v1**.

| | Source / structure | Train recs | Train tok | Loss tok (%loss) | Key change | Verdict |
|---|---|---|---|---|---|---|
| **v1** | Reddit comment→reply pairs, `upvote>25`, **single-turn, NO loss mask** | **132,717** pairs | **5,532,869** | 2,673,990¹ (≈48%¹) | Lazy filter-mining baseline | Wholesome/self-deprecating Reddit voice — **NOT chad**. The "upvote = wholesome" negative result. |
| **v2** | **GENERATED** chad convos (35-case taxonomy, savage-bhai era), multi-turn, response-masked | **19,821** convos | **3,434,948** | 2,708,600 (**79%**) | Distillation from teacher LLMs; 0 Reddit leaks | Savage on-persona but **only roast** — too narrow as a whole personality. The savage champion era. |
| **v3** | All 21,321 roast convos **+ 492,697** diversity-selected pairs from a 1M-row Hinglish CSV (rule-based greedy shingle max-coverage), roast = **22%** of loss | **512,518** recs | **24,317,337** | 13,210,783 (≈**54%**) | Blend roast down to a flavor over broad real Hinglish | **Split-personality** regression (roast vs. CSV voices fight). |
| **v4** | **PERSONA PIVOT** to chill Gen-Z. distill **35,392** + convo **12,023** + calc **6,014** | **51,929** convos | **1,751,889** | 1,167,662 (≈**67%**) | Dump cocky-bhai; add tools; gif on **38.7%** | Cleaner voice + tools, but under-built on multi-turn relevance. |
| **v4_2** | Experiment: distill cut **35k→8,000**; convo 12,023 + calc 6,014 | **24,537** convos | **913,552** | 579,766 (≈**63%**) | Cut distill to re-test ratio | **BACKFIRED** — proved ratio is NOT the lever; cutting distill hurt coherence/voice. |
| **v4_3** | **FINAL** (2026-06-23). "Everything generated goes in AS-IS." distill **35,392** + convo **23,774** + calc **15,245** + mt_wholesome **3,396** (train.json restyle) + mt_banter **15,006** (v2-taxonomy redone, the one-liner relevance layer) | **91,313** train (**92,813** total) | **4,139,793** | 2,538,931 (≈**61%**) | Add convo/calc/multi-turn **by volume**, no downsample/re-ratio | **Best SFT.** Multi-turn banter restored the relevance layer; chill voice + real humor + tools. |

¹ v1 **shipped unmasked** (`sft_v1/meta.json`, `loss_masked:false`, trains on the whole sequence). The 2,673,990 loss-token figure is from the masked twin `sft_v1_masked/meta.json` and is shown only for comparison.

**Discrepancies vs. older project memory (file wins):**
- v4 convo is **12,023**, not 12,032; v4 total convos **53,429** (51,929 train + 1,500 val), not 53,442.
- v4_3 distill is **35,392** (memory occasionally wrote 35,396).
- On disk, calc files are **gpt 7,624 / deepseek 7,621 lines** (≈15,245 combined = v4_3's calc count); the "~3k each" memory figure matches v4's *used* calc of 6,014, not the current file sizes.
- convo categories hold ≈**476 records each** (range 459–483; 50 cats = **23,781** on disk), not "~240 each"; the configured generation target was **200/category**.

See `sft-data-versions.md` for the per-version deep dive and `generation-pipeline.md` for how the v4_3 corpus was generated and packed end to end.
