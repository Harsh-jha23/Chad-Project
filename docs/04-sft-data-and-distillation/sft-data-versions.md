# SFT Data Versions — v1 → v4_3 (DATA only)

> Per-version DATA comparison: source, structure, size, masking, the lesson each taught. Training runs / hyperparameters / eval numbers are the **training doc's** job — kept brief here. DPO = doc 08. All counts read from each version's `meta.json` on **2026-06-24**; file values override older project memory (discrepancies flagged ⚠).

## At-a-glance

| | Origin / structure | Train recs | Val recs | Train tok | Loss tok (%) | Masking | Output dir |
|---|---|---|---|---|---|---|---|
| **v1** | Reddit pairs `upvote>25`, single-turn | **132,717** | 1,500 | **5,532,869** | 2,673,990¹ | **none** (shipped) | `sft_v1/` (+`sft_v1_masked/`) |
| **v2** | Generated 35-case savage convos, multi-turn | **19,821** | 1,500 | **3,434,948** | 2,708,600 (**79%**) | response-only | `sft_v2/` |
| **v3** | v2 roast + 492,697 diversity-selected CSV pairs | **512,518** | 1,500 | **24,317,337** | 13,210,783 (**54%**) | response-only | `sft_v3/` → `ds_sftv3/` |
| **v4** | PIVOT: distill 35,392 + convo 12,023 + calc 6,014 | **51,929** | 1,500 | **1,751,889** | 1,167,662 (**67%**) | response-only | `sft_v4/` → `ds_sftv4/` |
| **v4_2** | v4 with distill cut 35k→8,000 | **24,537** | 1,500 | **913,552** | 579,766 (**63%**) | response-only | `sft_v4_2/` → `ds_sftv4_2/` |
| **v4_3** | FINAL: distill 35,392 + convo 23,774 + calc 15,245 + mt_wholesome 3,396 + mt_banter 15,006 | **91,313** | 1,500 | **4,139,793** | 2,538,931 (**61%**) | response-only | `sft_v4_3/` → `ds_sftv4_3/` |

¹ v1 **ships unmasked** (`sft_v1/meta.json`: `loss_masked:false`). 2,673,990 is from the masked twin `sft_v1_masked/meta.json`, shown for comparison only.

---

## v1 — the lazy Reddit baseline (negative result)

**Source:** `data/processed/upvotes_greater_than_25/merged.jsonl` — comment→reply pairs, reply `upvote>25`, each comment linked to its immediate parent (`t1_`→parent comment, `t3_`→post title+selftext). Pool ≈134,217; 1,500 held for val → **132,717** train.

**Structure:** single-turn `<|user|>{prompt}<|assistant|>{response}<|endoftext|>` (`pack_sft.py`), shuffled `seed 1337`. ≈42 tok/example, **~5.5M** train tokens.

**Masking:** **none** — trains on the whole sequence (the deliberately fast/lazy version). Masked twin exists but is not what shipped.

**Lesson:** upvote-ranked Reddit is **wholesome/self-deprecating, NOT chad.** The negative result that justified generation over mining.

---

## v2 — the savage champion era (persona-pure, multi-turn)

**Source:** **generated**, not mined — **21,321** multi-turn convos (gpt 11,070 + deepseek 10,251 in that era) across **35 hand-written taxonomy cases** (`scripts/gen_cases.py` → `my_cases.json`), engine `generate_lib.py`. The **savage cocky-"bhai" roast** persona ("Kya re lund ke…"). Reddit-isms hard-banned + scrubbed → **0 leaks**. Packed by `pack_sft_masked.py` → 19,821 train / 1,500 val.

**Structure & masking:** multi-turn (2–4 turns), strictly alternating, ends on chad. **Response-only mask** = `1` on assistant tokens + each `<|endoftext|>`, `0` on user/markers. **79%** of tokens carry loss (convos are mostly chad's replies).

**Lesson:** distillation works — clean multi-turn, relevant, on-persona, 0 leaks. But it is **only roast** — too narrow, and the savage-everything voice is exactly the cringe v4 later kills. Despite that, **base→v2 ranks 2nd overall** (eval doc) because the multi-turn relevance is strong.

---

## v3 — the blend that split the personality

**Motivation:** dilute v2's pure roast into a *flavor* over broad real Hinglish.

**Sources** (`build_sft_v3.py`): (1) **ALL 21,321** roast convos; (2) a **diversity-selected** slice of the 1M-row `data/raw_data_hf_kaggle/hinglish_conversations.csv` (~1,001,323 rows; after junk/length filters **492,697** valid pairs). Selection is **rule-based, NO LLM**: each pair → shingles (content-word unigrams, Hinglish stopwords excluded, + word bigrams), **greedy max-coverage** in random order (`seed 1337`), novelty threshold lowered in passes (0.8→…→0.0) until target. Roast tuned to **22%** of loss tokens (`roast_loss_share:0.22`).

**Size:** **512,518** train recs, **24,317,337** tok, **54%** loss (CSV pairs are user-text-heavy → lower coverage than v2).

**Lesson:** **split-personality regression** — the raw CSV voice and the roast voice fight; the model is neither cleanly. This is the failure that motivated **restyle** (rewrite real data into chad voice) instead of raw-blending it in v4_3.

---

## v4 — the PERSONA PIVOT + tools

**The big change:** dump the savage cocky-bhai for the **chill effortlessly-cool Gen-Z chad** (English-forward Hinglish ~45% english / ~55% romanized hindi, lowercase texting, dry humor, slang sprinkled; **GOLDEN RULE = match user energy**). First version built on the **distill + convo + calc** machinery (doc: `generation-pipeline.md`).

**Blend** (`sft_v4/meta.json`): distill **35,392** + convo **12,023** + calc **6,014** = **51,929** train convos, **1,751,889** tok, **67%** loss, gif on **38.7%**.
> ⚠ memory said convo 12,032 / total 53,442; files say **12,023** / **53,429** (51,929 train + 1,500 val).

**Lesson:** clean new voice + working tools, but **under-built on multi-turn** — it leaned single-turn and lost some of v2's relevance discipline, which v4_3's multi-turn streams fix.

---

## v4_2 — the ratio-not-the-lever backfire

**Experiment:** keep convo (12,023) + calc (6,014), but **cap distill 35,392 → 8,000** (`build_sft_v4.py 8000 sft_v4_2`) to test whether the distill:convo *ratio* was the lever.

**Size:** **24,537** train convos, **913,552** tok, **63%** loss, gif 18.7%.

**Lesson:** **BACKFIRED.** Cutting distill did **not** help — it hurt coherence/voice. Conclusion: the distill **volume is load-bearing** (it carries the real human humor); the ratio is not a useful knob. This directly motivated v4_3's "everything in as-is" decree.

---

## v4_3 — the FINAL pack (add-by-volume)

**User decree (2026-06-23):** *"everything generated goes in AS-IS — no downsample, no re-ratio."* `build_sft_v4.py all sft_v4_3`.

**Blend** (`sft_v4_3/meta.json`):

| Stream | Count | Role |
|---|---|---|
| distill | **35,392** | real upvoted-Reddit humor as answers (backtranslated queries) — the savage flavor |
| convo | **23,774** | chill Gen-Z default voice, manners, match-energy, deflection (50 categories) |
| calc | **15,245** | calculator-tool data (doc 09) |
| mt_wholesome | **3,396** | `train.json` restyle — warm, slightly longer multi-turn |
| mt_banter | **15,006** | v2 taxonomy redone as one-liner multi-turn — **the relevance layer** |

→ **91,313** train (**92,813** total), **4,139,793** train tokens, **2,538,931** loss (**61%**), gif on **22.5%**.

**Why this is the best SFT:** mt_banter restored the multi-turn relevance discipline v4 lost (without re-importing v3's raw-blend split-personality, because the real data is **restyled** into one voice, not mixed in raw); convo gives clean chill manners; distill carries the real human humor a 100M model can't generate; calc/gif add tools. **v4_3 ranks #1** in the eval doc.

---

## Loss-masking rationale (why response-only, and why EOT is in the loss)

From v2 onward every pack is **response-only masked** (`to_tokens` in `build_sft_v4.py`): `loss=1` only on assistant ids + the trailing `<|endoftext|>`; `loss=0` on user turns, all role markers, and `<result>` tool turns. Two reasons:
1. **Don't waste capacity predicting the user.** Computing loss on user tokens trains the model to model the *human*, which is useless and dilutes the gradient that should teach chad's behavior. Masking means every step is "given this context, produce chad's reply, then STOP."
2. **The EOT is kept in the loss on purpose.** Pretraining concatenated comments with no EOS, so the model never learned a turn boundary. Including `<|endoftext|>` in the loss is precisely what teaches it to emit the stop token and halt — fixing the base model's #1 structural failure. Multi-turn packs are **loss-dense**: every assistant turn (not just the last) gets loss.

---

## The shipped-as-is identity-cringe (v4_3)

`_CRINGE` (`aux_gen.py`) drops banned identity phrases (`cousin`/`arjun`/`ai dost`/`...ne banaya`…) — but it is wired **only into the multi-turn `parse_mt_taxonomy`** path, **never** into the single-turn `qa_records` in `build_sft_v4.py`. Because the convo CONSTITUTION deliberately seeds *"made by Arjun"* / *"chatgpt ka cooler cousin"*, the single-turn convo source ships **281** identity-cringe lines (217 mention "arjun"; e.g. *"main Chad hoon, Arjun ne india me banaya tha"*). These shipped **as-is** in v4_3.
> ⚠ memory estimated "~172"; the actual `_CRINGE`-regex match count in the shipped convo source is **281**. The structural fact — the drop never reached single-turn — is confirmed against `build_sft_v4.py`.

---

## Data arc in one line each
- **v1** — upvote-ranked Reddit = wholesome, not chad (negative result).
- **v2** — distillation works; persona-pure savage multi-turn, 0 leaks; but only roast (champion-era voice).
- **v3** — raw-blending real CSV with roast = split-personality regression.
- **v4** — persona pivot to chill Gen-Z + distill/convo/calc machinery; under-built on multi-turn.
- **v4_2** — cutting distill backfired → distill volume is load-bearing, ratio is not the lever.
- **v4_3** — everything in by volume; multi-turn **restyle** restores relevance without v3's voice-fight → FINAL, best SFT.
