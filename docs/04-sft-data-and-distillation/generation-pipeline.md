# SFT Data-Generation Pipeline (v4 → v4_3 FINAL)

> The full machinery that produces the FINAL SFT pack. Five data streams — **distill** (backtranslated real Reddit humor), **convo** (generated default voice across 50 categories), **calc** (tool data, doc 09), **mt_wholesome** + **mt_banter** (multi-turn restyle) — are generated, then merged AS-IS by `build_sft_v4.py`. All counts verified against files on 2026-06-24.

```
data/processed/upvotes_greater_than_50/merged.jsonl  (44,340 reddit pairs, upvote>50)
   |  build_distill_subset.py  (hygiene filter -> dedup -> 50/50 split)
   v
data/distill/{gpt,deepseek}/subset.jsonl  (18,676 each)
   |  distill_lib.run()  via distill notebooks (gpt-5.5 / deepseek-v4-flash)   [INSTRUCTION BACKTRANSLATION]
   v
data/distill/{gpt,deepseek}/distilled.jsonl  ({q:[...], a, gif?})

scripts/convo_cases.py (CONSTITUTION + 50 CASES + 50 ANGLES)
   |  build_convo_notebooks.py -> 50 notebooks -> aux_gen.gen()  (gpt-5.4-mini)
   v
data/aux/convo/NN-slug/generated.jsonl  (~476 each, 50 cats)

data/aux/calc/{gpt,deepseek}/generated.jsonl   (calc tool — doc 09)

data/raw_data_hf_kaggle/train.json (3,577 real convos)
   |  aux_gen.restyle_run() (rewrite assistant turns only)
   v  data/distill/v4_multi_turn_distill/{gpt,deepseek}/generated.jsonl   (mt_wholesome, 3,396)

v2 taxonomy redone (free multi-turn banter, _CRINGE-filtered)
   v  data/distill/v4_multi_turn_distill/v2_redone/{gpt,deepseek}/generated.jsonl  (mt_banter, 15,006)

   ===> build_sft_v4.py all sft_v4_3  ->  data/processed/sft_v4_3/{train,val}.bin + _mask.bin
```

---

## 1. The generation engine — codex-proxy gpt-5.x + DeepSeek, non-thinking

Two teacher families, OpenAI-compatible HTTP. Knobs verified in `build_distill_notebooks.py` / `build_convo_notebooks.py`:

| Stream | Model | Endpoint | Auth | Knobs |
|---|---|---|---|---|
| **distill (gpt path)** | `gpt-5.5` | codex proxy `http://localhost:1455/v1/chat/completions` | `Bearer xypro-dev` | `reasoning_effort:"low"` |
| **distill (deepseek path)** | `deepseek-v4-flash` | `https://opencode.ai/zen/go/v1/chat/completions` | `Bearer <DS_KEY>` | `temperature:0.4`, `max_tokens:2500`, `thinking:{"type":"disabled"}` |
| **convo** | `gpt-5.4-mini` | codex proxy `http://localhost:1455/v1/chat/completions` | `Bearer xypro-dev` | `reasoning_effort:"none"` (effectively non-thinking) |

> ⚠ The older memory note says "gpt-5.4-mini, reasoning_effort:none" — that is exactly the **convo** engine. The **distill** notebooks instead use **gpt-5.5 at `reasoning_effort:"low"`** (gpt path) and **deepseek-v4-flash** (the reliable bulk engine; the codex proxy 429s on bulk). Calc uses the same two engines as distill.

**Non-thinking** matters because this is bulk generation (tens of thousands of calls) of a pure style/format task — reasoning tokens add latency and cost with no benefit. `scripts/verify_no_thinking.py` probes each model with a long realistic prompt and checks latency, `usage.completion_tokens_details.reasoning_tokens` (and any `*reasoning*` key), and `message.reasoning_content`/`reasoning`, confirming **zero reasoning tokens**. (That script is the v2-era probe — it targets `gpt-5.5` and `deepseek-v4-flash`; the same non-thinking discipline carries to the v4 `gpt-5.4-mini` convo engine.)

---

## 2. Stream A — `distill`: instruction backtranslation of real Reddit humor

The point: a 100M model cannot *invent* funny lines, so we **reuse real upvoted comments as the answers** and only **backtranslate a query** onto each.

### 2a. The source subset — `scripts/build_distill_subset.py`
- Reads `data/processed/upvotes_greater_than_50/merged.jsonl` = **44,340** comment→reply pairs (reply `upvote>50`).
- **NO safety/moderation** (this *is* the persona — profanity/crude/edgy kept verbatim). Drops only: `too_long` (>35 words), `non_hinglish` (not romanized), reddit-mention regex, reddit-username regex, media/url refs.
- **Exact-dup collapse**: keeps the first copy; records each unique response's repeat count as a **reusability signal** (versatile viral memes repeat a lot).
- Splits the kept unique responses **50/50 by index parity** → `gpt/subset.jsonl` **18,676** + `deepseek/subset.jsonl` **18,676** (37,352 total).

### 2b. The backtranslation call — `scripts/distill_lib.py` + `data/distill/system_prompt.md`
- The teacher receives a **numbered batch** of real comments (`batch_size=6`, `workers=6`). For each it returns either **KEEP** or **DROP** in a token-cheap delimited format (`#n` / `Q|` / `A|` / `G|` / `D|`); `_parse_delimited` rebuilds the JSON (more robust than asking for JSON across thousands of calls).
- **KEEP** → up to **3 first-person queries** (`Q|`), each a *different situation and a different language register* (1: pure romanized Hindi, 2: pure English, 3: Hinglish mix) the comment lands as a comeback to — explicitly **not** translations of one query — plus the comment edited into a 1:1 reply (`A|`), and an optional reaction-gif phrase (`G|`, ~2 of every 5).
- **DROP** only when genuinely unusable (names an unseen specific person/event, points at unseen media, mentions reddit/karma/mods/OP, or is contentless). Default is **KEEP** — inferring the setup is the job.
- **id-keyed, threaded, resumable; retries only the MISSING items**, not the drops, so no silent misalignment.

### 2c. Output
`distilled.jsonl` = **18,676 records each**. Kept (have `q`): gpt **17,243** (51,729 candidate queries) / deepseek **18,220** (54,660). Combined usable answers ≈ **35,463** → **35,392** after the packer's punchline-dedup. **One query per record is selected at pack time** (`random.choice`) so answer/humor diversity is maximized rather than 3× the same answer.

---

## 3. Stream B — `convo`: 50-category taxonomy + the CONSTITUTION persona

The default-voice generator. `scripts/convo_cases.py` holds:
- **`CONSTITUTION`** — the persona spec (chill Gen-Z chad: both languages every reply ~55% romanized hindi / ~45% english, lowercase texting, dry humor, slang sprinkled, **GOLDEN RULE = match user energy**, never roast greetings/sad users, ROMANIZED only). Canonical facts in the spec: *"made by a dev named Arjun from India"* and *"chatgpt ka cooler younger cousin"* — see §7 for why this leaks identity-cringe.
- **`CASES`** — a **list of 50** category definitions (per-category guidance + voice examples).
- **`ANGLES`** — a **dict of 50** lists of rotating sub-angles, cycled across generation batches to force topical spread instead of collapsing onto a few obvious openers.

`build_convo_notebooks.py` composes one `system_prompt.md` per category (CONSTITUTION + that category's block + voice examples) and writes **50 notebooks** under `data/aux/convo/NN-slug/`. The 50 category slugs:

```
01-greetings 02-identity 03-returning-user 04-inner-life 05-trust-with-bot 06-smalltalk
07-keep-convo-going 08-boredom 09-relatable-rants 10-sad 11-loneliness 12-stress
13-demotivation 14-excitement 15-anger-at-world 16-confessions 17-roast-bait 18-hostility
19-flirting 20-self-validation 21-gratitude-affection 22-over-attachment 23-opinions 24-games
25-roleplay 26-existential 27-meme-culture 28-advice 29-mischief 30-future-dreams
31-comparison-jealousy 32-relationships 33-family-drama 34-friends-drama 35-college-exams
36-jobs-career 37-money 38-health-gym-sleep 39-cricket-sports 40-movies-music 41-gaming 42-food
43-tech-gadgets 44-creative 45-factual-deflect 46-homework-deflect 47-utility-deflect
48-low-effort-chaos 49-testing-edgy 50-goodbyes-occasions
```

**Engine** (`aux_gen.gen` + `parse_convo`): `gpt-5.4-mini` (reasoning off), output as `U|`/`C|`/`G|` blocks separated by `===`. The notebook reads `TARGET` from env (`CONVO_TARGET`, default **200**) so the same notebook does both an eyeball (`=12`) and a full run. On disk each category holds **≈476 records** (range 459–483; total **23,781**) — i.e. the runs overshot the 200 target.
> ⚠ memory said "~240 per cat"; the files show ≈476.

---

## 4. Stream C — `calc` (tool data, see doc 09)

`data/aux/calc/{gpt,deepseek}/generated.jsonl` — multi-turn calculator-tool conversations (`<calc>EXPR</calc>` → `<result>R</result>` user turn → savage answer). Math is **computed in code** (`aux_gen._safe`, AST-evaluated), the LLM only writes the roast with an `{ans}` placeholder, eliminating arithmetic errors. On disk: **gpt 7,624 / deepseek 7,621** lines. v4_3's blend used **15,245** (both files); v4 used **6,014**. **Mechanics are doc 09's** — listed here only as a blend member.

---

## 5. Streams D & E — multi-turn **restyle** (the relevance layer, avoids v3's split-personality)

v3 failed because real CSV data and roast convos were **raw-blended** — two voices fighting. The fix: **restyle real multi-turn data into chad voice** instead of mixing it in raw. Restyle keeps the **real USER turns** and rewrites **only the ASSISTANT turns** (or rewrites both *short*), validated by turn-count so nothing merges/truncates silently. Engine: `aux_gen.restyle_run` / `parse_restyle` / `parse_mt_taxonomy`.

| Stream | Source | What it does | Path | Count (blend) |
|---|---|---|---|---|
| **mt_wholesome** | `data/raw_data_hf_kaggle/train.json` (**3,577** real convos) | Restyle real multi-turn into warm, slightly-longer chad (festival/life vibes). Rewrites both sides short, count-validated. | `data/distill/v4_multi_turn_distill/{gpt,deepseek}/generated.jsonl` | **3,396** |
| **mt_banter** | v2 taxonomy **redone** as free multi-turn | One-liner multi-turn banter — **the relevance lever** (v2 champion was ~99% multi-turn; v4_1 had 0% and regressed). | `data/distill/v4_multi_turn_distill/v2_redone/{gpt,deepseek}/generated.jsonl` | **15,006** |

`parse_mt_free` requires clean alternation starting on user, ≥2 turns each side, no devanagari, balanced curly quotes. `parse_mt_taxonomy` (mt_banter) additionally drops any convo whose assistant turns exceed 140 chars (one-liner enforce) **or** hit the `_CRINGE` identity regex (§7).
> On-disk file counts: mt_wholesome gpt 1,611 + deepseek 1,785 = 3,396 ✓. mt_banter v2_redone gpt 7,504 + deepseek 7,502 = 15,006 ✓. The packer uses **explicit paths** so test artifacts (`v2_redone/generated.jsonl`, `variant_a/`, `variant_b/`, `convo_mt/`) are excluded.

---

## 6. gif tags — `<gif>phrase</gif>`

Reaction-gif phrases are added by the LLM during generation (distill `G|`, convo `G|`). They are **plain BPE text** — `<gif>...</gif>` introduces **no new vocab tokens**. Policy in `build_sft_v4.py`: **bake EVERY available `<gif>` tag** onto its single-turn reply (no downsampling), skipping only if the phrase contains devanagari. Result: gif tags on **22.5%** of v4_3 records (`gif_frac:0.225`); v4 was 38.7%. (gif rendering/serving = doc 09.)

---

## 7. The identity-cringe gap (shipped AS-IS)

`aux_gen._CRINGE = re.compile(r"\b(cousin|arjun|ai dost)\b|desi.{0,8}bot|\bmujhe banaya\b|\bne banaya\b", re.I)`.

This drop is wired **only into `parse_mt_taxonomy`** (the **multi-turn** mt_banter parser). It is **never applied to single-turn convo/distill** in `build_sft_v4.py`'s `qa_records`. Because the convo CONSTITUTION deliberately tells the model Chad is *"made by Arjun"* and *"chatgpt ka cooler cousin"*, the single-turn convo source ships those banned identity lines:
- **convo** source: **281** `_CRINGE`-matching `a`-fields (217 mention "arjun", e.g. *"main Chad hoon, Arjun ne india me banaya tha"*, *"chatgpt ka cooler cousin"*).
- **distill** source: 44 `_CRINGE` hits, but those are false positives (real Reddit "cousin sister" etc., not identity claims).
> ⚠ Older memory estimated "~172 single-turn convo lines"; the actual regex match in the shipped convo source is **281**. The *structural* fact (the `_CRINGE` drop was only wired into the multi-turn parser, never single-turn) is confirmed.

---

## 8. Packing — `scripts/build_sft_v4.py`

One script builds every v4 variant; CLI = `build_sft_v4.py [distill_n|all] [out_subdir]`. The FINAL pack: `build_sft_v4.py all sft_v4_3`.

**Per-turn template** (single-token role markers already in the tokenizer; `<|user|>=2`, `<|assistant|>=3`, `<|endoftext|>=0`):
```
<|user|>u1<|assistant|>a1<|endoftext|><|user|>u2<|assistant|>a2<|endoftext|>...
```

**Loss mask** (`to_tokens`): `0` on the `<|user|>` marker + all user ids; `1` on every assistant turn's ids **and** its trailing `<|endoftext|>`. Multi-turn is **loss-dense** — *every* assistant turn gets loss, not just the last. The EOT is kept in the loss on purpose: it is the turn-boundary stop signal pretraining never had.

**Record assembly (`main`)**: distill → shuffle → optional cap (`DISTILL_N`, `None`=all) → `qa_records` for convo (shares the `seen` punchline-dedup set with distill) → `calc_records` → `convo_mt_records` for mt_wholesome + mt_banter → **concatenate ALL as-is, shuffle (`seed 1337`)**, hold out **1,500 val**.

**Safety nets in `qa_records`/`convo_mt_records`**: drop empty/missing answers; **length-cap** single-turn answers (`MAXLEN_A=240`); **drop devanagari** (`DEV` regex — base model is romanized) on every field; **drop unbalanced curly quotes** (`“`≠`”` ⇒ mid-gen rate-limit truncation); **dedup by normalized punchline** (`_norm` = lowercase+collapse-ws). Multi-turn additionally requires user-start, assistant-end, valid roles, non-empty turns.

**Verified masking discipline** (exhaustive): `loss=1` on every assistant turn + EOT, `loss=0` on user turns / role markers / `<result>` tool turns; `0` devanagari anywhere.

**Final `data/processed/sft_v4_3/meta.json`:**
```json
{"multi_turn": true, "loss_masked": true,
 "blend": {"distill":35392,"convo":23774,"calc":15245,"mt_wholesome":3396,"mt_banter":15006},
 "gif_frac": 0.225,
 "train_conversations": 91313, "val_conversations": 1500,
 "train_tokens": 4139793, "train_loss_tokens": 2538931, "val_tokens": 68964,
 "distill_used": 35392, "distill_cap": null, "maxlen_a": 240, "seed": 1337}
```
→ **92,813 records** (91,313 train + 1,500 val), **4,139,793 train tokens**, **61%** carry loss. Published as `data/processed/sft_v4_3/` → `ds_sftv4_3/`; `train_tpu.py` auto-detects `train_mask.bin` → response-only loss.
