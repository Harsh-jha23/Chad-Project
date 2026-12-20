# Roast Battle — Pairwise Preference Arena (chad vs GPT-5.5)

**Formal name:** automated **pairwise preference evaluation** — an **LLM-judged arena**. Industry analogues: **Chatbot Arena / LMSYS**, **AlpacaEval**, **Arena-Hard**. Informally: "the roast battle, GPT-5.5 vs chad, DeepSeek picks the winner."

**Files:** `evals/roast_battle.ipynb` (the engine), `evals/roast_battles.jsonl` (saved transcripts).

> **Status in the eval suite: DIRECTIONAL, not the authoritative scorecard, and OLDER than the v4 line.** This is the oldest eval in the folder. The battle notebook loads **`runs/sft/sft_v1_logs/out/best.pt`** — i.e. the **SFT v1** chad (iter 450, val 3.777, ppl ≈ 44, ~99M params on MPS), the **v1-era** persona — and was run *before* the v2 SFT fix, long before the v4_3 final model. It is great at **surfacing failure modes** but is **not** how shippability was decided. The authoritative single-turn scorecard is the v4-calibrated rubric eval (see [`rubric-scoring-and-results.md`](rubric-scoring-and-results.md)); the v4_3-era stress tests are the capability probes (see [`capability-probes.md`](capability-probes.md)).

---

## 1. The three roles

| Role | Model | How it is reached | Key call params |
|---|---|---|---|
| Contestant 1 | **v3GPT-chad** (SFT v1, ~99M) | local PyTorch, `runs/sft/sft_v1_logs/out/best.pt` on MPS | temp **0.8**, top-p **0.9**, **rep-penalty 1.3**, max 64 new tokens, stop `<\|endoftext\|>`. No system prompt — the persona is **baked into the weights**. |
| Contestant 2 | **GPT-5.5** (frontier model) | **proxy** at `http://localhost:1455/v1/chat/completions`, auth `Bearer xypro-dev`, `model:"gpt-5.5"` | `reasoning_effort:"none"`, given a **system prompt** forcing a one-line Hinglish savage roast. |
| Judge | **DeepSeek-v4-flash** | OpenCode-Go gateway `https://opencode.ai/zen/go/v1/chat/completions` | temp **0.1**, `max_tokens:64`, **`thinking:{type:"disabled"}`** (the one flag that fully disables thinking), strict-JSON winner. |

The asymmetry is deliberate and worth naming: chad gets its persona from **fine-tuning** (no prompt), GPT-5.5 gets it from **in-context instruction** (a system prompt). So the battle compares *a fine-tuned 99M model* against *a prompted frontier model* — not a clean apples-to-apples, but the honest comparison for "is my tiny roast bot competitive."

---

## 2. The proxy architecture (how GPT-5.5 and the judge are actually reached)

Two different proxy/gateway hops are in play; do not confuse them.

**(a) GPT-5.5 — the `xypro` proxy at `localhost:1455`.**
The notebook does **not** call OpenAI directly. It POSTs to a **local proxy** (`xypro`) listening on `localhost:1455` that speaks the OpenAI Chat-Completions wire format (`/v1/chat/completions`, `Authorization: Bearer xypro-dev`). The proxy is what fronts the **opencode-go / codex** endpoints — i.e. it wraps the upstream so that the notebook can call `model:"gpt-5.5"` with `reasoning_effort:"none"` as if it were a plain OpenAI endpoint. `reasoning_effort` is the **codex / gpt-5.x family's** depth-control knob (per the handoff doc; for the gpt family it is `reasoning_effort:"low"|"medium"|"high"`, and `"none"` here requests no extra reasoning so the roast comes back fast and as a single line).

**(b) The judge — the OpenCode-Go "zen" gateway.**
DeepSeek-v4-flash is reached over OpenCode-Go's hosted gateway at `https://opencode.ai/zen/go/v1`, also OpenAI-compatible, auth `Bearer sk-…`. The **critical** detail (the thing that wastes hours if you get it wrong, documented in `docs/OPENCODE_GO_DEEPSEEK_V4_HANDOFF.md`): for **deepseek-v4-flash** you must send **exactly** `"thinking":{"type":"disabled"}` as a top-level body field. `enable_thinking:false` does **not** work for deepseek — it leaves thinking ON (~26 s, ~2.7k hidden reasoning tokens) and the answer lands in a `reasoning` field with `content` left **empty**, silently breaking extraction. With the correct flag the judge replies in ~2.1–2.4 s with valid `choices[0].message.content`. Pricing for the judge model: **$0.14 / 1M input, $0.28 / 1M output**.

```
  notebook ──(OpenAI wire)──▶ xypro proxy :1455 ──▶ opencode-go / codex ──▶ gpt-5.5
  notebook ──(OpenAI wire)──▶ opencode.ai/zen/go/v1 ──▶ deepseek-v4-flash (judge, thinking off)
  chad ────────────────────── local torch on MPS (no network)
```

---

## 3. The battle protocol (5 rounds, conversational chaining)

For a given **topic**:

1. **Round 1** — the topic string is fed as the prompt to **both** models simultaneously. Each emits one roast.
2. **Rounds 2–5** — the roasts become each other's inputs: **GPT-5.5's last line → chad's next input**, and **chad's last line → GPT-5.5's next input**. So they are literally roasting each other's previous line, not the topic.
3. Each model is constrained to **one Hinglish line** (GPT-5.5 via system prompt; chad via its baked persona + decoding).
4. After both lines exist, the **judge scores the round**: DeepSeek-v4-flash sees both one-liners and returns **strict JSON `{"winner":"chad"}` or `{"winner":"chatgpt"}`** — a **forced binary, no ties**. (The judge prompt also instructs it to *penalize* any roast that breaks the Hinglish constraint, i.e. pure English / Devanagari / off-topic.)
5. After 5 rounds the model with **more round-wins is the battle champion**.

This is a per-round **pairwise preference judgment**; the champion is decided by **round win-count** (a majority-of-rounds win-rate over a 5-round series).

### Robustness detail (worth noting)
`judge_round` retries the judge up to 3× and parses the winner defensively (JSON first, then substring fallback for `chad` / `gpt`). If the judge refuses to commit after retries, the code falls back to `chatgpt` — so any *ambiguous* round is charged **against** chad, making chad's recorded wins conservative (a win only counts when the judge clearly picks it).

---

## 4. What is in `roast_battles.jsonl` (the actual record)

The file holds **4 completed battles** (one JSON object per line; a trailing blank 5th line is empty). Each record stores `topic`, final `score`, `winner`, and the full 5-round `transcript` (every input, both lines, per-round winner).

| # | Topic | Final score (chad : chatgpt) | Battle winner |
|---|---|---|---|
| 1 | Instagram reels | 2 : 3 | chatgpt |
| 2 | Narendra Modi | 2 : 3 | chatgpt |
| 3 | Carry minati | 1 : 4 | chatgpt |
| 4 | lund buddhi | 1 : 4 | chatgpt |

**Outcome distribution:** GPT-5.5 (chatgpt) wins **all 4 battles, 4–0**. At the round level the aggregate is **chad 6 / chatgpt 14** across the 4×5 = 20 rounds (chad **30% round win-rate**). chad does take **6 rounds**, mostly mid-series when GPT-5.5's previous line is itself plain or when chad lands a tight one-liner (e.g. round 2/3 of the Modi and reels battles).

**Honest read of the loss (the failure modes the transcripts expose):**
- chad (SFT v1) frequently breaks the **one-line Hinglish** constraint and emits **raw Reddit-comment voice** mid-battle — e.g. `**I will never tell people, because I'm a short king…**`, `Bro ran over 30 people with just a video…`, asterisk-wrapped copypasta. These are exactly the **persona-leakage** failures that the v2 SFT later fixed.
- chad's openers collapse to non-sequiturs (`His youtube channel is a gem!`, `Bas 3 inch ki hai`) because v1 is still a **comment-emitter**, not a chatbot.
- GPT-5.5 reliably produces clean, punchy, on-topic Hinglish one-liners, which is what the judge rewards.

So the arena is doing its job: it **separates** a prompted frontier model from a tiny fine-tuned one and surfaces the v1 weaknesses concretely. The verdict is not "chad is good" — it's "chad v1 loses 4–0 to GPT-5.5, here is exactly why," which is the input that justified the v2 retrain.

---

## 5. Known judge biases and how they apply here

| Bias | Definition | Status in this eval |
|---|---|---|
| **Position bias** | judge favours the first/last-listed answer | **Present, unmitigated** in the roast notebook — chad is always listed first in the judge prompt (`chad ka roast: … / chatgpt ka roast: …`), order is **not** randomized. So GPT-5.5's clean 4–0 sweep is *despite* chad holding the (often-favoured) first slot, which makes the result directionally trustworthy but the exact round split should be read with caution. (The separate **A/B training-arm** comparison in `compare_v2_ab.py` *does* randomize order — see `rubric-scoring-and-results.md` §3.) |
| **Self-enhancement bias** | judge over-rates its own family's output | **Not a factor** — the judge (DeepSeek-v4-flash) is neither contestant (chad / GPT-5.5), so it has no own-output to favour. |
| **Forced binary (no ties)** | no draw option can inflate noise on near-equal rounds | **By design** here; combined with the "ambiguous → chatgpt" fallback, it makes chad's wins conservative. |

**Bottom line:** treat the roast battle as a **directional, illustrative pairwise eval** (great for surfacing failure modes), and treat the rubric-graded 100-prompt eval as the **authoritative shippability scorecard**.
