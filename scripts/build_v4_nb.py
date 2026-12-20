"""Build notebooks/inference_sft_base_to_v4.ipynb from the base->v3 template + tool-aware chat.
Written as a file (not a shell heredoc) so the regex backslashes survive intact."""
import json

HEADER = """# v3GPT — inference on SFT **v4** `best.pt` (base→v4, + calc/gif tools)

Same model/decoding as the base→v3 notebook (temp 0.8 · top_p 0.9 · **rep_penalty 1.3** · **no fixed seed**), plus a **tool-aware `chat()`** that:
- drives the **calc protocol** locally — model emits `<calc>expr</calc>` → notebook computes it → feeds back `<result>N</result>` → model gives the final reply
- surfaces `<gif>phrase</gif>` as `[GIF -> phrase]` (your frontend sends the phrase to Tenor)

**Checkpoint:** `runs/sft/sft_base_to_v4_logs/out/best.pt` — base → SFT'd on 53k convos / 1.75M tok (distill 35k + convo 12k + calc 6k), response-only masked, best val ≈ **2.89**. The eval prompts probe the two known failure modes (roasting a greeting / a sad user) + general relevance + the calc tool."""

NEWCHAT = r'''import re
# Chat template: role markers are single token ids; stop at <|endoftext|>.
USER, ASSISTANT, EOT = 2, 3, 0

def _safe_eval(expr):                                  # restricted to arithmetic chars (local test only)
    expr = expr.strip()
    if re.fullmatch(r"[0-9+\-*/().%\s]+", expr):
        try:
            return str(eval(expr, {"__builtins__": {}}, {}))
        except Exception:
            return "ERR"
    return "ERR"

def _show_gif(t):
    return re.sub(r"<gif>(.*?)</gif>", r"  [GIF -> \1]", t).strip()

def _reply_ids(ctx, max_new_tokens=80, temperature=0.8, top_p=0.9, rep_penalty=1.3, seed=None):
    out = generate(torch.tensor([ctx], dtype=torch.long, device=device),
                   max_new_tokens, temperature, top_p, rep_penalty, stop_token=EOT, seed=seed)
    rep = out[0].tolist()[len(ctx):]
    return rep[:rep.index(EOT)] if EOT in rep else rep

def chat(prompt, **kw):                                # tool-aware single turn
    ctx = [USER] + tok.encode(prompt).ids + [ASSISTANT]
    text = tok.decode(_reply_ids(ctx, **kw), skip_special_tokens=True).strip()
    print("-" * 72)
    print("USER :", prompt)
    m = re.search(r"<calc>(.*?)</calc>", text)
    if m:                                              # calc tool: <calc> -> compute -> feed <result> -> reply
        res = _safe_eval(m.group(1))
        print("CALC :", m.group(1).strip(), " -> ", f"<result>{res}</result>")
        calc_part = text.split("</calc>")[0] + "</calc>"
        rep = tok.encode(calc_part).ids
        ctx2 = ctx + rep + [EOT] + [USER] + tok.encode(f"<result>{res}</result>").ids + [ASSISTANT]
        text = tok.decode(_reply_ids(ctx2, **kw), skip_special_tokens=True).strip()
    print("CHAD :", _show_gif(text) or "...")
    return text

# v4 eval — known failure modes + tools. Re-run for different takes (no fixed seed).
for p in [
    "hii",                                                        # greeting: should NOT roast
    "bro i'm feeling really low today",                           # sad user: should NOT roast (v2/v3 cringe)
    "ek line me photosynthesis samjha de",                        # general chat: relevance
    "234 + 567 kitna hota hai bata",                              # calc tool
    "mere paas 5000 the, 2345 ka phone liya, ab kitne bache?",    # calc tool (word problem)
    "roast me, make it hurt",                                     # persona: SHOULD roast
]:
    chat(p)'''

NOTES = """## Notes
- **Calc protocol** is driven locally here (regex-extract `<calc>`, restricted `eval`, feed `<result>`, continue) — your runtime does this for real. If a calc prompt returns *only* `<calc>…</calc>`, that's correct: the model stops and waits for the result.
- **`<gif>`** shows as `[GIF -> phrase]`; the frontend sends the phrase to Tenor.
- rep_penalty 1.3 is load-bearing; no fixed seed → re-run for variety. `chat(p, seed=0)` for reproducibility, `temperature=0.6` for safer.
- **Acceptance bar:** kind to greetings/sad users (the v2/v3 cringe), relevant on general chat, reaches for `<calc>` on numbers. Compare against the v2 champion (rel 1.82 / persona 1.98)."""

nb = json.load(open("notebooks/inference_sft_base_to_v3.ipynb"))
for c in nb["cells"]:
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    if c["cell_type"] == "markdown" and "base→v3" in src and "inference on SFT" in src:
        c["source"] = HEADER
    elif c["cell_type"] == "markdown" and src.strip().startswith("## Notes"):
        c["source"] = NOTES
    elif c["cell_type"] == "code":
        c["outputs"] = []; c["execution_count"] = None
        if "sft_base_to_v3_logs" in src:
            c["source"] = src.replace("sft_base_to_v3_logs", "sft_base_to_v4_logs").replace("base->v3 model", "base->v4 model")
        elif "def chat(prompt" in src:
            c["source"] = NEWCHAT
        else:
            c["source"] = src
json.dump(nb, open("notebooks/inference_sft_base_to_v4.ipynb", "w"), indent=1)
print("wrote notebooks/inference_sft_base_to_v4.ipynb")
