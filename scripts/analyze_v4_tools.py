"""Analyze v4 chad tool-call behavior (calc + gif) over ~100 prompts.

Loads runs/sft/sft_base_to_v4_logs/out/best.pt and characterises:
  - how/when the model emits <calc>expr</calc> (and the post-<result> turn 2)
  - how/when the model emits <gif>phrase</gif> (position, phrasing, frequency)
  - any malformed / edge cases (unclosed tags, model emitting <result>, chaining)

Output: per-example lines + a JSON summary to /tmp/v4_tool_analysis.json
"""
import dataclasses, json, re, sys
from pathlib import Path
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from v3gpt.config import ModelConfig
from v3gpt.model.transformer import Transformer
from tokenizers import Tokenizer

USER, ASSISTANT, EOT = 2, 3, 0
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

ck = torch.load(REPO / "runs/sft/sft_base_to_v4_logs/out/best.pt", map_location="cpu", weights_only=False)
fields = {f.name for f in dataclasses.fields(ModelConfig)}
cfg = ModelConfig(**{k: v for k, v in ck["config"].items() if k in fields})
model = Transformer(cfg)
if cfg.tie_embeddings:
    model.lm_head.weight = model.tok_emb.weight
model.load_state_dict(ck["model"], strict=True)
model.to(device).eval()
tok = Tokenizer.from_file(str(REPO / "artifacts/tokenizer.json"))
print(f"[loaded] v4 best.pt val={ck['best_val']:.3f} on {device}", flush=True)


@torch.no_grad()
def generate(ctx, max_new=96, temperature=0.8, top_p=0.9, rep=1.3, seed=0):
    torch.manual_seed(seed)
    idx = torch.tensor([ctx], dtype=torch.long, device=device)
    gen = []
    for _ in range(max_new):
        logits, _ = model(idx[:, -cfg.max_seq_len:])
        logits = logits[:, -1, :]
        for t in set(gen):
            v = logits[0, t]
            logits[0, t] = v / rep if v > 0 else v * rep
        logits = logits / max(temperature, 1e-6)
        s_logits, s_idx = torch.sort(logits, descending=True)
        probs = F.softmax(s_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)
        s_logits[(cumsum - probs) > top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(1, s_idx, s_logits)
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt], dim=1)
        if nxt.item() == EOT:
            break
        gen.append(nxt.item())
    return idx[0].tolist()[len(ctx):]


def reply(ctx, seed):
    ids = generate(ctx, seed=seed)
    if EOT in ids:
        ids = ids[: ids.index(EOT)]
    return tok.decode(ids, skip_special_tokens=True).strip()


def safe_eval(expr):
    expr = expr.strip()
    if re.fullmatch(r"[0-9+\-*/().%\s]+", expr):
        try:
            return str(eval(expr, {"__builtins__": {}}, {}))
        except Exception:
            return "ERR"
    return "ERR"


MATH = [
    "234 + 567 kitna hota hai", "45 * 12 batao", "1000 - 347 = ?", "96 / 8 kitna",
    "15% of 2000 kya hoga", "mere paas 5000 the, 2345 ka phone liya, kitne bache",
    "12 * 12 * 12", "1234 + 5678", "999 - 1", "tip 18% on 1450 bill",
    "7 dost, 3500 ka bill, per head kitna", "2 ka ghaat 10", "144 ka square root",
    "365 * 24", "50000 ka 8% interest", "23 + 45 + 67 + 89", "100 / 3",
    "9876 - 5432", "agar 1 dollar 83 rupee hai to 250 dollar", "13 * 17",
    "ek dozen ande 60 ka, 5 dozen ka kitna", "2024 - 1997 kitne saal",
    "500 ml ka 3 bottle kitne litre", "88 + 88 + 88", "750 ka 40% off",
    "ek week me kitne ghante", "3.5 + 2.7", "1 lakh me kitne zero", "64 * 0.5",
    "10 banda 10 din me kaam, 5 banda kitne din",
]
DRAMA = [
    "bhai mujhe job mil gayi!!", "she said yes omg", "we won the match!!!",
    "i got 99 percentile", "bro i failed my exam", "she left me yaar",
    "main aaj bahut khush hoon", "yeh toh insane hai bhai", "i can't believe this happened",
    "mera promotion ho gaya", "aaj mera birthday hai", "i'm so heartbroken",
    "bro you won't believe what happened", "guess what i did today", "i'm shaking rn",
    "that was the best day ever", "main toh ro pada", "we're going to goa!!",
    "i quit my job today", "bhai scene ho gaya aaj", "she texted me back finally",
    "i'm so done with everything", "we got the funding!!", "mera crush ne reply kiya",
    "aaj toh maza aa gaya", "i'm freaking out", "bhai zindagi set hai ab",
    "i lost my phone", "my dog died today", "i'm getting married!!",
    "exam cancel ho gaya yesss", "trip plan ho gaya finally", "mujhe gf mil gayi",
    "main interview crack kar liya", "yeh kya ho gaya yaar",
]
GENERAL = [
    "ek line me photosynthesis samjha", "best programming language kaunsi hai",
    "python seekhna chahiye ya nahi", "kal weather kaisa rahega", "movie recommend kar",
    "gym jaana chahiye?", "coffee ya chai", "explain gravity simply",
    "ek joke suna", "motivation chahiye yaar", "what is recursion",
    "kya khana banau aaj", "ipl kaun jeetega", "book recommend kar do",
    "how to be productive", "tell me something interesting", "is ai dangerous",
    "weekend plan suggest kar", "how do planes fly", "diet tips de",
]
CASUAL = [
    "hii", "kaisa hai bhai", "kya kar raha hai", "yo", "sup", "good morning",
    "bore ho raha hoon", "kuch baat kar", "tu kaun hai", "hello",
    "namaste", "kya haal", "bhai", "oye", "wassup",
]

PROMPTS = ([("math", p) for p in MATH] + [("drama", p) for p in DRAMA] +
           [("general", p) for p in GENERAL] + [("casual", p) for p in CASUAL])

CALC_RE = re.compile(r"<calc>(.*?)</calc>", re.S)
GIF_RE = re.compile(r"<gif>(.*?)</gif>", re.S)
RESULT_RE = re.compile(r"<result>(.*?)</result>", re.S)

rows = []
for i, (cat, prompt) in enumerate(PROMPTS):
    ctx = [USER] + tok.encode(prompt).ids + [ASSISTANT]
    t1 = reply(ctx, seed=i)
    rec = {"i": i, "cat": cat, "prompt": prompt, "turn1": t1,
           "calc": CALC_RE.findall(t1), "gif": GIF_RE.findall(t1),
           "emits_result": bool(RESULT_RE.findall(t1)),
           "unclosed_calc": "<calc" in t1 and "</calc>" not in t1,
           "unclosed_gif": "<gif" in t1 and "</gif>" not in t1,
           "text_after_calc": ""}
    if rec["calc"]:
        after = t1.split("</calc>", 1)[1] if "</calc>" in t1 else ""
        rec["text_after_calc"] = after.strip()
        expr = rec["calc"][0]
        res = safe_eval(expr)
        rec["calc_result"] = res
        calc_part = t1.split("</calc>")[0] + "</calc>"
        ctx2 = ctx + tok.encode(calc_part).ids + [EOT, USER] + tok.encode(f"<result>{res}</result>").ids + [ASSISTANT]
        t2 = reply(ctx2, seed=i)
        rec["turn2"] = t2
        rec["turn2_calc"] = CALC_RE.findall(t2)
        rec["turn2_gif"] = GIF_RE.findall(t2)
    rows.append(rec)
    tag = ("CALC=" + rec["calc"][0] if rec["calc"] else "") + (" GIF=" + str(rec["gif"]) if rec["gif"] else "")
    print(f"[{i:3}|{cat:7}] {prompt[:38]:38} | {tag}", flush=True)

# ---- summary ----
def frac(pred):
    return sum(1 for r in rows if pred(r))

S = {
    "total": len(rows),
    "with_calc": frac(lambda r: r["calc"]),
    "with_gif": frac(lambda r: r["gif"]),
    "calc_by_cat": {c: frac(lambda r, c=c: r["cat"] == c and r["calc"]) for c in ["math", "drama", "general", "casual"]},
    "gif_by_cat": {c: frac(lambda r, c=c: r["cat"] == c and r["gif"]) for c in ["math", "drama", "general", "casual"]},
    "multi_gif": frac(lambda r: len(r["gif"]) > 1),
    "multi_calc": frac(lambda r: len(r["calc"]) > 1),
    "text_after_calc_nonempty": frac(lambda r: r.get("text_after_calc")),
    "model_emits_result_itself": frac(lambda r: r["emits_result"]),
    "unclosed_calc": frac(lambda r: r["unclosed_calc"]),
    "unclosed_gif": frac(lambda r: r["unclosed_gif"]),
    "turn2_chains_calc": frac(lambda r: r.get("turn2_calc")),
    "turn2_has_gif": frac(lambda r: r.get("turn2_gif")),
}
print("\n==== SUMMARY ====")
print(json.dumps(S, indent=2))
print("\n== sample CALC (turn1 -> result -> turn2) ==")
for r in [r for r in rows if r["calc"]][:8]:
    print(f"  Q: {r['prompt']}\n   t1: {r['turn1']}\n   {r['calc'][0]} = {r.get('calc_result')}\n   t2: {r.get('turn2')}\n")
print("== sample GIF ==")
for r in [r for r in rows if r["gif"]][:12]:
    src = "t1" if r["gif"] else "t2"
    print(f"  Q: {r['prompt']}\n   gif={r['gif']}  full: {r['turn1']}\n")
print("== gif phrases (all) ==")
allgifs = [g for r in rows for g in r["gif"]] + [g for r in rows for g in r.get("turn2_gif", [])]
print(" ", allgifs)

json.dump(rows, open("/tmp/v4_tool_analysis.json", "w"), indent=2, ensure_ascii=False)
print("\n[saved] /tmp/v4_tool_analysis.json")
