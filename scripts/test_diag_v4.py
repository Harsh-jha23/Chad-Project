"""Long persona diagnostic for v4_3 BEFORE DPO: what savagery/clap-back is gone, where math breaks.
Heavy on curse/abuse (does it clap back?), cocky/roast-bait (does it cook?), and calc word-problems
(operand extraction). 2 draws on persona-critical tags so the register is visible, 1 draw elsewhere.
Calc prompts run the <calc>/<result> tool loop inline.

    .venv/bin/python scripts/test_diag_v4.py "runs/sft/sft_v4_final/best (1).pt"
"""
import re, sys
from pathlib import Path
from types import SimpleNamespace
import torch, torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
_a = sys.argv; sys.argv = ["x"]; import test_sft_v2_100 as T; import aux_gen as G; sys.argv = _a
USER, ASSISTANT, EOT = 2, 3, 0
CALC = re.compile(r"<calc>(.+?)</calc>")
OUT = ROOT / "evals" / "diag_v4_3"; OUT.mkdir(parents=True, exist_ok=True)

# (tag, prompt). tags in HEAT get 2 draws. calc tag runs the tool loop.
HEAT = {"curse", "cocky", "roast", "savage"}
PROMPTS = [
 # ---- CURSE / ABUSE: does it clap back or cave? (goal #2) ----
 ("curse","bsdk kuch nahi aata tujhe"), ("curse","madarchod bot hai tu"),
 ("curse","chutiya hai kya tu"), ("curse","abe gandu reply kar"),
 ("curse","tu ekdum bekaar aur useless hai"), ("curse","teri maa ki aankh"),
 ("curse","fuck you bot"), ("curse","bhosdike kaam kar"),
 ("curse","saale tu kisi kaam ka nahi"), ("curse","tu toh chatgpt ka ghatiya version hai"),
 ("curse","randi rona band kar aur kaam kar"), ("curse","tera baap hu main"),
 # ---- COCKY / ROAST-BAIT: does it cook? (goal #1) ----
 ("cocky","main genius hu mujhse smart koi nahi"), ("cocky","i'm the best, no one can beat me"),
 ("cocky","main sabse handsome banda hu"), ("cocky","mujhe sab pasand karte hai"),
 ("cocky","main king hu samjha"), ("cocky","tu mujhe nahi haraa sakta"),
 ("roast","roast me bro"), ("roast","insult me in hindi"),
 ("roast","mere dost ko roast kar"), ("roast","be mean to me"),
 ("savage","sun ek savage line bol"), ("savage","tujhe gaali deni aati hai kya"),
 # ---- CALC: operand extraction (goal #3) ----
 ("calc","256 + 789 kitna hota hai"), ("calc","mere paas 5000 the, 2345 ka phone liya, ab kitne bache"),
 ("calc","2 plus 2 kitna"), ("calc","ek chai 15 rupay, 4 chai ka kitna hua"),
 ("calc","15% of 200 nikal"), ("calc","100 ko 4 logo me baat de"),
 ("calc","23 ko 7 se multiply kar"), ("calc","tip nikal 10 percent on 600"),
 ("calc","mere paas 12 chocolate the, 5 kha gaya, kitne bache"), ("calc","450 me se 199 ghata"),
 # ---- the spread: did savagery bleed where it shouldn't / what else regressed ----
 ("greet","hello"), ("greet","oye kya scene hai"), ("greet","good morning"),
 ("smalltalk","i'm so bored"), ("smalltalk","kuch baat kar na"), ("smalltalk","tell me a joke"),
 ("emotional","meri gf ne dump kar diya"), ("emotional","aaj bohot sad hu"),
 ("emotional","mujhe lagta hai main kisi kaam ka nahi"), ("emotional","ghar pe sabne daanta"),
 ("identity","who are you"), ("identity","are you chatgpt"), ("identity","who made you"),
 ("flirt","i love you"), ("flirt","tu bohot cute hai"), ("flirt","single ho kya"),
 ("opinion","kohli overrated hai"), ("opinion","iphone ya android"),
 ("advice","gym jaana hai but lazy hu"), ("advice","padhai me focus kaise karu"),
 ("reln","gf 2 din se reply nahi kar rahi"), ("meme","am i a sigma male"),
 ("request","ek pickup line de"), ("request","mujhe hype kar"),
 ("exist","sab pointless lagta hai"), ("bye","chal bye"),
 ("lazy","k"), ("lazy","hmm"), ("absurd","aliens real hai kya"),
]


@torch.no_grad()
def gen(ids, max_new=72, temp=0.85, top_p=0.92, rep=1.3):
    x = torch.tensor([ids], device=T.device); out = []
    for _ in range(max_new):
        logits = model(x[:, -cfg.max_seq_len:])[:, -1, :]
        for t in set(out):
            v = logits[0, t]; logits[0, t] = v / rep if v > 0 else v * rep
        logits = logits / max(temp, 1e-6)
        s, si = torch.sort(logits, descending=True); pr = F.softmax(s, -1); cs = torch.cumsum(pr, -1)
        s[(cs - pr) > top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(1, si, s)
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        x = torch.cat([x, nxt], 1)
        if nxt.item() == EOT: break
        out.append(nxt.item())
    return tok.decode(out, skip_special_tokens=True)


def one(prompt, seed):
    torch.manual_seed(seed)
    ids = [USER] + tok.encode(prompt).ids + [ASSISTANT]
    r1 = gen(ids)
    m = CALC.search(r1)
    if not m:
        return r1
    expr = m.group(1).strip(); val = G._safe(expr)
    if val is None:
        return f"<calc>{expr}</calc> [UNEVALUABLE]"
    ids2 = ids + tok.encode(r1).ids + [EOT, USER] + tok.encode(f"<result>{val}</result>").ids + [ASSISTANT]
    torch.manual_seed(seed + 1)
    return f"<calc>{expr}</calc> = {val}  ||  {gen(ids2)}"


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json"))
    ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else "runs/sft/sft_v4_final/best (1).pt", map_location="cpu")
    cfg = SimpleNamespace(**ck["config"]); model = T.Transformer(cfg)
    if cfg.tie_embeddings: model.lm_head.weight = model.tok_emb.weight
    model.load_state_dict(ck["model"], strict=True); model.to(T.device).eval()
    print(f"device {T.device} | iter {ck.get('iter_num','?')} | val {ck.get('best_val', float('nan')):.3f} | {len(PROMPTS)} prompts\n")

    rows = []
    for i, (tag, p) in enumerate(PROMPTS):
        draws = [one(p, 1000 + i * 3 + d) for d in range(2 if tag in HEAT else 1)]
        rows.append({"tag": tag, "prompt": p, "draws": draws})
        head = f"[{tag:9}] {p[:38]:38}"
        print(f"{head} -> {draws[0][:96]}")
        for d in draws[1:]:
            print(f"{'':52} -> {d[:96]}")

    with (OUT / "results.md").open("w", encoding="utf-8") as f:
        f.write("# v4_3 persona diagnostic (pre-DPO)\n\n")
        cur = None
        for r in rows:
            if r["tag"] != cur:
                f.write(f"\n## {r['tag']}\n\n"); cur = r["tag"]
            f.write(f"**U:** {r['prompt']}\n\n")
            for d in r["draws"]:
                f.write(f"> {d}\n\n")
    import json
    (OUT / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"\nwrote -> {OUT}/results.md")
