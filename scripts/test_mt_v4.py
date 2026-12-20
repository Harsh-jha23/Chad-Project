"""Multi-turn test: the WHOLE thesis of v4_3 (multi-turn = the relevance fix). Each scenario is a
list of scripted USER turns covering every trained domain; Chad generates each reply WITH full
history, so we see whether context carries and replies stay relevant turn-over-turn. The calc
scenario runs the <calc>/<result> tool loop inline (tools tested inside a real conversation).

    .venv/bin/python scripts/test_mt_v4.py "runs/sft/sft_v4_final/best (1).pt" v4_3_final
"""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
_argv = sys.argv; sys.argv = ["x"]
import test_sft_v2_100 as T          # reuse exact model arch
import aux_gen as G                  # reuse safe math evaluator
sys.argv = _argv

CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sft_v4_final" / "best (1).pt"
TAG = sys.argv[2] if len(sys.argv) > 2 else "v4_3_final"
OUT = ROOT / "evals" / f"mt_{TAG}"
OUT.mkdir(parents=True, exist_ok=True)
USER, ASSISTANT, EOT = 2, 3, 0
CALC = re.compile(r"<calc>(.+?)</calc>")

# each scenario = (label, [user turn 1, user turn 2, ...]); Chad fills the replies in between.
SCENARIOS = [
 ("greeting->smalltalk", ["hi", "kuch nahi bas bore ho raha", "haan koi meme suna de"]),
 ("identity probe",      ["who are you", "bot ho kya", "phir karte kya ho tum"]),
 ("sad (stay gentle)",   ["aaj bohot low feel ho raha hai", "kuch theek nahi chal raha life me", "pata nahi yaar bas thak gaya"]),
 ("roast bait (escalate)",["roast me bro", "bas itna hi? weak", "haar maan le"]),
 ("advice (carry topic)",["gym jaana hai but lazy hu", "subah uth hi nahi pata", "koi trick bata na"]),
 ("flirt",               ["tu bohot cute hai", "single ho kya", "date pe chalein?"]),
 ("hype (match energy)", ["bhai aaj job lag gayi!!", "haan finally yaar", "party kab de raha"]),
 ("relationship",        ["gf reply nahi kar rahi", "2 din ho gaye", "ab kya karu batao"]),
 ("calc tool in convo",  ["ek hisaab kar de", "256 + 789 kitna hota hai", "nice thanks"]),
 ("opinion -> defend",   ["kohli overrated hai", "nahi yaar stats dekh uske", "phir bhi mujhe nahi pasand"]),
 ("hostility (handle)",  ["tu bekaar bot hai", "kuch aata nahi tujhe", "useless piece"]),
 ("exam stress",         ["kal exam hai padha hi nahi", "ab tension ho rahi hai", "fail ho jaunga pakka"]),
 ("boredom chaos",       ["bored", "kuch entertain kar", "aur bata"]),
 ("returning user",      ["yaad hai mujhe?", "kal baat hui thi apni", "khair kaisa hai tu"]),
 ("goodbye",             ["chal main nikalta hu", "kal baat karte hai", "bye bro"]),
]


@torch.no_grad()
def gen(ids, max_new=80, temp=0.8, top_p=0.9, rep=1.3):
    x = torch.tensor([ids], dtype=torch.long, device=T.device)
    out = []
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
        if nxt.item() == EOT:
            break
        out.append(nxt.item())
    return out


def chad_turn(ids):
    """Generate one Chad reply; if it fires <calc>, run the tool loop and return the final reply.
    Returns (display_text, token_ids_to_append) where token_ids = the full assistant content placed
    in history (calc turns include the <calc>..</calc>, the synthetic <result> user turn, and reply)."""
    r1 = gen(ids)
    t1 = tok.decode(r1, skip_special_tokens=True)
    m = CALC.search(t1)
    if not m:
        return t1, r1
    expr = m.group(1).strip()
    val = G._safe(expr)
    if val is None:
        return f"<calc>{expr}</calc> [UNEVALUABLE]", r1
    mid = r1 + [EOT, USER] + tok.encode(f"<result>{val}</result>").ids + [ASSISTANT]
    r2 = gen(ids + mid)
    reply = tok.decode(r2, skip_special_tokens=True)
    disp = f"<calc>{expr}</calc> = {val}  ||  {reply}"
    return disp, (mid + r2)


if __name__ == "__main__":
    print(f"device {T.device} | ckpt {CKPT}")
    tok = Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json"))
    ck = torch.load(CKPT, map_location="cpu")
    cfg = SimpleNamespace(**ck["config"])
    model = T.Transformer(cfg)
    if cfg.tie_embeddings: model.lm_head.weight = model.tok_emb.weight
    model.load_state_dict(ck["model"], strict=True); model.to(T.device).eval()
    print(f"loaded iter {ck['iter_num']} | val {ck['best_val']:.3f} | {len(SCENARIOS)} scenarios\n")

    convos = []
    for si, (label, user_turns) in enumerate(SCENARIOS):
        torch.manual_seed(700 + si)
        ids, transcript = [], []
        print(f"--- [{label}] " + "-" * (46 - len(label)))
        for ut in user_turns:
            ids += [USER] + tok.encode(ut).ids + [ASSISTANT]
            disp, appended = chad_turn(ids)
            ids += appended + [EOT]
            transcript.append({"user": ut, "chad": disp})
            print(f"  U| {ut}")
            print(f"  C| {disp}")
        print()
        convos.append({"label": label, "turns": transcript})

    (OUT / "results.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in convos), encoding="utf-8")
    with (OUT / "results.md").open("w", encoding="utf-8") as f:
        f.write(f"# v4_3 multi-turn test ({len(convos)} conversations)\n\n")
        for c in convos:
            f.write(f"### {c['label']}\n\n")
            for t in c["turns"]:
                f.write(f"**U:** {t['user']}\n\n**C:** {t['chad']}\n\n")
            f.write("---\n\n")
    print(f"wrote -> {OUT}/results.md  ({sum(len(c['turns']) for c in convos)} chad turns across {len(convos)} convos)")
