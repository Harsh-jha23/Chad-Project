"""Dedicated calculator-tool test: does v4 fire <calc>, is the expression RIGHT, and does it
use the <result> in a coherent reply? Runs the full multi-turn tool loop the runtime would.

    .venv/bin/python scripts/test_calc_v4.py [ckpt]
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
_argv = sys.argv; sys.argv = ["x"]      # neutralize argv so the import reads defaults
import test_sft_v2_100 as T             # reuse the exact model arch
import aux_gen as G                      # reuse the safe math evaluator
sys.argv = _argv

CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sft_base_to_v4_logs" / "out" / "best.pt"
USER, ASSISTANT, EOT = 2, 3, 0
import re
CALC = re.compile(r"<calc>(.+?)</calc>")

PROMPTS = [
 "2 plus 2 kitna hota hai", "256 + 789 batao", "23 times 7 kitna", "100 divided by 4",
 "45 aur 67 ka sum", "1000 - 333", "12 ka square", "7 multiplied by 8",
 "99 + 1", "ek chai 15 rupay, 4 chai ka kitna hua", "500 ko 5 logo me baat de",
 "20 percent of 5000", "15% of 200 nikal", "3 dozen kitne hote hain",
 "tip nikal 12.5 percent on 480", "144 ka square root",
]


@torch.no_grad()
def gen(ids, max_new=64, temp=0.7, top_p=0.9, rep=1.3):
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


if __name__ == "__main__":
    print(f"device {T.device} | ckpt {CKPT}")
    tok = Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json"))
    ck = torch.load(CKPT, map_location="cpu")
    cfg = SimpleNamespace(**ck["config"])
    model = T.Transformer(cfg)
    if cfg.tie_embeddings: model.lm_head.weight = model.tok_emb.weight
    model.load_state_dict(ck["model"], strict=True); model.to(T.device).eval()
    print(f"loaded iter {ck['iter_num']} | val {ck['best_val']:.3f}\n")

    fired = correct_fmt = 0
    for i, p in enumerate(PROMPTS):
        torch.manual_seed(100 + i)
        ids = [USER] + tok.encode(p).ids + [ASSISTANT]
        r1 = gen(ids)
        t1 = tok.decode(r1, skip_special_tokens=True)
        m = CALC.search(t1)
        if not m:
            print(f"[{p[:32]:32}] NO <calc>  -> {t1[:70]}")
            continue
        fired += 1
        expr = m.group(1).strip()
        val = G._safe(expr)
        correct_fmt += val is not None
        # feed the result back as a user turn, get the final reply (the runtime's job)
        if val is not None:
            ids2 = ids + r1 + [EOT, USER] + tok.encode(f"<result>{val}</result>").ids + [ASSISTANT]
            r2 = gen(ids2)
            reply = tok.decode(r2, skip_special_tokens=True)
        else:
            reply = "(unevaluable expr)"
        print(f"[{p[:32]:32}] <calc>{expr}</calc> = {val}  -> {reply[:60]}")
    n = len(PROMPTS)
    print(f"\nfired <calc>: {fired}/{n} | evaluable expr: {correct_fmt}/{n}")
    print("NOTE: eyeball whether each EXPR actually matches the question (100M transcription is the risk).")
