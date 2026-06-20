#!/usr/bin/env python3
"""A/B: SFT v2 (pure persona) vs SFT v3 (78% general csv + 22% roast) on the same prompts.
Throwaway. Reuses the model code from _eval_v3_independent."""
import importlib.util, sys
from pathlib import Path
from types import SimpleNamespace
import math, torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("_e3", ROOT / "scripts" / "_eval_v3_independent.py")
# import the classes/funcs only — guard the battery run
src = (ROOT / "scripts" / "_eval_v3_independent.py").read_text()
src = src.split("battery = {")[0]  # drop the run section
mod = type(sys)("_e3"); mod.__dict__["__file__"] = str(ROOT / "scripts" / "_eval_v3_independent.py")
exec(compile(src, "_e3", "exec"), mod.__dict__)

from tokenizers import Tokenizer
tok = mod.tok
USER, ASSISTANT, EOT = 2, 3, 0

def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu")
    cfg = SimpleNamespace(**ck["config"])
    m = mod.Transformer(cfg)
    if cfg.tie_embeddings: m.lm_head.weight = m.tok_emb.weight
    m.load_state_dict(ck["model"], strict=True); m.to(mod.device).eval()
    return m, cfg, ck["best_val"]

@torch.no_grad()
def gen(m, cfg, prompt, temp=0.8, top_p=0.9, rep=1.3, seed=1, max_new=80):
    torch.manual_seed(seed)
    ids = [USER] + tok.encode(prompt).ids + [ASSISTANT]
    idx = torch.tensor([ids], dtype=torch.long, device=mod.device)
    g = []
    for _ in range(max_new):
        logits = m(idx[:, -cfg.max_seq_len:])[:, -1, :]
        for t in set(g):
            v = logits[0, t]; logits[0, t] = v / rep if v > 0 else v * rep
        logits = logits / temp
        sl, si = torch.sort(logits, descending=True)
        p = F.softmax(sl, -1); cs = torch.cumsum(p, -1); sl[(cs - p) > top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(1, si, sl)
        nxt = torch.multinomial(F.softmax(logits, -1), 1); idx = torch.cat([idx, nxt], 1)
        if nxt.item() == EOT: break
        g.append(nxt.item())
    if EOT in g: g = g[:g.index(EOT)]
    return " ".join(tok.decode(g, skip_special_tokens=True).split())

m2, c2, v2val = load(ROOT / "runs/sft/sft_base_to_v2_logs/out/best.pt")
m3, c3, v3val = load(ROOT / "runs/sft/sft_base_to_v3_logs/out/best.pt")
print(f"v2 best_val {v2val:.4f} (ppl {math.exp(v2val):.1f})  |  v3 best_val {v3val:.4f} (ppl {math.exp(v3val):.1f})")

prompts = [
    "what is 2+10?", "capital of France kya hai?", "who wrote ramayana?",
    "how do I study for exams", "I feel really low today",
    "tu kitna unfunny hai bhai", "roast me",
    "meri gf ne dump kar diya, ab kya karu", "tell me a short story", "hi",
]
for p in prompts:
    print("\n" + "=" * 78); print("USER:", p)
    print("  V2:", gen(m2, c2, p, seed=1))
    print("  V3:", gen(m3, c3, p, seed=1))
print("\nDONE")
