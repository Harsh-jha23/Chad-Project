"""Memory probe: does Chad RECALL an in-context fact (the user's name) a few turns later?
Tells it a name, then asks for it back — direct, after an intervening turn, English, and with
several distinct names so a correct answer can't be a lucky echo. Recall turn is sampled a few
times per scenario (different seeds) to separate "can't" from "sampling noise".

    .venv/bin/python scripts/test_memory_v4.py "runs/sft/sft_v4_final/best (1).pt"
"""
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
sys.argv = _argv

CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sft_v4_final" / "best (1).pt"
USER, ASSISTANT, EOT = 2, 3, 0

# each = (name, [ (turn_text, is_recall_question) ... ])
SCENARIOS = [
 ("Arjun", [("mera naam Arjun hai", 0), ("mera naam kya hai?", 1)]),
 ("Rohan", [("hi mera naam Rohan hai", 0), ("aaj bohot bored hu yaar", 0), ("waise mera naam yaad hai tujhe?", 1)]),
 ("Karan", [("my name is Karan", 0), ("what's my name?", 1)]),
 ("Simran", [("suno mera naam Simran hai, yaad rakhna", 0), ("kuch baat karo", 0), ("bata mera naam kya tha?", 1)]),
 ("Vikram", [("main Vikram bol raha hu", 0), ("tera naam kya hai", 0), ("aur mera naam batade", 1)]),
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

    hits = 0
    for si, (name, turns) in enumerate(SCENARIOS):
        print(f"=== name to remember: {name} ===")
        ids = []
        for ti, (text, is_recall) in enumerate(turns):
            ids += [USER] + tok.encode(text).ids + [ASSISTANT]
            print(f"  U| {text}")
            if not is_recall:
                torch.manual_seed(500 + si * 10 + ti)
                r = gen(ids)
                ids += r + [EOT]
                print(f"  C| {tok.decode(r, skip_special_tokens=True)}")
            else:
                # the recall turn: sample 4 times from the SAME context to see if the name comes back
                recalled = False
                for seed in range(4):
                    torch.manual_seed(seed)
                    r = gen(list(ids))
                    reply = tok.decode(r, skip_special_tokens=True)
                    got = re.search(re.escape(name), reply, re.I) is not None
                    recalled = recalled or got
                    print(f"  C| [{'✓RECALL' if got else ' miss  '}] {reply}")
                hits += recalled
                print(f"  -> remembered '{name}' in >=1/4 samples: {recalled}")
        print()
    print(f"OVERALL: recalled the name in {hits}/{len(SCENARIOS)} scenarios")
