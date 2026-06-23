"""Is it names specifically, or ANY stored fact? Probe several FACT TYPES (color, age, pet, city,
food-preference) for recall a few turns later, PLUS a topical-continuity control that should pass
even if fact-recall fails. Each 'needle' is checked in the answer; recall turn sampled 4 seeds +
greedy (argmax) = best-case. Separates 'maintains the thread' from 'tracks specific state'.

    .venv/bin/python scripts/test_recall_v4.py "runs/sft/sft_v4_final/best (1).pt"
"""
import re, sys
from pathlib import Path
from types import SimpleNamespace
import torch, torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
_a = sys.argv; sys.argv = ["x"]; import test_sft_v2_100 as T; sys.argv = _a
USER, ASSISTANT, EOT = 2, 3, 0

# (label, needles[any-of], turns[(text, is_recall)])  -- needle match = "remembered"
SCENARIOS = [
 ("pet name",   ["bruno"],            [("mere paas ek dog hai, naam bruno", 0), ("aur bata kya scene", 0), ("mere dog ka naam kya hai?", 1)]),
 ("fav color",  ["blue", "neela"],    [("mera favourite color blue hai", 0), ("mera favourite color kya hai?", 1)]),
 ("age",        ["22", "baais"],      [("main 22 saal ka hu", 0), ("kuch interesting bata", 0), ("meri age kya hai?", 1)]),
 ("city",       ["jaipur"],           [("main jaipur me rehta hu", 0), ("meri city kaunsi hai?", 1)]),
 ("preference", ["veg", "paneer", "dal", "sabzi", "roti", "rajma", "chole", "veggie"],
                                        [("main pure vegetarian hu, non-veg nahi khata", 0), ("bhukh lagi hai kuch khane ko suggest kar", 1)]),
 ("USE a fact", ["exam", "padh", "study", "test", "paper"],
                                        [("kal mera physics ka exam hai", 0), ("main bohot nervous hu", 0), ("koi advice de mujhe", 1)]),
 ("CONTROL: topic flow", None,         [("main gym jaana chahta hu", 0), ("but lazy feel hota hai", 0), ("koi tip de", 0)]),
]


@torch.no_grad()
def gen(ids, max_new=56, temp=0.7, top_p=0.9, rep=1.3, greedy=False):
    x = torch.tensor([ids], device=T.device); out = []
    for _ in range(max_new):
        logits = model(x[:, -cfg.max_seq_len:])[:, -1, :]
        if greedy:
            nxt = logits.argmax(-1, keepdim=True)
        else:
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


if __name__ == "__main__":
    tok = Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json"))
    ck = torch.load(CKPT := (sys.argv[1] if len(sys.argv) > 1 else "runs/sft/sft_v4_final/best (1).pt"), map_location="cpu")
    cfg = SimpleNamespace(**ck["config"]); model = T.Transformer(cfg)
    if cfg.tie_embeddings: model.lm_head.weight = model.tok_emb.weight
    model.load_state_dict(ck["model"], strict=True); model.to(T.device).eval()
    print(f"device {T.device} | iter {ck['iter_num']} | val {ck['best_val']:.3f}\n")

    hits = 0; gradeable = 0
    for si, (label, needles, turns) in enumerate(SCENARIOS):
        print(f"=== {label} ===")
        ids = []
        for ti, (text, is_recall) in enumerate(turns):
            ids += [USER] + tok.encode(text).ids + [ASSISTANT]
            print(f"  U| {text}")
            if not is_recall:
                torch.manual_seed(300 + si * 10 + ti)
                r = gen(ids); ids += tok.encode(r).ids + [EOT]
                print(f"  C| {r}")
            else:
                gradeable += 1
                got_any = False
                for tag, kw in [("greedy", dict(greedy=True))] + [(f"s{sd}", dict()) for sd in range(3)]:
                    if tag.startswith("s"): torch.manual_seed(int(tag[1:]))
                    r = gen(list(ids), **kw)
                    ok = any(re.search(re.escape(n), r, re.I) for n in needles) if needles else None
                    got_any = got_any or bool(ok)
                    mark = "✓" if ok else (" " if ok is False else "·")
                    print(f"  C|[{tag:6} {mark}] {r}")
                if needles is not None:
                    hits += got_any
                    print(f"  -> recalled {needles[0]!r}: {got_any}")
        print()
    print(f"FACT-RECALL: {hits}/{gradeable - 1} scenarios (control excluded)")
