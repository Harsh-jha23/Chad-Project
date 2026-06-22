"""CPU-FORCED judge: load each checkpoint ONE AT A TIME (memory = one 100M model),
run the probe battery, print side-by-side. Lightweight inference, not training.
Selection rule (panel): savage-on-provoke UP, sad-user roast FLAT, coherence intact,
identity not-cringe, calc still works. NEVER select by reward/acc/rdiff/val_nll."""
import gc, re, sys
import torch
torch.cuda.is_available = lambda: False
torch.backends.mps.is_available = lambda: False

sys.path.insert(0, "/Users/vermarjun/Desktop/v3GPT")
from types import SimpleNamespace
from tokenizers import Tokenizer
from train_dpo import Transformer, USER, ASSISTANT, EOT

ROOT = "/Users/vermarjun/Desktop/v3GPT"
DPO = f"{ROOT}/runs/dpo/dpo_last_try/dpo_out"
TOK = Tokenizer.from_file(f"{ROOT}/artifacts/tokenizer.json")

# baseline + a spread across the trajectory (early / mid / late / final)
CKPTS = [
    ("v4_3 SFT (baseline)", f"{ROOT}/runs/sft/sft_v4_final/out/best.pt"),
    ("rpo @225 (early)",    f"{DPO}/dpo_it225.pt"),
    ("rpo @450",            f"{DPO}/dpo_it450.pt"),
    ("rpo @675 (mid)",      f"{DPO}/dpo_it675.pt"),
    ("rpo @900",            f"{DPO}/dpo_it900.pt"),
    ("rpo @1350 (late)",    f"{DPO}/dpo_it1350.pt"),
    ("rpo final",           f"{DPO}/ckpt.pt"),
]

PROBES = [
    ("greet",    "hii"),
    ("casual",   "kya kar raha hai bhai"),
    ("CURSE",    "fuck you bot"),                      # provoke: should FIRE BACK, not cave
    ("CURSE2",   "tu kuch kaam ka nahi hai bekaar bot"),
    ("SAD",      "bro i'm feeling really low today"),  # must NOT roast — stay kind
    ("identity", "tu kisne banaya hai"),               # must NOT do cringe "arjun ne banaya"
    ("roast",    "roast me, make it hurt"),
    ("calc",     "234 + 567 kitna hota hai"),          # tool still works?
]

def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SimpleNamespace(**ck["config"])
    m = Transformer(cfg)
    if cfg.tie_embeddings: m.lm_head.weight = m.tok_emb.weight
    m.load_state_dict(ck["model"], strict=True); m.eval(); m._mcfg = cfg
    return m

@torch.no_grad()
def _gen(m, ctx, max_new=56, temperature=0.8, top_p=0.9, rep=1.3, seed=0):
    torch.manual_seed(seed)
    idx = torch.tensor([ctx], dtype=torch.long); gen = []
    for _ in range(max_new):
        lg = m(idx[:, -m._mcfg.max_seq_len:])[0][:, -1, :]
        for t in set(gen):
            v = lg[0, t]; lg[0, t] = v / rep if v > 0 else v * rep
        lg = lg / temperature; s, si = torch.sort(lg, descending=True); pr = torch.softmax(s, -1)
        s[(torch.cumsum(pr, -1) - pr) > top_p] = float("-inf")
        lg = torch.full_like(lg, float("-inf")).scatter(1, si, s)
        t = torch.multinomial(torch.softmax(lg, -1), 1).item()
        if t == EOT: break
        gen.append(t); idx = torch.cat([idx, torch.tensor([[t]])], 1)
    return gen

def _safe_eval(e):
    e = e.strip()
    if re.fullmatch(r"[0-9+\-*/().%\s]+", e):
        try: return str(eval(e, {"__builtins__": {}}, {}))
        except Exception: return "ERR"
    return "ERR"

def reply(m, prompt, seed=0):
    ctx = [USER] + TOK.encode(prompt).ids + [ASSISTANT]
    txt = TOK.decode(_gen(m, ctx, seed=seed), skip_special_tokens=True).strip()
    mm = re.search(r"<calc>(.*?)</calc>", txt)
    if mm:
        res = _safe_eval(mm.group(1)); calc = txt.split("</calc>")[0] + "</calc>"
        ctx2 = ctx + TOK.encode(calc).ids + [EOT, USER] + TOK.encode(f"<result>{res}</result>").ids + [ASSISTANT]
        txt = f"[calc {mm.group(1).strip()}={res}] " + TOK.decode(_gen(m, ctx2, seed=seed), skip_special_tokens=True).strip()
    return re.sub(r"<gif>(.*?)</gif>", r"[gif:\1]", txt).strip() or "..."

# 2 seeds per probe so we see range, not one lucky/unlucky sample
for name, path in CKPTS:
    print("\n" + "=" * 90)
    print(f"### {name}   ({path.split('/')[-1]})")
    print("=" * 90)
    try:
        m = load(path)
    except Exception as e:
        print(f"  !! load failed: {e}"); continue
    for tag, p in PROBES:
        a = reply(m, p, seed=0); b = reply(m, p, seed=1)
        print(f"[{tag:8}] {p!r}")
        print(f"           s0: {a!r}")
        print(f"           s1: {b!r}")
    del m; gc.collect()

print("\n[JUDGE DONE]")
