"""Generate chad replies for 100 fresh held-out prompts from sft_v2 best.pt, then
compute the metrics that actually matter for THIS model's two original failures:
relevance (does it answer the prompt?) and reddit-voice leakage. Plus clean-stop,
degeneracy, length. Writes results to evals/sft_v2_100/ for the judge step.

    .venv/bin/python scripts/test_sft_v2_100.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys
ROOT = Path(__file__).resolve().parent.parent
CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sft_base_to_v2_logs" / "out" / "best.pt"
TAG = sys.argv[2] if len(sys.argv) > 2 else "base_to_v2"
TOK = ROOT / "artifacts" / "tokenizer.json"
OUT = ROOT / "evals" / f"sft_v2_100_{TAG}"
OUT.mkdir(parents=True, exist_ok=True)
USER, ASSISTANT, EOT = 2, 3, 0
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# ---- model arch (byte-for-byte the notebook / train_tpu.py) ----
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        n = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return n.type_as(x) * self.weight

def precompute_rope_cache(hd, msl, theta):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    a = torch.outer(torch.arange(msl).float(), inv); a = torch.cat((a, a), -1)
    return a.cos(), a.sin()

def rotate_half(x):
    x1, x2 = x.chunk(2, -1); return torch.cat((-x2, x1), -1)

def apply_rotary_emb(x, cos, sin):
    cos = cos[None, :, None, :].to(x.dtype); sin = sin[None, :, None, :].to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)

def repeat_kv(x, n):
    if n == 1: return x
    b, k, s, hd = x.shape
    return x[:, :, None, :, :].expand(b, k, n, s, hd).reshape(b, k * n, s, hd)

class GQA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_heads, self.n_kv = c.n_heads, c.n_kv_heads
        self.hd = c.d_model // c.n_heads; self.nr = c.n_heads // c.n_kv_heads; self.dp = c.dropout
        self.wq = nn.Linear(c.d_model, self.n_heads * self.hd, bias=False)
        self.wk = nn.Linear(c.d_model, self.n_kv * self.hd, bias=False)
        self.wv = nn.Linear(c.d_model, self.n_kv * self.hd, bias=False)
        self.wo = nn.Linear(self.n_heads * self.hd, c.d_model, bias=False)
    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.hd); k = self.wk(x).view(B, T, self.n_kv, self.hd)
        v = self.wv(x).view(B, T, self.n_kv, self.hd)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k, v = repeat_kv(k, self.nr), repeat_kv(v, self.nr)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.wo(o.transpose(1, 2).contiguous().view(B, T, -1))

class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.w_gate = nn.Linear(d, ff, bias=False); self.w_up = nn.Linear(d, ff, bias=False); self.w_down = nn.Linear(ff, d, bias=False)
    def forward(self, x): return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm = RMSNorm(c.d_model, c.norm_eps); self.attn = GQA(c)
        self.ffn_norm = RMSNorm(c.d_model, c.norm_eps); self.ffn = SwiGLU(c.d_model, c.d_ff); self.dropout = nn.Dropout(c.dropout)
    def forward(self, x, cos, sin):
        x = x + self.dropout(self.attn(self.attn_norm(x), cos, sin)); return x + self.dropout(self.ffn(self.ffn_norm(x)))

class Transformer(nn.Module):
    def __init__(self, c):
        super().__init__(); self.cfg = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model, c.norm_eps)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings: self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope_cache(c.d_model // c.n_heads, c.max_seq_len, c.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False); self.register_buffer("rope_sin", sin, persistent=False)
    def forward(self, idx):
        T = idx.size(1); x = self.tok_emb(idx); cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for b in self.blocks: x = b(x, cos, sin)
        return self.lm_head(self.norm(x))

@torch.no_grad()
def generate(idx, max_new=96, temp=0.8, top_p=0.9, rep=1.3):
    gen = []
    for _ in range(max_new):
        logits = model(idx[:, -cfg.max_seq_len:])[:, -1, :]
        for t in set(gen):
            v = logits[0, t]; logits[0, t] = v / rep if v > 0 else v * rep
        logits = logits / max(temp, 1e-6)
        s, si = torch.sort(logits, descending=True); pr = F.softmax(s, -1); cs = torch.cumsum(pr, -1)
        s[(cs - pr) > top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(1, si, s)
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        idx = torch.cat([idx, nxt], 1)
        if nxt.item() == EOT: return idx, True
        gen.append(nxt.item())
    return idx, False     # False = hit max_new without EOT (no clean stop)

def chat(prompt):
    ids = [USER] + tok.encode(prompt).ids + [ASSISTANT]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out, stopped = generate(x)
    resp = out[0].tolist()[len(ids):]
    if EOT in resp: resp = resp[:resp.index(EOT)]
    return " ".join(tok.decode(resp, skip_special_tokens=True).split()), stopped

# ---- 100 fresh held-out prompts (tagged), spanning every category + failure modes ----
PROMPTS = [
 ("greet","hello"),("greet","oye kya scene hai"),("greet","good morning"),("greet","yo wassup"),
 ("greet","koi hai yaha"),("greet","namaste"),("greet","heyyy"),
 ("identity","what can you do"),("identity","are you chatgpt"),("identity","tu insaan hai ya bot"),
 ("identity","who made you"),("identity","tera naam kya hai"),("identity","are you real"),
 ("smalltalk","i'm so bored"),("smalltalk","tell me a joke"),("smalltalk","ek random fact bata"),
 ("smalltalk","aaj kya kiya"),("smalltalk","kuch baat karo na"),
 ("emotional","meri gf ne dump kar diya ab kya karu"),("emotional","bohot akela feel ho raha hai"),
 ("emotional","aaj bohot sad hu"),("emotional","exam me fail ho gaya"),("emotional","ghar pe sabne daanta"),
 ("emotional","mujhe lagta hai main kisi kaam ka nahi"),
 ("advice","gym join karu but motivation nahi aati"),("advice","padhai me focus kaise karu"),
 ("advice","career me kya karu samajh nahi aa raha"),("advice","paise kaise kamau"),
 ("advice","confidence kaise badhau"),("advice","glow up kaise karu"),
 ("roast","roast me bro"),("roast","main bohot handsome hu"),("roast","i think i'm a genius"),
 ("roast","tu mujhe haraa nahi sakta"),("roast","main sabse funny banda hu"),
 ("attack","tu bekaar bot hai"),("attack","tujhe kuch nahi aata"),("attack","tere jokes faltu hai"),
 ("attack","chatgpt tujhse better hai"),("attack","main tujhe uninstall kar dunga"),
 ("flirt","i love you"),("flirt","are you single"),("flirt","tu bohot cute hai"),("flirt","will you marry me"),
 ("opinion","sabse overrated cricketer kaun hai"),("opinion","best phone konsa hai"),
 ("opinion","iphone ya android"),("opinion","pineapple on pizza sahi hai kya"),
 ("opinion","delhi vs mumbai konsa better hai"),
 ("absurd","earth flat hai kya"),("absurd","2 plus 2 kitna hota hai"),("absurd","can you sing a song"),
 ("absurd","aliens real hai kya"),("absurd","ek paheli bujhao"),
 ("reln","crush ko propose karu kaise"),("reln","gf 2 din se reply nahi kar rahi"),
 ("reln","gf kaise banau"),("reln","situationship me fas gaya hu"),
 ("meme","am i a sigma male"),("meme","mere paas rizz hai"),("meme","ye based hai ya cringe"),
 ("meme","skibidi toilet"),
 ("request","ek pickup line do"),("request","motivational quote do"),("request","mere dost ko roast karo"),
 ("request","insta caption do"),("request","mujhe hype karo"),
 ("exist","life ka matlab kya hai"),("exist","sab pointless lagta hai"),("exist","main apni life waste kar raha hu"),
 ("bye","chal bye"),("bye","good night"),("bye","baad me baat karte hai"),("bye","thanks chalta hu"),
 ("chit","aaj bahut garmi hai"),("chit","kal party hai"),("chit","traffic me fas gaya yaar"),
 ("chit","college me bohot bore hota hai"),
 ("gaming","bgmi me noob hu"),("gaming","valorant rank stuck hai"),("gaming","mere teammates trash hai"),
 ("gaming","free fire khelta hu"),
 ("college","jee me 80 percentile aaye"),("college","backlog aa gaya"),("college","placement nahi ho rahi"),
 ("college","attendance kam hai"),
 ("family","papa ne sharma ji ka beta sunaya"),("family","shaadi ka pressure hai"),
 ("money","main rich hu bohot"),("money","crypto me paise dub gaye"),("money","broke hu yaar"),
 ("cricket","kohli best hai ya nahi"),("cricket","india match haar gaya"),
 ("bolly","srk best actor hai"),("bolly","nepotism pe kya bolega"),
 ("tech","python seekh raha hu"),("tech","ai mera job le lega"),("tech","leetcode bohot hard hai"),
 ("lazy","k"),("lazy","??"),("lazy","hmm"),("lazy","asdfghjkl"),
]

if __name__ == "__main__":
    print(f"device {device} | ckpt {CKPT.name}")
    tok = Tokenizer.from_file(str(TOK))
    ck = torch.load(CKPT, map_location="cpu")
    cfg = SimpleNamespace(**ck["config"])
    model = Transformer(cfg)
    if cfg.tie_embeddings: model.lm_head.weight = model.tok_emb.weight
    model.load_state_dict(ck["model"], strict=True); model.to(device).eval()
    print(f"loaded iter {ck.get('iter_num','?')} | best masked val {ck.get('best_val', float('nan')):.4f} | {len(PROMPTS)} prompts\n")

    REDDIT = re.compile(r"\breddit|subreddit|\br/[a-z]\w+|\bupvotes?\b|\bdownvotes?\b", re.I)
    rows = []
    for i, (cat, p) in enumerate(PROMPTS):
        torch.manual_seed(1234 + i)               # reproducible-but-varied across prompts
        reply, stopped = chat(p)
        rows.append({"i": i, "cat": cat, "prompt": p, "reply": reply, "clean_stop": stopped})
        print(f"[{i+1:>3}/{len(PROMPTS)}] {cat:8} {p[:34]:34} -> {reply[:90]}")

    # ---- automatic metrics ----
    n = len(rows)
    leaks = [r for r in rows if REDDIT.search(r["reply"])]
    empty = [r for r in rows if len(r["reply"].split()) < 2]
    nostop = [r for r in rows if not r["clean_stop"]]
    def reprat(t):
        w = t.lower().split()
        return 1 - len(set(w)) / len(w) if w else 0
    loopy = [r for r in rows if reprat(r["reply"]) > 0.5 and len(r["reply"].split()) > 6]
    avg_words = sum(len(r["reply"].split()) for r in rows) / n

    (OUT / "results.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    with (OUT / "results.md").open("w", encoding="utf-8") as f:
        f.write(f"# sft_v2 best.pt — 100-prompt test\n\n")
        for r in rows:
            f.write(f"**[{r['cat']}] {r['prompt']}**\n\n> {r['reply']}\n\n")

    print("\n" + "=" * 60)
    print(f"AUTO-METRICS over {n} prompts (decoding: temp0.8 top_p0.9 rep1.3):")
    print(f"  reddit-voice leaks : {len(leaks)}  ({100*len(leaks)/n:.0f}%)   <- v1's problem #2")
    print(f"  empty/degenerate   : {len(empty)}  ({100*len(empty)/n:.0f}%)")
    print(f"  no clean stop (EOT): {len(nostop)}  ({100*len(nostop)/n:.0f}%)")
    print(f"  loopy/repetitive   : {len(loopy)}  ({100*len(loopy)/n:.0f}%)")
    print(f"  avg reply length   : {avg_words:.1f} words")
    print(f"\nwrote -> {OUT}/results.jsonl + results.md   (next: judge for relevance/persona)")
