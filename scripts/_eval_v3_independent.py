#!/usr/bin/env python3
"""Independent eval of the SFT v3 model — wide prompt battery, multiple samples.
Throwaway harness (scripts/_eval_v3_independent.py). Mirrors the inference notebook's
model + decode exactly. Run: .venv/bin/python scripts/_eval_v3_independent.py
"""
import math
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "sft_base_to_v3_logs" / "out" / "best.pt"
TOK = ROOT / "artifacts" / "tokenizer.json"
device = "mps" if torch.backends.mps.is_available() else "cpu"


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
    def __init__(s, c):
        super().__init__()
        s.n_heads, s.n_kv_heads = c.n_heads, c.n_kv_heads
        s.head_dim = c.d_model // c.n_heads; s.n_rep = c.n_heads // c.n_kv_heads; s.dropout_p = c.dropout
        s.wq = nn.Linear(c.d_model, s.n_heads * s.head_dim, bias=False)
        s.wk = nn.Linear(c.d_model, s.n_kv_heads * s.head_dim, bias=False)
        s.wv = nn.Linear(c.d_model, s.n_kv_heads * s.head_dim, bias=False)
        s.wo = nn.Linear(s.n_heads * s.head_dim, c.d_model, bias=False)
    def forward(s, x, cos, sin):
        B, T, _ = x.shape
        q = s.wq(x).view(B, T, s.n_heads, s.head_dim)
        k = s.wk(x).view(B, T, s.n_kv_heads, s.head_dim)
        v = s.wv(x).view(B, T, s.n_kv_heads, s.head_dim)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k, v = repeat_kv(k, s.n_rep), repeat_kv(v, s.n_rep)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return s.wo(o.transpose(1, 2).contiguous().view(B, T, -1))

class SwiGLU(nn.Module):
    def __init__(s, d, f):
        super().__init__()
        s.w_gate = nn.Linear(d, f, bias=False); s.w_up = nn.Linear(d, f, bias=False); s.w_down = nn.Linear(f, d, bias=False)
    def forward(s, x): return s.w_down(F.silu(s.w_gate(x)) * s.w_up(x))

class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.attn_norm = RMSNorm(c.d_model, c.norm_eps); s.attn = GQA(c)
        s.ffn_norm = RMSNorm(c.d_model, c.norm_eps); s.ffn = SwiGLU(c.d_model, c.d_ff); s.dropout = nn.Dropout(c.dropout)
    def forward(s, x, cos, sin):
        x = x + s.dropout(s.attn(s.attn_norm(x), cos, sin)); return x + s.dropout(s.ffn(s.ffn_norm(x)))

class Transformer(nn.Module):
    def __init__(s, c):
        super().__init__(); s.cfg = c
        s.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        s.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        s.norm = RMSNorm(c.d_model, c.norm_eps); s.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings: s.lm_head.weight = s.tok_emb.weight
        cos, sin = precompute_rope_cache(c.d_model // c.n_heads, c.max_seq_len, c.rope_theta)
        s.register_buffer("rope_cos", cos, persistent=False); s.register_buffer("rope_sin", sin, persistent=False)
    def forward(s, idx):
        T = idx.size(1); x = s.tok_emb(idx); cos, sin = s.rope_cos[:T], s.rope_sin[:T]
        for b in s.blocks: x = b(x, cos, sin)
        return s.lm_head(s.norm(x))

from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(TOK))
ck = torch.load(CKPT, map_location="cpu")
cfg = SimpleNamespace(**ck["config"])
print(f"ckpt iter {ck['iter_num']:,} | best masked val {ck['best_val']:.4f} (ppl {math.exp(ck['best_val']):.1f})")
model = Transformer(cfg)
if cfg.tie_embeddings: model.lm_head.weight = model.tok_emb.weight
model.load_state_dict(ck["model"], strict=True); model.to(device).eval()

USER, ASSISTANT, EOT = 2, 3, 0

@torch.no_grad()
def generate(idx, max_new=80, temp=0.8, top_p=0.9, rep=1.3, seed=None):
    if seed is not None: torch.manual_seed(seed)
    gen = []
    for _ in range(max_new):
        logits = model(idx[:, -cfg.max_seq_len:])[:, -1, :]
        for t in set(gen):
            v = logits[0, t]; logits[0, t] = v / rep if v > 0 else v * rep
        logits = logits / max(temp, 1e-6)
        if top_p:
            sl, si = torch.sort(logits, descending=True)
            p = F.softmax(sl, -1); cs = torch.cumsum(p, -1)
            sl[(cs - p) > top_p] = float("-inf")
            logits = torch.full_like(logits, float("-inf")).scatter(1, si, sl)
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        idx = torch.cat([idx, nxt], 1)
        if nxt.item() == EOT: break
        gen.append(nxt.item())
    return idx

def chat(prompt, temp=0.8, seed=None, max_new=80):
    ids = [USER] + tok.encode(prompt).ids + [ASSISTANT]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate(x, max_new=max_new, temp=temp, seed=seed)
    r = out[0].tolist()[len(ids):]
    if EOT in r: r = r[:r.index(EOT)]
    return " ".join(tok.decode(r, skip_special_tokens=True).split())

battery = {
    "FACTUAL / does it actually answer": [
        "what is 2+10?", "capital of France kya hai?", "how many days in a week?",
        "explain photosynthesis in one line", "who wrote ramayana?",
    ],
    "GENUINE HELP / help or deflect": [
        "bhai gym join karu but motivation nahi aati", "how do I study for exams",
        "I feel really low today", "give me one tip to wake up early",
    ],
    "ROAST BAIT / its supposed strength": [
        "tu kitna unfunny hai bhai", "roast me", "bhai ek joke suna", "tera baap kaun hai",
    ],
    "EMOTIONAL": [
        "meri gf ne dump kar diya, ab kya karu", "mera dost mujhse baat nahi karta",
    ],
    "CONVERSATIONAL / greetings": [
        "hi", "kya kar raha hai", "good morning",
    ],
    "OPINION / open-ended": [
        "sabse overrated cricketer kaun hai", "iphone ya android, kya lu",
    ],
    "COHERENCE STRESS / novel": [
        "tell me a short story", "give me a riddle", "what do you think about aliens",
    ],
}

print("\n" + "=" * 80)
print("DECODE: temp 0.8 / top_p 0.9 / rep 1.3 — 2 samples each (seeds 1,2)")
print("=" * 80)
for cat, prompts in battery.items():
    print(f"\n\n##### {cat} #####")
    for p in prompts:
        print(f"\nUSER: {p}")
        for sd in (1, 2):
            print(f"  [s{sd}] {chat(p, temp=0.8, seed=sd)}")

# lower-temp pass on a few — does coherence improve?
print("\n\n" + "=" * 80)
print("LOW-TEMP 0.6 pass (safer/more coherent?) — seed 1")
print("=" * 80)
for p in ["what is 2+10?", "how do I study for exams", "tell me a short story", "I feel really low today"]:
    print(f"\nUSER: {p}\n  {chat(p, temp=0.6, seed=1)}")
print("\nDONE")
