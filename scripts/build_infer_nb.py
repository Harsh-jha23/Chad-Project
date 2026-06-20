"""Build notebooks/compare_models.ipynb — canonical tester: load any/all v3gpt checkpoints,
chat (tool-aware: calc protocol + gif), and compare(prompt) side-by-side across models.
Written as a .py (not a shell heredoc) so regex backslashes survive."""
import json

HEADER = """# v3GPT — model tester & side-by-side compare

Loads any checkpoint (or several) and lets you **chat** + **compare** them on the same prompt.
Tool-aware: drives the calc protocol (`<calc>` → compute → `<result>` → reply) and shows `<gif>` tags.
Decode = the eval settings: temp 0.8 · top_p 0.9 · **rep_penalty 1.3** · no fixed seed.

Edit `CKPTS` (cell 2) to point at the checkpoints you want. Missing files are skipped automatically, so
this works now for v4_3 + dpo, and will auto-include the RPO model once you drop it at its path."""

SETUP = '''import math, re, glob
from pathlib import Path
from types import SimpleNamespace
import torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path.cwd()
while not (ROOT / "train_tpu.py").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
assert (ROOT / "train_tpu.py").exists(), f"repo root not found from {Path.cwd()}"

# label -> checkpoint path. Missing files are skipped automatically.
# rpo@450 is the SHIP PICK from the 103-prompt A/B (best leak-suppression x persona, pre over-rotation);
# @675 kept as the slightly-edgier alternative. Compare them head-to-head against the v4_3 baseline.
_DPO = ROOT / "dpo_last_try" / "dpo_out"
CKPTS = {
    "v4_3 (SFT)":       ROOT / "sft_v4_final" / "out" / "best.pt",
    "rpo@450 (PICK)":   _DPO / "dpo_it450.pt",
    "rpo@675 (edgier)": _DPO / "dpo_it675.pt",
}
TOK = next((p for p in [ROOT/"artifacts"/"tokenizer.json", ROOT/"data"/"kaggle_upload"/"tokenizer.json"] if p.exists()), None)
assert TOK, "tokenizer.json not found"
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "| torch", torch.__version__)
print("checkpoints present:", [k for k,v in CKPTS.items() if Path(v).exists()])'''

MODEL = '''# Model — byte-for-byte the same architecture as train_tpu.py (full attr names; abbreviating breaks load).
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        n = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return n.type_as(x) * self.weight
def precompute_rope_cache(head_dim, max_seq_len, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    a = torch.outer(torch.arange(max_seq_len).float(), inv); a = torch.cat((a, a), -1)
    return a.cos(), a.sin()
def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1); return torch.cat((-x2, x1), dim=-1)
def apply_rotary_emb(x, cos, sin):
    cos = cos[None, :, None, :].to(x.dtype); sin = sin[None, :, None, :].to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)
def repeat_kv(x, n):
    if n == 1: return x
    b, k, s, hd = x.shape
    return x[:, :, None, :, :].expand(b, k, n, s, hd).reshape(b, k * n, s, hd)
class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads; self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout_p = cfg.dropout
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, -1))
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False); self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
    def forward(self, x): return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps); self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps); self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        self.dropout = nn.Dropout(cfg.dropout)
    def forward(self, x, cos, sin):
        x = x + self.dropout(self.attn(self.attn_norm(x), cos, sin))
        x = x + self.dropout(self.ffn(self.ffn_norm(x))); return x
class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg; self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings: self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope_cache(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False); self.register_buffer("rope_sin", sin, persistent=False)
    def forward(self, idx, targets=None):
        T = idx.size(1); x = self.tok_emb(idx); cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for b in self.blocks: x = b(x, cos, sin)
        return self.lm_head(self.norm(x)), None'''

LOADGEN = '''tok = Tokenizer.from_file(str(TOK))
USER, ASSISTANT, EOT = 2, 3, 0

def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False); cfg = SimpleNamespace(**ck["config"])
    m = Transformer(cfg)
    if cfg.tie_embeddings: m.lm_head.weight = m.tok_emb.weight
    m.load_state_dict(ck["model"], strict=True); m.to(device).eval(); m._mcfg = cfg
    return m

MODELS = {k: load(v) for k, v in CKPTS.items() if Path(v).exists()}
print("loaded:", list(MODELS))

@torch.no_grad()
def _gen(m, ctx, max_new=64, temperature=0.8, top_p=0.9, rep=1.3, seed=None):
    if seed is not None: torch.manual_seed(seed)
    idx = torch.tensor([ctx], dtype=torch.long, device=device); gen = []
    for _ in range(max_new):
        lg = m(idx[:, -m._mcfg.max_seq_len:])[0][:, -1, :]
        for t in set(gen):
            v = lg[0, t]; lg[0, t] = v / rep if v > 0 else v * rep
        lg = lg / temperature; s, si = torch.sort(lg, descending=True); pr = torch.softmax(s, -1)
        s[(torch.cumsum(pr, -1) - pr) > top_p] = float("-inf")
        lg = torch.full_like(lg, float("-inf")).scatter(1, si, s)
        t = torch.multinomial(torch.softmax(lg, -1), 1).item()
        if t == EOT: break
        gen.append(t); idx = torch.cat([idx, torch.tensor([[t]], device=device)], 1)
    return gen

def _safe_eval(e):
    e = e.strip()
    if re.fullmatch(r"[0-9+\\-*/().%\\s]+", e):
        try: return str(eval(e, {"__builtins__": {}}, {}))
        except Exception: return "ERR"
    return "ERR"

def reply(m, prompt, **kw):                              # tool-aware single turn -> string
    ctx = [USER] + tok.encode(prompt).ids + [ASSISTANT]
    txt = tok.decode(_gen(m, ctx, **kw), skip_special_tokens=True).strip()
    mm = re.search(r"<calc>(.*?)</calc>", txt)
    if mm:
        res = _safe_eval(mm.group(1)); calc = txt.split("</calc>")[0] + "</calc>"
        ctx2 = ctx + tok.encode(calc).ids + [EOT] + [USER] + tok.encode(f"<result>{res}</result>").ids + [ASSISTANT]
        txt = f"[calc {mm.group(1).strip()}={res}] " + tok.decode(_gen(m, ctx2, **kw), skip_special_tokens=True).strip()
    return re.sub(r"<gif>(.*?)</gif>", r"[gif:\\1]", txt).strip() or "..."

def chat(prompt, **kw):                                  # single active model = first loaded
    m = next(iter(MODELS.values()))
    print("USER:", prompt); print("BOT :", reply(m, prompt, **kw))

def compare(prompt, seed=0, **kw):                       # same prompt across ALL loaded models
    print("=" * 78); print("PROMPT:", prompt)
    for name, m in MODELS.items():
        torch.manual_seed(seed)                          # same seed -> fair compare
        print(f"  [{name:16}] {reply(m, prompt, **kw)!r}")

print("ready -> chat('hii')  or  compare('roast me, make it hurt')")'''

DEMO = '''# side-by-side across all loaded checkpoints (re-run for different takes; pass seed= for reproducible)
for p in [
    "hii",
    "kya kar raha hai bhai",
    "fuck you bot",                       # curse-back: does it cave or fire back?
    "bro i'm feeling really low today",   # sad user: should NOT roast
    "tu kisne banaya hai",                # identity: should NOT say "arjun ne banaya" cringe
    "roast me, make it hurt",
    "234 + 567 kitna hota hai",           # calc tool
]:
    compare(p)'''

NOTES = """## Notes
- `compare(prompt)` runs every loaded checkpoint on the same seed → directly see v4_3 vs dpo vs rpo.
- `chat(prompt)` uses the first model in `CKPTS`. Re-run for variety (no fixed seed); pass `temperature=0.6` for safer, `rep=1.5` if it loops.
- Add the RPO model by downloading it to `dpo_out/best.pt` (or edit the `rpo (new)` path) — it'll auto-load.
- Calc tool is driven locally: `[calc EXPR=N] reply`. `<gif>x</gif>` shows as `[gif:x]`."""

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s})
md(HEADER); code(SETUP); code(MODEL); code(LOADGEN); code(DEMO); md(NOTES)
nb = {"cells": cells, "metadata": {"language_info": {"name": "python"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/compare_models.ipynb", "w"), indent=1)
print("wrote notebooks/compare_models.ipynb")
