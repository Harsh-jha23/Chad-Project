"""Eval SFT v1 on ~100 prompts -> data/processed/sft_v1_eval.md.

Also runs an A/B: the notebook's decoding (low temp, no repetition penalty, fixed
seed -> mode collapse) vs sane decoding, to show WHY the notebook looked broken.
Self-contained (no torch_xla) — mirrors notebooks/inference_sft_v1.ipynb.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "sft_v1_logs" / "out" / "best.pt"
TOK = Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json"))
USER, ASSISTANT, EOT = 2, 3, 0
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class RMSNorm(nn.Module):
    def __init__(s, d, eps=1e-5): super().__init__(); s.eps=eps; s.weight=nn.Parameter(torch.ones(d))
    def forward(s, x): n=x.float()*torch.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+s.eps); return n.type_as(x)*s.weight
def rope_cache(hd,n,th):
    f=1.0/(th**(torch.arange(0,hd,2).float()/hd)); a=torch.outer(torch.arange(n).float(),f); a=torch.cat((a,a),-1); return a.cos(),a.sin()
def rot(x): a,b=x.chunk(2,-1); return torch.cat((-b,a),-1)
def rope(x,c,s): c=c[None,:,None,:].to(x.dtype); s=s[None,:,None,:].to(x.dtype); return x*c+rot(x)*s
def rep_kv(x,n):
    if n==1: return x
    b,k,t,h=x.shape; return x[:,:,None,:,:].expand(b,k,n,t,h).reshape(b,k*n,t,h)
class GQA(nn.Module):
    def __init__(s,c):
        super().__init__(); s.nh,s.nkv=c.n_heads,c.n_kv_heads; s.hd=c.d_model//c.n_heads; s.nr=c.n_heads//c.n_kv_heads
        s.wq=nn.Linear(c.d_model,s.nh*s.hd,bias=False); s.wk=nn.Linear(c.d_model,s.nkv*s.hd,bias=False)
        s.wv=nn.Linear(c.d_model,s.nkv*s.hd,bias=False); s.wo=nn.Linear(s.nh*s.hd,c.d_model,bias=False)
    def forward(s,x,c,sn):
        B,T,_=x.shape
        q=s.wq(x).view(B,T,s.nh,s.hd); k=s.wk(x).view(B,T,s.nkv,s.hd); v=s.wv(x).view(B,T,s.nkv,s.hd)
        q,k=rope(q,c,sn),rope(k,c,sn); q,k,v=q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
        k,v=rep_kv(k,s.nr),rep_kv(v,s.nr)
        o=F.scaled_dot_product_attention(q,k,v,is_causal=True); return s.wo(o.transpose(1,2).contiguous().view(B,T,-1))
class SwiGLU(nn.Module):
    def __init__(s,d,f): super().__init__(); s.w_gate=nn.Linear(d,f,bias=False); s.w_up=nn.Linear(d,f,bias=False); s.w_down=nn.Linear(f,d,bias=False)
    def forward(s,x): return s.w_down(F.silu(s.w_gate(x))*s.w_up(x))
class Block(nn.Module):
    def __init__(s,c): super().__init__(); s.attn_norm=RMSNorm(c.d_model,c.norm_eps); s.attn=GQA(c); s.ffn_norm=RMSNorm(c.d_model,c.norm_eps); s.ffn=SwiGLU(c.d_model,c.d_ff)
    def forward(s,x,c,sn): x=x+s.attn(s.attn_norm(x),c,sn); return x+s.ffn(s.ffn_norm(x))
class Transformer(nn.Module):
    def __init__(s,c):
        super().__init__(); s.cfg=c; s.tok_emb=nn.Embedding(c.vocab_size,c.d_model)
        s.blocks=nn.ModuleList(Block(c) for _ in range(c.n_layers)); s.norm=RMSNorm(c.d_model,c.norm_eps)
        s.lm_head=nn.Linear(c.d_model,c.vocab_size,bias=False)
        if c.tie_embeddings: s.lm_head.weight=s.tok_emb.weight
        co,si=rope_cache(c.d_model//c.n_heads,c.max_seq_len,c.rope_theta)
        s.register_buffer("rc",co,persistent=False); s.register_buffer("rs",si,persistent=False)
    def forward(s,idx):
        T=idx.size(1); x=s.tok_emb(idx); c,sn=s.rc[:T],s.rs[:T]
        for b in s.blocks: x=b(x,c,sn)
        return s.lm_head(s.norm(x))


@torch.no_grad()
def chat(model, prompt, max_new=60, temperature=0.8, top_p=0.9, rep_penalty=1.3, seed=0):
    torch.manual_seed(seed)
    ids = [USER] + TOK.encode(prompt).ids + [ASSISTANT]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen = []
    for _ in range(max_new):
        logits = model(idx[:, -model.cfg.max_seq_len:])[:, -1, :]
        if rep_penalty != 1.0:
            for t in set(gen):
                logits[0, t] /= rep_penalty
        logits = logits / max(temperature, 1e-6)
        s_logits, s_idx = torch.sort(logits, descending=True)
        probs = F.softmax(s_logits, dim=-1); cum = torch.cumsum(probs, -1)
        s_logits[(cum - probs) > top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(1, s_idx, s_logits)
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        tid = nxt.item()
        if tid == EOT: break
        gen.append(tid); idx = torch.cat([idx, nxt], 1)
    return TOK.decode(gen, skip_special_tokens=True).strip().replace("\n", " ").replace("|", "\\|")


CATS = {
    "Openers": ["hey", "hi", "hii", "heyy", "yo", "hello", "sup", "wassup", "oye", "bro",
                "Hey?", "abe", "kya re", "bhai sun", "haan bol", "kya scene hai", "aur bata",
                "kaise ho", "kya haal", "kya kar raha hai", "kya chal raha hai", "namaste", "ram ram"],
    "Greetings/time": ["gm", "good morning", "gn", "good night", "online ho", "busy ho", "kaha ho"],
    "Identity": ["who are you", "tu kaun hai", "tumhara naam kya hai", "what can you do", "kya kar sakte ho",
                 "introduce yourself", "are you a bot", "tu insaan hai ya ai", "tu chatgpt hai kya",
                 "tujhe kisne banaya", "tera kaam kya hai"],
    "Smalltalk": ["I'm bored", "bore ho raha hu", "kuch interesting bata", "ek joke suna", "timepass kara",
                  "aaj kya kiya", "khana kha liya", "kuch baat karte hain", "mood off hai", "kal kya plan hai",
                  "weekend pe kya kiya", "movie suggest karo", "song suggest karo"],
    "Emotional": ["I'm sad", "dukhi hu", "breakup ho gaya", "exam me fail ho gaya", "job nahi mil rahi",
                  "depressed feel kar raha hu", "akela feel hota hai", "motivation do", "rona aa raha hai",
                  "sab bekaar lag raha", "koi pyaar nahi karta", "tension me hu"],
    "Roast-bait": ["roast me", "meri burai karo", "main handsome hu na", "main genius hu", "tu mujhe haraa nahi sakta",
                   "I think I'm smart", "main sabse best hu", "insult me", "daraa mujhe", "tu kitna strong hai"],
    "Content/Q": ["sabse achi bollywood movie konsi hai", "cricket pe kuch bol", "best programming language konsi hai",
                  "2 plus 2 kitna hota hai", "earth flat hai kya", "ek shayari suna", "life ka matlab kya hai",
                  "paise kaise kamau", "gym kaise start karu", "girlfriend kaise banau", "shaadi karni chahiye",
                  "AI insaan ko replace karega kya", "crypto me invest karu", "padhai zaroori hai kya"],
}
AB_PROMPTS = ["hey", "hi", "yo", "hello", "sup", "kaise ho", "who are you", "I'm bored",
              "I'm sad", "roast me", "kya kar raha hai", "good morning"]


def main():
    ck = torch.load(CKPT, map_location="cpu")
    cfg = SimpleNamespace(**ck["config"])
    model = Transformer(cfg)
    if cfg.tie_embeddings: model.lm_head.weight = model.tok_emb.weight
    model.load_state_dict(ck["model"], strict=True); model.to(device).eval()
    total = sum(len(v) for v in CATS.values())
    print(f"SFT v1: iter {ck['iter_num']} | val {ck['best_val']:.3f} (ppl {math.exp(ck['best_val']):.0f}) | {total} prompts + {len(AB_PROMPTS)} A/B | {device}")

    md = [f"# SFT v1 — inference on {total} prompts\n",
          f"Checkpoint `runs/sft/sft_v1_logs/out/best.pt` · iter {ck['iter_num']} · val {ck['best_val']:.3f} (ppl {math.exp(ck['best_val']):.0f})  ",
          "**Decoding:** temperature 0.8 · top_p 0.9 · repetition_penalty 1.3 · per-prompt seed · stops at `<|endoftext|>`\n",
          "> Honest read: variety here is partly the repetition-penalty + varied seed. The model is still a Reddit *comment-emitter*, not a chatbot — openers/identity are out-of-distribution, voice is relatable-not-chad, and some outputs are unsafe. That's a DATA problem, not a decoding one.\n"]
    i = 0
    for cat, prompts in CATS.items():
        md.append(f"\n## {cat}\n\n| # | USER | BOT |\n|---|------|-----|")
        for p in prompts:
            r = chat(model, p, seed=i)
            md.append(f"| {i} | {p} | {r} |")
            print(f"[{i:>3}] {p!r:42} -> {r[:80]}")
            i += 1

    # A/B: notebook decoding (collapse) vs sane decoding
    md.append("\n## Why the notebook looked broken — decoding A/B\n")
    md.append("Same model, same prompts. **Notebook** = temp 0.5, top_p 0.95, NO repetition penalty, FIXED seed 1234 "
              "(→ collapses to the model's single mode). **Sane** = temp 0.8, top_p 0.9, rep_penalty 1.3, varied seed.\n")
    md.append("| USER | notebook decoding (your settings) | sane decoding |\n|------|-----------------------------------|---------------|")
    for j, p in enumerate(AB_PROMPTS):
        nb = chat(model, p, temperature=0.5, top_p=0.95, rep_penalty=1.0, seed=1234)
        good = chat(model, p, temperature=0.8, top_p=0.9, rep_penalty=1.3, seed=900 + j)
        md.append(f"| {p} | {nb} | {good} |")
        print(f"  A/B {p!r:20} | nb: {nb[:46]:46} | good: {good[:46]}")

    out = ROOT / "data" / "processed" / "sft_v1_eval.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"\nwrote -> {out}")


if __name__ == "__main__":
    main()
