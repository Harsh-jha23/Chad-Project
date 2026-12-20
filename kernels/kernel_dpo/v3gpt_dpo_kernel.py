#!/usr/bin/env python3
"""DPO trainer for v3GPT (chad). Warm-starts the POLICY + a frozen REFERENCE from the same SFT
checkpoint (v4_3), then optimizes the pairwise DPO loss on {prompt, chosen, rejected} pairs.

  loss = -logsigmoid( beta * [ (logp_pol(chosen) - logp_ref(chosen))
                              - (logp_pol(rejected) - logp_ref(rejected)) ] )

Log-probs are summed over COMPLETION tokens only (the prompt is masked). Model arch is byte-identical
to train.py so load_state_dict(strict=True) matches. Device: cuda/mps/cpu (fp16 autocast on cuda).

  python train_dpo.py     # local smoke (CPU/mps) — edit DPOConfig at the bottom
"""
import glob
import json
import math
import os
import random
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

USER, ASSISTANT, EOT = 2, 3, 0


# ============================================================================
# MODEL — byte-for-byte the same architecture as train.py / train_tpu.py
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        n = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return n.type_as(x) * self.weight

def precompute_rope_cache(head_dim, max_seq_len, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1); return torch.cat((-x2, x1), dim=-1)

def apply_rotary_emb(x, cos, sin):
    cos = cos[None, :, None, :].to(x.dtype); sin = sin[None, :, None, :].to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)

def repeat_kv(x, n_rep):
    if n_rep == 1: return x
    b, n_kv, s, hd = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, s, hd).reshape(b, n_kv * n_rep, s, hd)

class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout_p = cfg.dropout
        self.wq = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)
    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.dropout_p if self.training else 0.0)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, -1))

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps); self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps); self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        self.dropout = nn.Dropout(cfg.dropout)
    def forward(self, x, cos, sin):
        x = x + self.dropout(self.attn(self.attn_norm(x), cos, sin))
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x

class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope_cache(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
    def forward(self, idx, targets=None):
        T = idx.size(1); x = self.tok_emb(idx)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for block in self.blocks: x = block(x, cos, sin)
        return self.lm_head(self.norm(x)), None


# ============================================================================
# DPO
# ============================================================================
@dataclass
class DPOConfig:
    ckpt: str = "runs/sft/sft_v4_final/out/best.pt"          # SFT v4_3 — inits BOTH policy and frozen reference
    pairs: str = "dpo/pairs/dpo_pairs.jsonl"
    tok_path: str = "artifacts/tokenizer.json"
    out_dir: str = "dpo_out"
    beta: float = 0.1                               # contrast strength; SAFE because lambda_nll anchors coherence
    lambda_nll: float = 0.5                         # RPO: weight on NLL(chosen). installs savage chosen + DPO push vs rejected
    label_smooth: float = 0.1                       # cDPO: caps per-pair gradient -> robust to noisy/mislabeled generated pairs
    drop_calc: bool = True                          # calc pairs are a DIFFERENT objective (arithmetic) -> exclude from persona DPO
    strip_gif: bool = True                          # remove <gif>...</gif> from pairs -> kills the gif confound (panel: chosen 88% vs rej 23%)
    lr: float = 2e-6                                # conservative: with a real SFT(NLL) gradient, 5e-6 over a full epoch over-rotates 100M
    epochs: float = 1.0                             # ONE pass — preference data over-optimizes fast (panel unanimous; v1 overfit ~iter100)
    batch_size: int = 16
    grad_accum: int = 2                             # eff batch 32 -> lower-variance margin gradient
    warmup_frac: float = 0.10                       # longer ramp: the first steps are where collapse ignites
    weight_decay: float = 0.0
    grad_clip: float = 0.5                          # tighter -> insurance vs the collapse-spike gradients
    max_len: int = 512
    val_n: int = 500
    eval_interval: int = 25
    n_snapshots: int = 5                            # save ~5 coherent checkpoints across the epoch -> pick the sweet spot by JUDGE
    nll_snap_mult: float = 1.15                     # snapshot only while val_nll < this x start (still coherent)
    nll_stop_mult: float = 1.30                     # hard-stop if val_nll exceeds this x start (coherence collapsing)
    seed: int = 1337


def _tok_pairs(cfg, tok):
    rows = [json.loads(l) for l in open(cfg.pairs, encoding="utf-8") if l.strip()]
    def clean(s):
        return re.sub(r"<gif>.*?</gif>", "", s).strip() if cfg.strip_gif else s
    out = []; n_calc = 0
    for r in rows:
        if cfg.drop_calc and r.get("tag") == "calc":            # arithmetic objective, not persona -> exclude
            n_calc += 1; continue
        p = [USER] + tok.encode(r["prompt"]).ids + [ASSISTANT]
        c = tok.encode(clean(r["chosen"])).ids + [EOT]
        rej = tok.encode(clean(r["rejected"])).ids + [EOT]
        if c == rej or len(c) < 2 or len(rej) < 2:               # identical / empty-after-gif-strip -> no signal
            continue
        if len(p) + max(len(c), len(rej)) > cfg.max_len:
            continue
        out.append((p, c, rej))
    print(f"pairs loaded: {len(out):,} persona (dropped {n_calc:,} calc; strip_gif={cfg.strip_gif})", flush=True)
    return out


def _seq_logps(model, seqs, plens, device):
    """MEAN log p(token) over COMPLETION tokens only (LENGTH-NORMALIZED). Per-token mean, NOT sum:
    summing let the model win the DPO margin by length-hacking (rejected is ~3-4 words longer) and
    under-weighted short pairs. Per-token mean kills that shortcut. seqs: list[list[int]] (prompt+comp)."""
    L = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), L, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    inp, tgt = x[:, :-1], x[:, 1:]                              # right-pad is safe under causal attn
    logits, _ = model(inp)
    logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
    mask = torch.zeros_like(logp, dtype=torch.bool)
    for i, (s, pl) in enumerate(zip(seqs, plens)):
        mask[i, pl - 1: len(s) - 1] = True                     # target positions that ARE completion tokens
    return (logp * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)   # [B] per-token MEAN


def _dpo_batch(policy, ref, batch, beta, lambda_nll, label_smooth, device, ctx):
    seqs_c = [p + c for p, c, r in batch]; seqs_r = [p + r for p, c, r in batch]
    plens = [len(p) for p, c, r in batch]
    with ctx:
        lp_c = _seq_logps(policy, seqs_c, plens, device)       # per-token MEAN logp (length-normalized)
        lp_r = _seq_logps(policy, seqs_r, plens, device)
    with torch.no_grad(), ctx:
        rlp_c = _seq_logps(ref, seqs_c, plens, device)
        rlp_r = _seq_logps(ref, seqs_r, plens, device)
    chosen_rw = lp_c - rlp_c                                    # per-token implicit reward vs frozen ref
    reject_rw = lp_r - rlp_r
    m = chosen_rw - reject_rw
    # cDPO (label-smoothed DPO): caps per-pair gradient so a noisy/mislabeled generated pair can't yank the policy.
    dpo = -((1.0 - label_smooth) * F.logsigmoid(beta * m) + label_smooth * F.logsigmoid(-beta * m)).mean()
    # NLL(chosen): lp_c is ALREADY per-token mean -> -lp_c is per-token NLL. Anchors coherence (blocks gibberish
    # collapse — gibberish has terrible NLL) AND installs the savage chosen text (the force pure DPO lacked).
    nll = (-lp_c).mean()
    loss = dpo + lambda_nll * nll
    acc = (m > 0).float().mean()
    rdiff = m.mean()                                           # PER-TOKEN reward gap (healthy window ~0.3-0.8)
    return loss, acc.item(), rdiff.item(), dpo.item(), nll.item()


def main(cfg=None):
    cfg = cfg or DPOConfig()
    os.makedirs(cfg.out_dir, exist_ok=True)
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dev_type = "cuda" if device == "cuda" else "cpu"
    ctx = torch.autocast(device_type=dev_type, dtype=torch.float16) if dev_type == "cuda" else nullcontext()
    scaler = torch.cuda.amp.GradScaler(enabled=(dev_type == "cuda"))
    print(f"device={device} | beta={cfg.beta} lr={cfg.lr} epochs={cfg.epochs} bs={cfg.batch_size}", flush=True)

    # --- resolve ckpt + pairs robustly (Kaggle mounts vary) ---
    from types import SimpleNamespace
    from tokenizers import Tokenizer
    ck_path = cfg.ckpt
    if not os.path.exists(ck_path):
        hits = sorted(glob.glob("/kaggle/input/**/ckpt.pt", recursive=True)) or \
               sorted(glob.glob("/kaggle/input/**/best.pt", recursive=True))
        if hits: ck_path = hits[0]; print("ckpt resolved via glob ->", ck_path, flush=True)
    pairs_path = cfg.pairs
    if not os.path.exists(pairs_path):
        hits = sorted(glob.glob("/kaggle/input/**/dpo_pairs.jsonl", recursive=True))
        if hits: cfg.pairs = pairs_path = hits[0]; print("pairs resolved via glob ->", pairs_path, flush=True)
    tok = Tokenizer.from_file(cfg.tok_path if os.path.exists(cfg.tok_path)
                              else (glob.glob("/kaggle/input/**/tokenizer.json", recursive=True) or [cfg.tok_path])[0])

    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    mcfg = SimpleNamespace(**ck["config"])
    def _load():
        m = Transformer(mcfg)
        if mcfg.tie_embeddings: m.lm_head.weight = m.tok_emb.weight
        m.load_state_dict(ck["model"], strict=True)
        return m.to(device)
    policy = _load(); policy.train()
    ref = _load(); ref.eval(); ref.requires_grad_(False)       # frozen reference
    print(f"loaded policy+ref from {ck_path} (iter {ck.get('iter_num')}, val {ck.get('best_val')})", flush=True)

    data = _tok_pairs(cfg, tok)
    random.shuffle(data)
    val, train = data[:cfg.val_n], data[cfg.val_n:]
    steps_per_epoch = max(1, len(train) // cfg.batch_size)
    max_iters = int(cfg.epochs * steps_per_epoch)
    warmup = max(1, int(cfg.warmup_frac * max_iters))
    print(f"pairs: {len(data):,} usable -> train {len(train):,} | val {len(val):,} | {max_iters} steps", flush=True)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                  betas=(0.9, 0.95), fused=(device == "cuda"))
    def get_lr(it):
        if it < warmup: return cfg.lr * (it + 1) / warmup
        r = (it - warmup) / max(1, max_iters - warmup)
        return 0.1 * cfg.lr + 0.5 * (1 + math.cos(math.pi * r)) * (cfg.lr - 0.1 * cfg.lr)

    @torch.no_grad()
    def evaluate():
        policy.eval(); accs = []; losses = []; rds = []; nlls = []
        for i in range(0, len(val), cfg.batch_size):
            b = val[i:i + cfg.batch_size]
            if not b: continue
            l, a, rd, dpo, nll = _dpo_batch(policy, ref, b, cfg.beta, cfg.lambda_nll, cfg.label_smooth, device, ctx)
            accs.append(a); losses.append(l.item()); rds.append(rd); nlls.append(nll)
        policy.train()
        return sum(accs)/len(accs), sum(losses)/len(losses), sum(rds)/len(rds), sum(nlls)/len(nlls)

    def save(name):
        # fp16 weights: halves each ckpt to ~225MB so all snapshots survive `kaggle kernels output`
        # (>~2GB IncompleteRead's). Upcasts cleanly on load into the fp32 inference model; we infer/quantize anyway.
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in policy.state_dict().items()}
        m = {"model": sd, "config": vars(mcfg), "dpo": vars(cfg)}
        torch.save(m, os.path.join(cfg.out_dir, name))

    log = open(os.path.join(cfg.out_dir, "dpo_log.csv"), "a")
    log.write("iter,loss,acc,rdiff,val_acc,val_loss,val_rdiff,val_nll,lr\n")
    # periodic COHERENT snapshots: ~n_snapshots evenly across the epoch, gated on val_nll staying low.
    # we pick the sweet-spot checkpoint later by a generation JUDGE, never by reward/acc/rdiff (they saturate).
    snap_every = max(cfg.eval_interval, ((max_iters // cfg.n_snapshots) // cfg.eval_interval) * cfg.eval_interval)
    saved = []; it, t0, stop = 0, time.time(), False
    a0, l0, rd0, nll0 = evaluate()
    print(f"iter 0/{max_iters} | val_acc {a0:.3f} | val_rdiff {rd0:+.2f} | val_nll {nll0:.3f} "
          f"(pre-DPO rdiff~0, nll~SFT loss; watch nll NOT rising = staying coherent)", flush=True)
    for epoch in range(math.ceil(cfg.epochs)):
        if stop: break
        random.shuffle(train)
        for i in range(0, steps_per_epoch * cfg.batch_size, cfg.batch_size):
            if it >= max_iters or stop: break
            for g in optimizer.param_groups: g["lr"] = get_lr(it)
            b = train[i:i + cfg.batch_size]
            loss, acc, rd, dpo, nll = _dpo_batch(policy, ref, b, cfg.beta, cfg.lambda_nll, cfg.label_smooth, device, ctx)
            scaler.scale(loss / cfg.grad_accum).backward()
            if (it + 1) % cfg.grad_accum == 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            if it % cfg.eval_interval == 0:
                va, vl, vrd, vnll = evaluate(); el = (time.time() - t0) / 60
                print(f"iter {it}/{max_iters} | loss {loss.item():.4f} (dpo {dpo:.3f} nll {nll:.3f}) | "
                      f"val_acc {va:.3f} | val_rdiff {vrd:+.2f} | val_nll {vnll:.3f} | "
                      f"lr {get_lr(it):.2e} | {el:.1f}min", flush=True)
                log.write(f"{it},{loss.item():.4f},{acc:.3f},{rd:.3f},{va:.3f},{vl:.4f},{vrd:.3f},{vnll:.3f},{get_lr(it):.2e}\n"); log.flush()
                if it > 0 and it % snap_every == 0 and vnll < nll0 * cfg.nll_snap_mult:   # snapshot only while coherent
                    save(f"dpo_it{it}.pt"); saved.append((it, round(vnll, 3), round(vrd, 3)))
                    print(f"  >>> snapshot dpo_it{it}.pt @ val_rdiff {vrd:+.2f} (val_nll {vnll:.3f} < {nll0 * cfg.nll_snap_mult:.3f}, coherent)", flush=True)
                if vnll > nll0 * cfg.nll_stop_mult:                              # coherence collapse guard (the +19 failure)
                    stop = True
                    print(f"  !! val_nll {vnll:.3f} >> start {nll0:.3f} x{cfg.nll_stop_mult} — coherence collapsing, HARD STOP", flush=True)
            it += 1
    save("ckpt.pt")
    va, vl, vrd, vnll = evaluate()
    print(f"DONE at iter {it} | final val_acc {va:.3f} val_rdiff {vrd:+.2f} val_nll {vnll:.3f} | "
          f"snapshots (it,nll,rdiff): {saved} + ckpt.pt -> {cfg.out_dir}/", flush=True)
    log.close()


if __name__ == "__main__":
    # ===== panel-refined RPO recipe (last DPO effort) =====
    # Loss = cDPO(beta*margin, label_smooth) + lambda_nll * NLL(chosen), all LENGTH-NORMALIZED (per-token mean).
    #   - length-norm kills the length-hacking shortcut (rejected was ~3-4 words longer)
    #   - NLL anchor blocks the gibberish-margin collapse AND installs the savage chosen text
    #   - cDPO label-smoothing absorbs noisy/mislabeled generated pairs
    #   - calc pairs dropped (different objective), <gif> tags stripped (confound)
    # WATCH val_nll: must stay near its iter-0 value (~SFT loss). Snapshots save ONLY while coherent
    #   (val_nll < 1.15x start); hard-stop fires if val_nll > 1.30x start (the old +19 collapse).
    # 2 epochs (not 1): the NLL anchor makes dynamics stable/SFT-like, so over-optimization is unlikely;
    #   6 coherence-gated snapshots span the trajectory and we pick the sweet spot by a GENERATION JUDGE,
    #   never by reward/acc/rdiff and never the final ckpt blindly.
    cfg = DPOConfig(out_dir="/kaggle/working/dpo_out", epochs=2.0, n_snapshots=6)
    main(cfg)
