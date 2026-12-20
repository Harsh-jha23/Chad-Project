# v3GPT TPU training kernel — AUTO-GENERATED from train_tpu.py (do not hand-edit)
# Phase: sftv4_3
# Kaggle TPU VM: torch_xla is PREINSTALLED and the TPU configured (identity-verified account).
# Do NOT pip-install torch_xla (it would clobber the working stack). Only remove the two env
# vars that break PJRT multiprocessing spawn (per the official torch_xla Kaggle notebook).
import os
os.environ.pop("TPU_PROCESS_ADDRESSES", None)
os.environ.pop("CLOUD_TPU_TASK_ID", None)
import torch, torch_xla
print("torch", torch.__version__, "| torch_xla", torch_xla.__version__, flush=True)

import math
import glob
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp
import torch_xla.runtime as xr


# ============================================================================
# CONFIG  —  edit here
# ============================================================================
@dataclass
class Config:
    # --- model: 100M (identical to train.py) ---
    vocab_size: int = 32000
    max_seq_len: int = 1024
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 3
    d_ff: int = 2048
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    # --- training schedule (TPU-tuned) ---
    # effective batch = nprocs(8) * batch_size(32) * 1024 ctx = ~262k tokens/step
    epochs: float = 1.0           # one full pass over 4B tokens; raise to over-feed more
    batch_size: int = 32          # PER CORE micro-batch. raise if HBM allows (faster)
    grad_accum: int = 1           # keep 1 on TPU (8 cores already give a big batch)
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 300
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # --- eval / checkpoint / early stop ---
    eval_interval: int = 250
    eval_iters: int = 50
    ckpt_interval: int = 500
    early_stop_patience: int = 8

    # --- io ---
    data_dir: str = "/kaggle/input/datasets/vermarjun/v3gpt-data"  # real Kaggle mount path
    resume_dir: str = ""          # mounted prev-session ckpt dir (dataset input); "" = fresh start
    warm_start: bool = False      # True => load WEIGHTS ONLY from an external ckpt, fresh optimizer +
                                  #         LR schedule (iter 0). For continued pretraining / more epochs.
    out_dir: str = "/kaggle/working/out"
    seed: int = 1337
    smoke_steps: int = 0          # >0 => stop after this many steps (for the smoke test)
    max_runtime_s: int = 0        # >0 => checkpoint + graceful stop after N seconds (session guard)
    world: int = 1                # set by launch() = nprocs (Kaggle batch TPU = 1 core only)


# ============================================================================
# MODEL  (byte-for-byte the same architecture as train.py / notebook 01)
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def precompute_rope_cache(head_dim, max_seq_len, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(x, cos, sin):
    cos = cos[None, :, None, :].to(x.dtype)
    sin = sin[None, :, None, :].to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)


def repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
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
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout_p if self.training else 0.0)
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
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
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
        self.apply(self._init)
        scale = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith(("wo.weight", "w_down.weight")):
                nn.init.normal_(p, 0.0, scale)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        return n - self.tok_emb.weight.numel() if non_embedding else n


# ============================================================================
# TRAINING  (runs once per TPU core under xmp.spawn)
# ============================================================================
def _mp_fn(index, cfg):
    device = xm.xla_device()
    world = xr.world_size()                       # 8 chips on a v5e-8 (runtime query works on a real TPU)
    is_master = index == 0                        # the index arg IS this replica's global ordinal
    if is_master:
        os.makedirs(cfg.out_dir, exist_ok=True)
    prog = open(os.path.join(cfg.out_dir, "progress.txt"), "a") if is_master else None
    def mprint(*a):                               # -> stdout AND a flushed file (survives a hang)
        if is_master:
            msg = " ".join(str(x) for x in a)
            print(msg, flush=True)
            prog.write(msg + "\n"); prog.flush()
    torch.manual_seed(cfg.seed)                   # same init weights on every core
    mprint(f"TPU up: device={device} | world={world} | ordinal={index}")

    # --- data: memmap the token streams (read-only; shared via OS page cache) ---
    # Resolve data_dir robustly: if the configured dir has no train.bin, find it under a mounted
    # input dataset (mount path varies on Kaggle). Only the active data dataset has train.bin.
    _dd = cfg.data_dir
    if not os.path.exists(os.path.join(_dd, "train.bin")):
        _hits = sorted(glob.glob("/kaggle/input/**/train.bin", recursive=True))
        if _hits:
            _dd = os.path.dirname(_hits[0])
            mprint(f"data_dir resolved via glob -> {_dd}")
    train_data = np.memmap(os.path.join(_dd, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(_dd, "val.bin"), dtype=np.uint16, mode="r")
    # optional SFT loss mask (uint8: 1 = train on this target token). Absent => pretraining (loss on all).
    def _opt_mask(name):
        p = os.path.join(_dd, name)
        return np.memmap(p, dtype=np.uint8, mode="r") if os.path.exists(p) else None
    train_mask, val_mask = _opt_mask("train_mask.bin"), _opt_mask("val_mask.bin")
    if train_mask is not None:
        mprint("loss-masking ON (train_mask.bin found) -> loss only on response tokens")
    tokens_per_step = world * cfg.batch_size * cfg.max_seq_len * cfg.grad_accum
    max_iters = int(cfg.epochs * (len(train_data) // tokens_per_step))
    mprint(f"train={len(train_data):,} tok | val={len(val_data):,} tok | "
           f"world={world} | {tokens_per_step:,} tok/step | {max_iters:,} steps")

    # separate RNG streams: train (per-core, different windows) and eval (so eval never perturbs train)
    g = torch.Generator().manual_seed(cfg.seed + 1000 * index)
    eval_g = torch.Generator().manual_seed(cfg.seed + 7_000_000 + index)

    def get_batch(split, gen):
        data = train_data if split == "train" else val_data
        msk = train_mask if split == "train" else val_mask
        ix = torch.randint(len(data) - cfg.max_seq_len, (cfg.batch_size,), generator=gen)
        x = torch.stack([torch.from_numpy(data[i:i + cfg.max_seq_len].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + cfg.max_seq_len].astype(np.int64)) for i in ix])
        if msk is not None:                                   # SFT: loss only where mask==1 (response tokens)
            m = torch.stack([torch.from_numpy(msk[i + 1:i + 1 + cfg.max_seq_len].astype(np.bool_)) for i in ix])
            y = y.masked_fill(~m, -100)                       # -100 = ignore_index in cross_entropy
        return x.to(device), y.to(device)

    # --- model: RE-TIE after .to(device).  `.to('xla')` copies each param to a new tensor and drops
    #     the __init__ alias (pytorch/xla #2719) -> lm_head becomes a separate 24.6M matrix (123M).
    #     Re-tying on-device restores the intended ~99M weight-tied architecture. ---
    model = Transformer(cfg).to(device)
    before = model.num_params(False)
    if cfg.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    n_params = model.num_params(False)
    mprint(f"params: {n_params:,} total (~{n_params/1e6:.0f}M)  [pre-retie {before:,}]")
    if cfg.tie_embeddings:                         # on TPU expect before=123,489,024 -> after=98,913,024
        assert model.lm_head.weight is model.tok_emb.weight, "RE-TIE FAILED — lm_head not sharing tok_emb"

    # --- optimizer: built AFTER re-tie so the shared embedding is a single parameter ---
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))

    # --- resume: prefer a mounted previous-session checkpoint (resume_dir = a dataset input),
    #     then this session's out_dir.  /kaggle/working does NOT persist across pushes by itself. ---
    iter_num, best_val, patience = 0, float("inf"), 0
    # Resume search: resume_dir first, then ANY ckpt.pt under a mounted input dataset (the Kaggle
    # mount path varies — /kaggle/input/<slug> vs /kaggle/input/datasets/<owner>/<slug>), then
    # this session's out_dir.  Glob guarantees we never silently restart from scratch on a path mismatch.
    _own = os.path.join(cfg.out_dir, "ckpt.pt")     # this session's own progress ALWAYS wins (full resume)
    _cands = [_own]
    _cands += ([os.path.join(cfg.resume_dir, "ckpt.pt")] if cfg.resume_dir else [])
    _cands += sorted(glob.glob("/kaggle/input/**/ckpt.pt", recursive=True))
    resume_from = next((p for p in _cands if os.path.exists(p)), None)
    if resume_from:
        ck = torch.load(resume_from, map_location="cpu")
        model.load_state_dict(ck["model"])
        if cfg.tie_embeddings:
            model.lm_head.weight = model.tok_emb.weight    # re-tie after load too
        # warm_start: load WEIGHTS ONLY from an external ckpt -> fresh optimizer + cosine, iter 0.
        # Resuming our OWN out_dir ckpt is always a full resume so a mid-run restart continues correctly.
        if cfg.warm_start and resume_from != _own:
            mprint(f"WARM-START from {resume_from}: weights only -> fresh optimizer + LR schedule (iter 0)")
        else:
            optimizer.load_state_dict(ck["optimizer"])
            iter_num, best_val, patience = ck["iter_num"], ck["best_val"], ck.get("patience", 0)
            mprint(f"RESUMED from {resume_from} at iter {iter_num} (best val {best_val:.4f}, patience {patience})")

    def get_lr(it):
        if it < cfg.warmup_iters:
            return cfg.lr * (it + 1) / cfg.warmup_iters
        if it > max_iters:
            return cfg.min_lr
        r = (it - cfg.warmup_iters) / max(1, max_iters - cfg.warmup_iters)
        return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (cfg.lr - cfg.min_lr)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            tot = torch.zeros((), device=device)          # accumulate ON DEVICE
            for _ in range(cfg.eval_iters):
                X, Y = get_batch(split, eval_g)
                with torch.autocast(device_type="xla", dtype=torch.bfloat16):
                    _, loss = model(X, Y)
                tot = tot + loss.detach()
                xm.mark_step()                            # cut the graph each iter (no unbounded growth)
            local = (tot / cfg.eval_iters).item()         # exactly ONE host sync per split
            out[split] = local if world == 1 else xm.mesh_reduce(f"loss_{split}", local,
                                                                 lambda xs: sum(xs) / len(xs))
        model.train()
        return out

    def save(name, light=False):
        # xm.save writes from the master only and rendezvous-syncs all replicas internally.
        # light=True (best.pt) omits the optimizer -> ~377MB deployable model vs ~1.2GB resume ckpt.
        blob = {"model": model.state_dict(), "config": vars(cfg),
                "iter_num": iter_num, "best_val": best_val, "patience": patience}
        if not light:
            blob["optimizer"] = optimizer.state_dict()
        _t = time.time()
        xm.save(blob, os.path.join(cfg.out_dir, name))   # rendezvous + master write
        mprint(f"  [save {name}] wrote in {time.time() - _t:.1f}s")

    # --- the loop ---
    if is_master:
        log = open(os.path.join(cfg.out_dir, "log.csv"), "a")
        if iter_num == 0:
            log.write("iter,train_loss,val_loss,lr,elapsed_s\n")
    model.train()
    t0 = time.time()
    step_t = time.time()
    while iter_num <= max_iters:
        for grp in optimizer.param_groups:
            grp["lr"] = get_lr(iter_num)

        if iter_num % cfg.eval_interval == 0:
            L = estimate_loss()
            el = time.time() - t0
            mprint(f"iter {iter_num:6d}/{max_iters} | train {L['train']:.4f} | "
                   f"val {L['val']:.4f} | lr {get_lr(iter_num):.2e} | {el/60:.1f}min")
            if is_master:
                log.write(f"{iter_num},{L['train']:.4f},{L['val']:.4f},{get_lr(iter_num):.3e},{el:.0f}\n")
                log.flush()
            if L["val"] < best_val:                       # decision is identical on all replicas (L is reduced)
                best_val, patience = L["val"], 0
                save("best.pt", light=True)               # weights-only -> small, easy final download
            elif iter_num > cfg.warmup_iters:
                patience += 1
                if patience >= cfg.early_stop_patience:
                    mprint(f"EARLY STOP: val plateaued {patience} evals (best {best_val:.4f})")
                    save("ckpt.pt"); break
            # time-based graceful stop: decided IDENTICALLY across replicas (mesh_reduce of the flag)
            # so no replica diverges into a different control-flow path -> no collective deadlock
            stop = 1.0 if (cfg.max_runtime_s and el > cfg.max_runtime_s) else 0.0
            if world > 1:
                stop = xm.mesh_reduce("time_stop", stop, max)
            if stop > 0:
                mprint(f"TIME LIMIT {cfg.max_runtime_s}s reached -> checkpoint + stop at iter {iter_num}")
                save("ckpt.pt"); break

        if iter_num > 0 and iter_num % cfg.ckpt_interval == 0:
            save("ckpt.pt")

        # forward/backward with grad-accum: the micro-steps build ONE graph; we cut it once after the step
        for _ in range(cfg.grad_accum):
            x, y = get_batch("train", g)
            with torch.autocast(device_type="xla", dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if world > 1:
            xm.optimizer_step(optimizer)              # all-reduce grads + step (NO implicit mark_step!)
        else:
            optimizer.step()
        xm.mark_step()                                # ALWAYS cut the graph each step (THE v19 fix)
        optimizer.zero_grad(set_to_none=True)
        iter_num += 1

        if cfg.smoke_steps:
            dt = time.time() - step_t; step_t = time.time()
            mprint(f"  step {iter_num}/{cfg.smoke_steps} | loss {loss.item()*cfg.grad_accum:.3f} | {dt:.2f}s/step")
            if iter_num >= cfg.smoke_steps:
                mprint(f"SMOKE done: {iter_num} steps")
                break

    save("ckpt.pt")
    if is_master:
        log.close()
    mprint(f"DONE at iter {iter_num} | best val {best_val:.4f} | model -> {cfg.out_dir}/best.pt")


def launch(cfg=None, watchdog_s=None):
    """Entry point. No nprocs -> xmp.spawn uses ALL TPU chips (8 on a v5e-8).
    watchdog_s: if set (smoke only), force-exit after N seconds so a hang can't run forever."""
    cfg = cfg or Config()
    if watchdog_s:
        import threading
        t = threading.Timer(watchdog_s, lambda: os._exit(0))
        t.daemon = True          # daemon so it never keeps the process alive after training returns
        t.start()
    xmp.spawn(_mp_fn, args=(cfg,), start_method="fork")   # no nprocs = all chips

# ===== DRIVER: SFT v4_3 — FINAL — 90k synthetic blend (distill 35k + convo 24k + calc 15k + mt_wholesome
#   3.4k + mt_banter 15k = the relevance lever). 4.14M tok, multi-turn, LOSS-MASKED. Warm-start BASE.
#   5 EPOCHS per user request; early-stop OFF so it runs the full 5 — best.pt auto-keeps the lowest-val
#   checkpoint, so even if it overfits late, the deployed model is the optimum (report which iter it lands). =====
if __name__ == "__main__":
    cfg = Config(epochs=5.0, batch_size=4, grad_accum=1,        # 32,768 tok/step -> ~630 steps (~few min on TPU)
                 lr=5e-5, min_lr=5e-6, warmup_iters=20,
                 warm_start=True,                               # load base WEIGHTS only, fresh optimizer (iter 0)
                 data_dir="/kaggle/input/v3gpt-sft-v4-3",       # globs for train.bin if mount path differs
                 eval_interval=25, eval_iters=20, ckpt_interval=250,
                 early_stop_patience=1000,                      # OFF: run all 5 epochs; best.pt guards overfit
                 max_runtime_s=28800,
                 resume_dir="")                                 # warm-start source = the one mounted ckpt.pt (glob)
    launch(cfg=cfg)

