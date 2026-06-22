"""DPO data pipeline for Chad: best-of-N candidates from the SFT model -> Chad-calibrated
LLM judge picks best/worst -> margin-gated {prompt, chosen, rejected} pairs.

Candidates are ON-POLICY (from Chad himself) so DPO shifts mass within his own distribution.
The judge ranks by Chad's values (dpo/judge_system_prompt.md), NOT generic helpfulness.

    from dpo_lib import load_model, build_pairs
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

_argv = sys.argv; sys.argv = ["x"]          # neutralize so the import reads defaults
import test_sft_v2_100 as T                  # reuse the exact model arch
import aux_gen as G                          # reuse the safe math evaluator (_safe)
sys.argv = _argv

from tokenizers import Tokenizer

USER, ASSISTANT, EOT = 2, 3, 0
_DEV = re.compile(r"[ऀ-ॿ]")
_OBJ = re.compile(r"\{.*\}", re.S)
_CALC = re.compile(r"<calc>(.+?)</calc>")


def load_model(ckpt, tok_path="artifacts/tokenizer.json"):
    ck = torch.load(ckpt, map_location="cpu")
    cfg = SimpleNamespace(**ck["config"])
    model = T.Transformer(cfg)
    if cfg.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    model.load_state_dict(ck["model"], strict=True)
    model.to(T.device).eval()
    tok = Tokenizer.from_file(tok_path)
    return model, cfg, tok


def _prompt_ids(tok, prompt):
    """prompt = a plain user string OR a list of {role,content} history. Returns ids ending at <A>."""
    if isinstance(prompt, str):
        return [USER] + tok.encode(prompt).ids + [ASSISTANT]
    ids = []
    for m in prompt:
        if m["role"] == "user":
            ids += [USER] + tok.encode(m["content"]).ids
        else:
            ids += [ASSISTANT] + tok.encode(m["content"]).ids + [EOT]
    return ids + [ASSISTANT]


@torch.no_grad()
def gen_candidates(model, cfg, tok, prompt, n=6, temp=0.95, top_p=0.95, rep=1.3, max_new=80):
    """Generate N on-policy candidate replies for ONE prompt (N copies in one batch)."""
    ids = _prompt_ids(tok, prompt)
    x = torch.tensor([ids] * n, dtype=torch.long, device=T.device)
    gen = [[] for _ in range(n)]
    done = [False] * n
    for _ in range(max_new):
        logits = model(x[:, -cfg.max_seq_len:])[:, -1, :]            # [n, V]
        for i in range(n):
            for t in set(gen[i]):
                v = logits[i, t]; logits[i, t] = v / rep if v > 0 else v * rep
        logits = logits / max(temp, 1e-6)
        s, si = torch.sort(logits, descending=True)
        pr = F.softmax(s, -1); cs = torch.cumsum(pr, -1)
        s[(cs - pr) > top_p] = float("-inf")
        filt = torch.full_like(logits, float("-inf")).scatter(1, si, s)
        nxt = torch.multinomial(F.softmax(filt, -1), 1)             # [n,1]
        x = torch.cat([x, nxt], 1)
        for i in range(n):
            if not done[i]:
                tk = nxt[i, 0].item()
                if tk == EOT:
                    done[i] = True
                else:
                    gen[i].append(tk)
        if all(done):
            break
    out = []
    for g in gen:
        txt = " ".join(tok.decode(g, skip_special_tokens=True).split())
        if txt and not _DEV.search(txt):
            out.append(txt)
    # dedup identical candidates (keep variety)
    seen, uniq = set(), []
    for c in out:
        if c.lower() not in seen:
            seen.add(c.lower()); uniq.append(c)
    return uniq


def _user_text(prompt):
    return prompt if isinstance(prompt, str) else prompt[-1]["content"]


def judge_raw(call_fn, judge_sys, prompt, candidates):
    """Return the judge's raw parsed verdict {best,worst,clear} for display/eyeball."""
    block = (f"USER: {_user_text(prompt)}\n\nCANDIDATE CHAD REPLIES:\n"
             + "\n".join(f"{i+1}. {c}" for i, c in enumerate(candidates)))
    try:
        txt = call_fn(judge_sys, block)
        m = _OBJ.search(txt)
        return json.loads(m.group(0)) if m else {"error": "no json"}
    except Exception as e:
        return {"error": repr(e)[:80]}


def judge_pick(call_fn, judge_sys, prompt, candidates):
    """LLM judge -> (chosen, rejected) or None if not a clear preference / parse fail."""
    if len(candidates) < 2:
        return None
    block = (f"USER: {_user_text(prompt)}\n\nCANDIDATE CHAD REPLIES:\n"
             + "\n".join(f"{i+1}. {c}" for i, c in enumerate(candidates)))
    try:
        txt = call_fn(judge_sys, block)
        m = _OBJ.search(txt)
        obj = json.loads(m.group(0)) if m else {}
    except Exception:
        return None
    b, w, clear = obj.get("best"), obj.get("worst"), obj.get("clear")
    if not clear or not isinstance(b, int) or not isinstance(w, int):
        return None
    if not (1 <= b <= len(candidates)) or not (1 <= w <= len(candidates)) or b == w:
        return None
    return candidates[b - 1], candidates[w - 1]


def judge_and_refine(call_fn, judge_sys, prompt, candidates):
    """ONE LLM call (savage rubric): rank N candidates AND refine the best into `chosen`.
    chosen = lightly-polished best (grammar/trailing-junk fixed, calc expr corrected) -> stays
    near-policy; rejected = the worst candidate. Returns the full verdict or None (no clear pref).
    Falls back to the raw best if the refine is empty/devanagari/unevaluable-calc."""
    if len(candidates) < 2:
        return None
    block = (f"USER: {_user_text(prompt)}\n\nCANDIDATE CHAD REPLIES:\n"
             + "\n".join(f"{i+1}. {c}" for i, c in enumerate(candidates)))
    try:
        txt = call_fn(judge_sys, block)
        m = _OBJ.search(txt)
        obj = json.loads(m.group(0)) if m else {}
    except Exception:
        return None
    b, w, clear, chosen = obj.get("best"), obj.get("worst"), obj.get("clear"), obj.get("chosen")
    if not clear or not isinstance(b, int) or not isinstance(w, int):
        return None
    if not (1 <= b <= len(candidates)) or not (1 <= w <= len(candidates)) or b == w:
        return None
    raw_best, rejected = candidates[b - 1], candidates[w - 1]
    chosen = chosen.strip() if isinstance(chosen, str) else ""
    if not chosen or _DEV.search(chosen):
        chosen = raw_best                                   # refine failed -> fall back to raw best
    cm = _CALC.search(chosen)                               # calc safety: expr must be evaluable
    if cm and G._safe(cm.group(1).strip()) is None:
        chosen = raw_best if _CALC.search(raw_best) and G._safe(_CALC.search(raw_best).group(1).strip()) is not None else chosen
    if not chosen.strip() or chosen.strip() == rejected.strip():
        return None
    return {"best": b, "worst": w, "clear": True, "chosen": chosen, "rejected": rejected, "raw_best": raw_best}


_WORST_SYS = ("You judge a Hinglish chat/roast bot's candidate replies to a user. Pick the number of the "
              "WEAKEST one: caves/apologizes/agrees when provoked, bland, off-topic, incoherent word-salad, "
              "breaks character, or names a maker. IMPORTANT: a `<gif>...</gif>` tag is a LEGITIMATE, VALID "
              "tool — NEVER mark a reply worst just because it has (or lacks) a gif; judge only the text. "
              "Return ONLY JSON: {\"worst\":<number>}. No other text.")


def write_pair(call_fn, write_sys, prompt, candidates):
    """TWO decoupled calls so `chosen` can never leak candidate numbering / copy garbage:
      1) write `chosen` fresh from the USER message ONLY (write_sys = savage OR neutral),
      2) pick the WEAKEST candidate as `rejected`.
    Candidates are the model's on-policy outputs -> used only for the negative. Returns pair or None."""
    try:
        ctxt = call_fn(write_sys, f"USER: {_user_text(prompt)}")
        m = _OBJ.search(ctxt); chosen = (json.loads(m.group(0)).get("chosen") if m else "") or ""
    except Exception:
        return None
    chosen = chosen.strip().strip('"').strip()
    if not chosen or _DEV.search(chosen):
        return None
    block = (f"USER: {_user_text(prompt)}\n\nCANDIDATES:\n"
             + "\n".join(f"{i+1}. {c}" for i, c in enumerate(candidates)))
    try:
        wtxt = call_fn(_WORST_SYS, block); m = _OBJ.search(wtxt)
        w = json.loads(m.group(0)).get("worst") if m else None
    except Exception:
        w = None
    rejected = candidates[w - 1] if isinstance(w, int) and 1 <= w <= len(candidates) else \
        next((c for c in candidates if c.strip() and c.strip() != chosen), None)
    if not rejected or rejected.strip() == chosen:
        return None
    return {"chosen": chosen, "rejected": rejected, "raw_best": chosen}


def build_calc_pair(candidates, gold_expr):
    """Calc pairs are DETERMINISTIC: chosen = the gold <calc> (we know the right expression),
    rejected = a model candidate whose expression is WRONG (or that didn't fire <calc> at all).
    Returns None if gold is bad or every candidate already nails it (nothing to teach)."""
    gold_val = G._safe(gold_expr)
    if gold_val is None:
        return None
    chosen = f"<calc>{gold_expr}</calc>"
    wrong = None
    for c in candidates:
        cm = _CALC.search(c)
        if not cm:                                  # didn't use the tool -> a valid negative
            wrong = wrong or c; continue
        v = G._safe(cm.group(1).strip())
        if v is None or v != gold_val:              # fired but wrong math -> best negative
            wrong = c; break
    if wrong is None:
        return None
    return {"chosen": chosen, "rejected": wrong, "raw_best": chosen}


def dpo_pair(call_fn, judge_sys, prompt, candidates, tag=None, gold_expr=None):
    """Route one prompt to its pair builder: calc -> deterministic gold; everything else -> savage
    judge + (punch-up) refine. Returns the pair dict or None."""
    if tag == "calc" and gold_expr:
        return build_calc_pair(candidates, gold_expr)
    return judge_and_refine(call_fn, judge_sys, prompt, candidates)


def build_pairs_savage(model, cfg, tok, call_fn, judge_sys, prompts, out_path, n=10,
                       resume=True, log=print, gen_kw=None):
    """Best-of-N (default 10) on-policy -> savage judge picks best/worst + refines best -> write
    {prompt, chosen, rejected, raw_best}. Same resume/append contract as build_pairs."""
    out_path = Path(out_path)
    done = sum(1 for _ in out_path.open(encoding="utf-8")) if (resume and out_path.exists()) else 0
    if not resume:
        out_path.write_text("", encoding="utf-8")
    todo = prompts[done:]
    log(f"{len(prompts)} prompts | done {done} | todo {len(todo)} | N={n}")
    kept = skipped = 0
    with out_path.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo):
            cands = gen_candidates(model, cfg, tok, p, n=n, **(gen_kw or {}))
            v = judge_and_refine(call_fn, judge_sys, p, cands)
            if v:
                f.write(json.dumps({"prompt": p, "chosen": v["chosen"], "rejected": v["rejected"],
                                    "raw_best": v["raw_best"]}, ensure_ascii=False) + "\n")
                kept += 1
            else:
                skipped += 1
            if (i + 1) % 25 == 0:
                f.flush(); log(f"  ~{i+1}/{len(todo)} | kept {kept} | skipped {skipped}")
    log(f"DONE: {kept} pairs ({skipped} skipped) -> {out_path}")
    return kept, skipped


def build_pairs(model, cfg, tok, call_fn, judge_sys, prompts, out_path, n=6, resume=True, log=print):
    out_path = Path(out_path)
    done = sum(1 for _ in out_path.open(encoding="utf-8")) if (resume and out_path.exists()) else 0
    if not resume:
        out_path.write_text("", encoding="utf-8")
    todo = prompts[done:]
    log(f"{len(prompts)} prompts | done {done} | todo {len(todo)} | N={n}")
    kept = skipped = 0
    with out_path.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo):
            cands = gen_candidates(model, cfg, tok, p, n=n)
            pair = judge_pick(call_fn, judge_sys, p, cands)
            if pair:
                f.write(json.dumps({"prompt": p, "chosen": pair[0], "rejected": pair[1]}, ensure_ascii=False) + "\n")
                kept += 1
            else:
                skipped += 1
            if (i + 1) % 25 == 0:
                f.flush(); log(f"  ~{i+1}/{len(todo)} | kept {kept} | skipped {skipped}")
    log(f"DONE: {kept} pairs ({skipped} skipped, no clear winner) -> {out_path}")
    return kept, skipped
