"""Tiny aux generator: ONE simple prompt, repeated calls, parse blocks. Used by the
4 aux notebooks (convo/calc x gpt/deepseek). Math in calc is computed in code (safe),
the LLM only writes the savage line with an {ans} placeholder.
"""

import ast
import json
import operator
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg}

_DEV = re.compile(r"[ऀ-ॿ]")   # Devanagari — base model is romanized Hinglish, so drop any that leaks


def _safe(expr):
    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.BinOp):
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp):
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError
    try:
        v = ev(ast.parse(expr, mode="eval").body)
        return int(v) if float(v).is_integer() else round(v, 2)
    except Exception:
        return None


def parse_convo(text):
    out = []
    for blk in re.split(r"^\s*===\s*$", text or "", flags=re.M):
        u = c = g = None
        for ln in blk.splitlines():
            s = ln.strip()
            if s[:2] == "U|":
                u = s[2:].strip()
            elif s[:2] == "C|":
                c = s[2:].strip()
            elif s[:2] == "G|":
                g = re.sub(r"^gif[:\s]+", "", s[2:].strip(), flags=re.I).strip()
        if u and c and not _DEV.search(u) and not _DEV.search(c):   # drop any devanagari leak
            r = {"q": [u], "a": c}
            if g:
                r["gif"] = g
            out.append(r)
    return out


def parse_calc(text):
    out = []
    for blk in re.split(r"^\s*===\s*$", text or "", flags=re.M):
        u = expr = f = None
        for ln in blk.splitlines():
            s = ln.strip()
            if s[:2] == "U|":
                u = s[2:].strip()
            elif s[:2] == "C|" and "<calc>" in s:
                m = re.search(r"<calc>(.+?)</calc>", s)
                expr = m.group(1).strip() if m else None
            elif s[:2] == "F|":
                f = s[2:].strip()
        if u and expr and f:
            if _DEV.search(u) or _DEV.search(f):   # base model is romanized -> drop devanagari leaks
                continue
            res = _safe(expr)
            if res is None:
                continue
            reply = f.replace("{ans}", str(res))
            if str(res) not in reply:                       # make sure the answer is in the reply
                reply = f"{res} le bsdk. {reply}"
            out.append({"kind": "calc", "conversation": [
                {"role": "user", "content": u},
                {"role": "assistant", "content": f"<calc>{expr}</calc>"},
                {"role": "user", "content": f"<result>{res}</result>"},
                {"role": "assistant", "content": reply}]})
    return out


def show(r):
    if r.get("kind") == "calc":
        return "  |  ".join(m["content"] for m in r["conversation"])
    return f"U: {r['q'][0]}  ->  C: {r['a']}" + (f"   <gif>{r['gif']}</gif>" if r.get("gif") else "")


def _call(fn, s, u):
    try:
        return fn(s, u)
    except Exception:
        return ""


def gen(call_fn, system, user, out_path, parse, target, workers=2, resume=True, angles=None, log=print):
    out_path = Path(out_path)
    done = sum(1 for _ in out_path.open(encoding="utf-8")) if (resume and out_path.exists()) else 0
    if not resume:
        out_path.write_text("", encoding="utf-8")
    total = done
    angles = [a for a in (angles or []) if a] or [None]   # cycle these across batches to force spread
    k = 0
    log(f"target {target} | have {done} | {len(angles)} angle(s)")
    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        while total < target:
            users = []
            for _ in range(workers):
                a = angles[k % len(angles)]; k += 1
                users.append(user if a is None else f"{user}\n\nFor THIS batch specifically, lean into: {a}")
            for recs in ex.map(lambda u: parse(_call(call_fn, system, u)), users):
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    total += 1
            f.flush()
            log(f"  ~{total}/{target}")
    log(f"DONE: {total} -> {out_path}")
    return total


# ---- multi-turn RESTYLE: take a real multi-turn convo, rewrite only the assistant turns to Chad voice ----

def render_source(conv):
    """Original convo -> numbered U/A block + explicit count. LLM rewrites BOTH sides SHORT (no merging)."""
    lines, ui, ai = [], 0, 0
    for m in conv:
        if m["role"] == "user":
            ui += 1; lines.append(f"U{ui}: {m['content']}")
        else:
            ai += 1; lines.append(f"A{ai}: {m['content']}")
    return (f"{chr(10).join(lines)}\n\nRewrite this whole conversation as a SHORT, casual texting exchange. "
            f"Output exactly U1| C1| U2| C2| ... U{ai}| C{ai}| — {ai} short user lines and {ai} short chad lines, "
            f"in order, one per original turn (never merge turns). Shorten BOTH the user messages and chad replies.")


def parse_restyle(text, conv):
    """LLM 'U<n>|'/'C<n>|' lines = whole convo rewritten SHORT. Counts must match the original
    (else merge/truncation -> drop). Drops devanagari / unbalanced quotes / empty."""
    us, cs = {}, {}
    for ln in (text or "").splitlines():
        s = ln.strip()
        mu = re.match(r"U(\d+)\|\s*(.*)", s)
        mc = re.match(r"C(\d+)\|\s*(.*)", s)
        if mu:
            us[int(mu.group(1))] = mu.group(2).strip()
        elif mc:
            cs[int(mc.group(1))] = mc.group(2).strip()
    n_u = sum(1 for m in conv if m["role"] == "user")
    n_a = sum(1 for m in conv if m["role"] == "assistant")
    user_txt = [us[k] for k in sorted(us)]
    chad_txt = [cs[k] for k in sorted(cs)]
    # balanced U/C pairs, still multi-turn, and not MORE turns than the source (compression to fewer = fine)
    if len(user_txt) != len(chad_txt) or not (2 <= len(user_txt) <= n_u):
        return None
    allt = user_txt + chad_txt
    if any((not t) or _DEV.search(t) or t.count("“") != t.count("”") for t in allt):
        return None
    out = []
    for u, c in zip(user_txt, chad_txt):
        out.append({"role": "user", "content": u})
        out.append({"role": "assistant", "content": c})
    return {"kind": "convo_mt", "conversation": out}


def render_dialogue(conv):
    """Render the original human-human convo as labeled lines for the LLM to convert."""
    return "\n".join(f"{'Human A' if m['role']=='user' else 'Human B'}: {m['content']}" for m in conv)


def parse_mt_free(text, conv=None):
    """Parse a FREELY-converted U|/C| multi-turn convo (no count constraint). Requires clean
    alternation starting user, >=2 turns each, no devanagari / unbalanced quotes."""
    turns = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        mu = re.match(r"U\d*\|\s*(.*)", s)
        mc = re.match(r"C\d*\|\s*(.*)", s)
        if mu and mu.group(1).strip():
            turns.append(("user", mu.group(1).strip()))
        elif mc and mc.group(1).strip():
            turns.append(("assistant", mc.group(1).strip()))
    out, expect = [], "user"
    for role, content in turns:
        if role != expect:
            break
        out.append({"role": role, "content": content})
        expect = "assistant" if expect == "user" else "user"
    if len(out) % 2 == 1:
        out = out[:-1]
    if len(out) < 4:
        return None
    if any(_DEV.search(m["content"]) or m["content"].count("“") != m["content"].count("”") for m in out):
        return None
    return {"kind": "convo_mt", "conversation": out}


_CRINGE = re.compile(r"\b(cousin|arjun|ai dost)\b|desi.{0,8}bot|\bmujhe banaya\b|\bne banaya\b", re.I)


def parse_mt_taxonomy(text):
    """Split a generation on === and parse each block as one multi-turn convo. Drops a convo if any
    assistant turn is too long (one-liner enforce) OR hits a banned cringe-identity phrase."""
    out = []
    for blk in re.split(r"^\s*===\s*$", text or "", flags=re.M):
        rec = parse_mt_free(blk)
        if not rec:
            continue
        asst = [m["content"] for m in rec["conversation"] if m["role"] == "assistant"]
        if all(len(c) <= 140 for c in asst) and not any(_CRINGE.search(c) for c in asst):
            out.append(rec)
    return out


def restyle_run(call_fn, system, items, out_path, parse=parse_restyle, render=render_source, workers=3, resume=True, log=print):
    out_path = Path(out_path)
    done = sum(1 for _ in out_path.open(encoding="utf-8")) if (resume and out_path.exists()) else 0
    if not resume:
        out_path.write_text("", encoding="utf-8")
    todo = items[done:]
    log(f"{len(items)} convos | done {done} | todo {len(todo)} | {workers} workers")
    kept = fail = 0

    def work(conv):
        try:
            return parse(_call(call_fn, system, render(conv)), conv)
        except Exception:
            return None
    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(todo), workers):
            for rec in ex.map(work, todo[i:i + workers]):
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); kept += 1
                else:
                    fail += 1
            f.flush()
            if (i // workers) % 10 == 0:
                log(f"  ~{kept+fail}/{len(todo)} kept={kept} fail={fail}")
    log(f"DONE kept {kept} fail {fail} -> {out_path}")
    return kept, fail


def show_mt(rec, original=None):
    """Print a restyled multi-turn convo; if `original` given, append each turn's ORIGINAL char-count."""
    ou = [m["content"] for m in original if m["role"] == "user"] if original else None
    oa = [m["content"] for m in original if m["role"] == "assistant"] if original else None
    ui = ai = 0
    for m in rec["conversation"]:
        if m["role"] == "user":
            tag = f"   (was {len(ou[ui])}c)" if ou else ""
            print(f"  U| {m['content']}{tag}"); ui += 1
        else:
            tag = f"   (was {len(oa[ai])}c)" if oa else ""
            print(f"  C| {m['content']}{tag}"); ai += 1
    print()
