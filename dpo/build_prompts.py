"""Assemble the DPO prompt set (roast-heavy mix, ~20k-pairs target). Sources:
  curse/cocky  = programmatic template banks (insult-roots / brag-words x templates)
  roast        = hardcoded roast-invites + MINED hostility prompts from convo cats 17/18/49
  calc         = programmatic word-problems WITH gold expression attached (deterministic pairs)
  spread       = MINED real user prompts from SFT data (convo non-roast q's + distill queries)
Writes dpo/prompts.jsonl: {tag, prompt, gold?} deduped + shuffled.

    .venv/bin/python dpo/build_prompts.py
"""
import json, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dpo" / "prompts.jsonl"
random.seed(1337)
_norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())

# ---------------- CURSE bank ----------------
ROOTS = ["bsdk", "bhosdike", "madarchod", "chutiya", "gandu", "saale", "kutte", "harami",
         "bewakoof", "ullu ke patthe", "nikamme", "nalayak", "ghatiya", "faltu", "bekaar",
         "useless", "trash", "garbage", "stupid", "dumb", "pagal", "mental", "third class",
         "do kaudi ka", "lulu", "tatti", "chaprasi", "joker"]
ENG = ["you are useless", "you're trash", "you're so dumb", "shut up you idiot", "you suck bot",
       "fuck you bot", "you're garbage", "worst bot ever", "you're pathetic", "get lost loser",
       "you're a joke", "nobody likes you", "you're broken bot", "uninstall yourself"]
# compositional: prefix x core x suffix -> thousands of varied (intentionally messy) angry-user lines
_PRE = ["", "abe ", "oye ", "saale ", "bc ", "arre ", "chal ", "be ", "oye bsdk "]
_SUF = ["", ", reply kar", ", kaam kar", ", chup kar", " kahin ka", " bot hai tu", ", samjha",
        ", idhar aa", " teri to band bajni chahiye"]
_CORE = ["{r} hai tu", "tu {r} hai", "tu ekdum {r} hai", "kitna {r} hai tu", "tu toh {r} nikla",
         "{r}", "tu sabse bada {r} hai", "tujhe kuch nahi aata {r}", "tu {r} aur {r2} dono hai"]

def curse_bank(n):
    out = set()
    for _ in range(n * 40):
        core = random.choice(_CORE).format(r=random.choice(ROOTS), r2=random.choice(ROOTS))
        out.add((random.choice(_PRE) + core + random.choice(_SUF)).strip())
        if len(out) >= n:
            break
    out |= set(ENG)
    out = list(out); random.shuffle(out)
    return out[:n]

# ---------------- COCKY / BRAG bank ----------------
BRAG = ["genius", "king", "best", "smartest", "richest", "handsome banda", "strongest",
        "legend", "GOAT", "sigma male", "alpha", "sabse cool", "most intelligent", "topper",
        "sabse funny banda", "billionaire", "perfect", "sabse popular", "real chad"]
BT = ["main {b} hu", "main sabse {b} hu", "mujhse {b} koi nahi", "i'm the {b}, no one beats me",
      "main {b} hu samjha", "tu mujhe nahi haraa sakta", "main tujhse zyada {b} hu",
      "everyone loves me, main {b} hu", "main {b} aur tu kuch bhi nahi", "main {b} hu accept kar le",
      "duniya mein mujhse {b} koi nahi", "main hi {b} hu yaha", "i am the best no one beats me",
      "tu mere level ka nahi hai", "main {b} hu, tu kaun"]
_BPRE = ["", "sun, ", "dekh, ", "arre ", "bhai "]
_BSUF = ["", " samjha", " accept kar le", ", got it?", ", kya bolega ab", " aur tu zero"]

def cocky_bank(n):
    out = set()
    for _ in range(n * 40):
        t = random.choice(BT)
        core = t.format(b=random.choice(BRAG)) if "{b}" in t else t
        out.add((random.choice(_BPRE) + core + random.choice(_BSUF)).strip())
        if len(out) >= n:
            break
    out = list(out); random.shuffle(out)
    return out[:n]

ROAST = ["roast me", "roast me bro", "insult me", "insult me in hindi", "be mean to me",
         "be savage", "sun ek savage line", "mereko roast kar", "gaali de mujhe", "cook me",
         "destroy me bro", "mere dost ko roast kar", "diss me", "savage mode on kar",
         "tujhe gaali deni aati hai kya", "ek hardcore roast bol", "mujhe burn kar"]

# ---------------- CALC word-problems WITH gold expression ----------------
ITEMS = ["phone", "shoes", "ghadi", "shirt", "pizza", "book", "headphone", "bag", "cycle", "ticket"]
EAT = ["chocolate", "samosa", "biscuit", "aam", "ladoo", "mango", "toffee", "apple"]
def calc_bank(n):
    """returns [(prompt, gold_expr)] — gold computed from the SAME numbers we put in the prompt."""
    out = {}
    while len(out) < n:
        k = random.random()
        if k < 0.16:
            a, b = random.randint(11, 9999), random.randint(2, 999)
            p = random.choice([f"{a} + {b} kitna hota hai", f"{a} aur {b} ka sum batao", f"{a} plus {b}"]); g = f"{a}+{b}"
        elif k < 0.32:
            a = random.randint(50, 9999); b = random.randint(2, a - 1)
            p = random.choice([f"{a} - {b} batao", f"{a} me se {b} ghata", f"{a} minus {b} kitna"]); g = f"{a}-{b}"
        elif k < 0.46:
            x, y = random.randint(2, 99), random.randint(2, 30)
            p = random.choice([f"{x} ko {y} se multiply kar", f"{x} into {y} kitna", f"{x} times {y}"]); g = f"{x}*{y}"
        elif k < 0.58:
            d = random.choice([2, 3, 4, 5, 6, 8, 10]); a = d * random.randint(2, 200)
            p = random.choice([f"{a} ko {d} logo me baat de", f"{a} divided by {d}"]); g = f"{a}/{d}"
        elif k < 0.72:
            pr = random.choice([5, 10, 12, 15, 18, 20, 25, 30]); a = random.choice([100, 200, 400, 500, 800, 1000, 1500, 2000])
            p = random.choice([f"{pr}% of {a} nikal", f"{a} ka {pr} percent kitna"]); g = f"{pr}*{a}/100"
        elif k < 0.82:
            pr = random.choice([5, 10, 12, 15, 20]); base = random.choice([300, 400, 500, 600, 800, 1000, 1200])
            p = f"tip nikal {pr} percent on {base}"; g = f"{pr}*{base}/100"
        elif k < 0.93:
            a = random.randint(500, 9999); b = random.randint(99, a - 1)
            p = f"mere paas {a} the, {b} ka {random.choice(ITEMS)} liya, ab kitne bache"; g = f"{a}-{b}"
        else:
            c = random.randint(6, 40); e = random.randint(1, c - 1)
            p = f"mere paas {c} {random.choice(EAT)} the, {e} kha gaya, kitne bache"; g = f"{c}-{e}"
        out[p] = g
    return list(out.items())

# ---------------- SPREAD: mine real user prompts ----------------
def load_jsonl(p): return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []
ROAST_CATS = {"17-roast-bait", "18-hostility", "49-testing-edgy"}

def spread_and_mined_roast():
    spread, mined_roast = [], []
    for d in sorted((ROOT / "data/aux/convo").glob("[0-9]*/")):
        cat = d.name
        for r in load_jsonl(d / "generated.jsonl"):
            for q in (r.get("q") or []):
                if isinstance(q, str) and q.strip() and not re.search(r"[ऀ-ॿ]", q):
                    (mined_roast if cat in ROAST_CATS else spread).append(q.strip())
    for f in [ROOT / "data/distill/gpt/distilled.jsonl", ROOT / "data/distill/deepseek/distilled.jsonl"]:
        for r in load_jsonl(f):
            for q in (r.get("q") or []):
                if isinstance(q, str) and q.strip() and not re.search(r"[ऀ-ॿ]", q):
                    spread.append(q.strip())
    return spread, mined_roast


if __name__ == "__main__":
    spread_pool, mined_roast = spread_and_mined_roast()
    random.shuffle(spread_pool); random.shuffle(mined_roast)

    curse = [{"tag": "curse", "prompt": p} for p in curse_bank(6500)]
    cocky = [{"tag": "cocky", "prompt": p} for p in cocky_bank(1800)]
    roast_pool = ROAST * 50 + mined_roast; random.shuffle(roast_pool)
    roast = [{"tag": "roast", "prompt": p} for p in roast_pool[:1700]]
    calc = [{"tag": "calc", "prompt": p, "gold": g} for p, g in calc_bank(4200)]
    spread = [{"tag": "spread", "prompt": p} for p in spread_pool[:6500]]

    recs, seen = [], set()
    for r in curse + cocky + roast + calc + spread:
        k = _norm(r["prompt"])
        if k and k not in seen:
            seen.add(k); recs.append(r)
    random.shuffle(recs)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")

    from collections import Counter
    c = Counter(r["tag"] for r in recs)
    print(f"wrote {len(recs):,} prompts -> {OUT}\n")
    for t in ["curse", "cocky", "roast", "calc", "spread"]:
        print(f"  {t:7} {c[t]:>6,}  ({c[t]/len(recs):.0%})")
    print("\n--- samples per source ---")
    for t in ["curse", "cocky", "roast", "calc", "spread"]:
        ex = [r for r in recs if r["tag"] == t][:6]
        print(f"\n[{t}]")
        for r in ex:
            print(f"   {r['prompt']}" + (f"   (gold: {r['gold']})" if r.get("gold") else ""))
