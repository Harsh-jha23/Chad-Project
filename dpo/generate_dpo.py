"""Production DPO pair generator — SHARDABLE + RESUMABLE. Run several shards at once (they share the
GPU for candidate-gen but their gpt-5.4-mini judge calls overlap, so N shards ~= N x throughput on the
network-bound part). Each shard reads its slice of dpo/prompts.jsonl and appends pairs to its own file.

    # terminal 1..4 (4 shards):
    .venv/bin/python dpo/generate_dpo.py 0 4
    .venv/bin/python dpo/generate_dpo.py 1 4
    .venv/bin/python dpo/generate_dpo.py 2 4
    .venv/bin/python dpo/generate_dpo.py 3 4
    # then merge:  cat dpo/pairs/pairs_shard*.jsonl > dpo/pairs/dpo_20k.jsonl

Routing: calc -> deterministic gold pair · curse/cocky/roast -> savage write_pair · else -> neutral write_pair.
Judge/writer = gpt-5.4-mini, reasoning none, NO fallback (skips the pair if the call fails).
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "dpo"))
import dpo_lib as D
import httpx

SHARD = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NSHARD = int(sys.argv[2]) if len(sys.argv) > 2 else 1
PROMPTS = ROOT / "dpo" / "prompts.jsonl"
OUTDIR = ROOT / "dpo" / "pairs"; OUTDIR.mkdir(parents=True, exist_ok=True)
OUT = OUTDIR / f"pairs_shard{SHARD}.jsonl"
CKPT = str(ROOT / "sft_v4_final" / "best (1).pt")
ROAST = (ROOT / "dpo" / "judge_dpo_savage.md").read_text()
NEUTRAL = (ROOT / "dpo" / "judge_dpo_neutral.md").read_text()
PROVOKE = {"curse", "cocky", "roast"}
N_CAND, MAX_NEW = 6, 48          # candidates only seed the `rejected`; keep gen cheap


def call_fn(system, user):       # gpt-5.4-mini, reasoning none, NO fallback; retry on 429/transient
    last = None
    for attempt in range(5):
        try:
            r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=90,
                headers={"Authorization": "Bearer xypro-dev"},
                json={"model": "gpt-5.4-mini", "reasoning_effort": "none",
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            last = e; time.sleep(2 * (attempt + 1))            # 2,4,6,8s backoff
    raise last


def main():
    rows = [json.loads(l) for l in PROMPTS.open(encoding="utf-8") if l.strip()]
    mine = rows[SHARD::NSHARD]                                   # this shard's slice
    done = sum(1 for _ in OUT.open(encoding="utf-8")) if OUT.exists() else 0   # resume
    todo = mine[done:]
    model, cfg, tok = D.load_model(CKPT, str(ROOT / "artifacts" / "tokenizer.json"))
    print(f"[shard {SHARD}/{NSHARD}] mine={len(mine)} done={done} todo={len(todo)}", flush=True)

    kept = skipped = 0; t0 = time.time()
    with OUT.open("a", encoding="utf-8") as f:
        for i, rec in enumerate(todo):
            tag, p = rec["tag"], rec["prompt"]
            try:
                if tag == "calc":
                    cands = D.gen_candidates(model, cfg, tok, p, n=N_CAND, temp=0.8, max_new=MAX_NEW)
                    v = D.build_calc_pair(cands, rec.get("gold"))
                elif tag in PROVOKE:
                    cands = D.gen_candidates(model, cfg, tok, p, n=N_CAND, temp=0.85, max_new=MAX_NEW)
                    v = D.write_pair(call_fn, ROAST, p, cands)
                else:
                    cands = D.gen_candidates(model, cfg, tok, p, n=N_CAND, temp=0.9, max_new=MAX_NEW)
                    v = D.write_pair(call_fn, NEUTRAL, p, cands)
            except Exception:
                v = None
            if v:
                f.write(json.dumps({"prompt": p, "tag": tag, "chosen": v["chosen"],
                                    "rejected": v["rejected"]}, ensure_ascii=False) + "\n")
                kept += 1
            else:
                skipped += 1
            if (i + 1) % 50 == 0:
                f.flush()
                rate = (i + 1) / (time.time() - t0)
                eta = (len(todo) - i - 1) / rate / 3600
                print(f"[shard {SHARD}] {i+1}/{len(todo)} | kept {kept} skip {skipped} | "
                      f"{rate:.2f}/s | eta {eta:.1f}h", flush=True)
    print(f"[shard {SHARD}] DONE kept {kept} skipped {skipped} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
