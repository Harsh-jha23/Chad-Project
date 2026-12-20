"""Persona-judge the mined SFT candidates with Claude Haiku 4.5 via the Batch API.

Default is a DRY RUN — builds the batch requests, writes a preview, and prints a
cost estimate. No API key, no spend. Inspect, then submit for real.

    # 1. See cost + a sample rendered request (safe, no key needed):
    .venv/bin/python scripts/judge_persona.py data/processed/persona/Btechtards_sft.jsonl

    # 2. Cheap calibration run on 300 candidates, then full:
    ANTHROPIC_API_KEY=sk-... .venv/bin/python scripts/judge_persona.py \
        data/processed/persona/Btechtards_sft.jsonl --submit --limit 300

Writes <name>_kept.jsonl (keep==true) and <name>_verdicts.jsonl (full audit).
"""

import argparse
import json
import time
from pathlib import Path

from v3gpt.data.persona_judge import build_request_params, chunk, estimate_cost, render_batch


def load(path: Path, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    # Highest-scored first: if you cap with --limit you judge the best candidates.
    rows.sort(key=lambda r: r.get("score", 0), reverse=True)
    return rows[:limit] if limit else rows


def dry_run(cands: list[dict], out_dir: Path, stem: str) -> None:
    est = estimate_cost(cands)
    print(f"\n  cost estimate: {json.dumps(est)}")
    batches = list(chunk(cands))
    # Lean preview: the rubric is identical in every request (cached), so we only
    # write the per-batch user content that actually varies.
    preview = out_dir / f"{stem}_requests_preview.jsonl"
    with preview.open("w", encoding="utf-8") as f:
        for i, b in enumerate(batches[:50]):  # a sample to eyeball; full set is built at --submit
            f.write(json.dumps({"custom_id": f"b{i}", "user": render_batch(b)}, ensure_ascii=False) + "\n")
    print(f"  wrote first {min(50, len(batches))}/{len(batches)} batch requests -> {preview}")
    print("\n  --- sample rendered batch (first 3 candidates) ---")
    print("  " + render_batch(batches[0][:3]).replace("\n", "\n  "))
    print("\n  Looks right? Re-run with --submit (and ANTHROPIC_API_KEY) to judge for real.")


def submit(cands: list[dict], out_dir: Path, stem: str) -> None:
    import anthropic  # lazy: only needed for the real run
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    batches = list(chunk(cands))
    by_id = {c["id"]: c for c in cands}

    requests = [
        Request(custom_id=f"b{i}", params=MessageCreateParamsNonStreaming(**build_request_params(b)))
        for i, b in enumerate(batches)
    ]
    job = client.messages.batches.create(requests=requests)
    print(f"  submitted batch {job.id} ({len(requests)} requests). polling...")

    while True:
        job = client.messages.batches.retrieve(job.id)
        if job.processing_status == "ended":
            break
        print(f"    status={job.processing_status} processing={job.request_counts.processing}")
        time.sleep(30)

    kept, verdicts = [], []
    for result in client.messages.batches.results(job.id):
        if result.result.type != "succeeded":
            print(f"    {result.custom_id}: {result.result.type}")
            continue
        text = next((b.text for b in result.result.message.content if b.type == "text"), "")
        try:
            for v in json.loads(text).get("verdicts", []):
                verdicts.append(v)
                cand = by_id.get(v.get("id"))
                if cand and v.get("keep"):
                    kept.append({**cand, "persona": v.get("persona"), "hinglish": v.get("hinglish")})
        except json.JSONDecodeError:
            print(f"    {result.custom_id}: unparseable output")

    (out_dir / f"{stem}_kept.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    (out_dir / f"{stem}_verdicts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verdicts), encoding="utf-8")
    rate = len(kept) / len(verdicts) if verdicts else 0
    print(f"\n  DONE: judged {len(verdicts)}, kept {len(kept)} ({rate:.0%}) -> {stem}_kept.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="candidate SFT jsonl (from build_persona_pairs)")
    ap.add_argument("--submit", action="store_true", help="actually run the batch (needs ANTHROPIC_API_KEY, costs money)")
    ap.add_argument("--limit", type=int, default=None, help="judge only the top-N by score (cheap calibration)")
    args = ap.parse_args()

    cands = load(args.input, args.limit)
    stem = args.input.stem
    out_dir = args.input.parent
    print(f"loaded {len(cands)} candidates from {args.input}")

    (submit if args.submit else dry_run)(cands, out_dir, stem)


if __name__ == "__main__":
    main()
