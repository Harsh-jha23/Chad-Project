"""Find NEW Indian shitpost/meme/roast/teen subs in the torrent catalog.

Gold vibe (per the user's hand-curation): dankinindia, SaimanSays, Chodi, TeenIndia,
IndianTeenagers, IndianDankMemes. We want MORE like these, not the opinion/hobby/
advice subs. A catalog sub is a candidate if it's identifiably Indian AND carries a
vibe token (meme/dank/shitpost/teen/roast/comedy), OR it's a hand-known gold sub
that lacks an obvious token. Excludes anything already on disk.
"""

import json
import re
from pathlib import Path

CATALOG = json.load(open("/tmp/catalog_low.json"))  # {lower: [RealName, size_bytes]}
HAVE = set(Path("/tmp/have_subs.txt").read_text().split())

INDIAN = re.compile(r"india|indian|desi|bharat|hindustan|bakchod|chodi|librandu|sanghi|"
                    r"bhakt|randia|hindutva|saffron|brownmaal|2bharat|jeenet|jeeneet")
# vibe -> token regex
VIBE = {
    "meme/dank":     re.compile(r"dank|meme|meyme|shitpost|copypasta|template|sticker|cringe"),
    "shitpost/cj":   re.compile(r"bakchod|chodi|librandu|circlejerk|jerk|sanghi|bhakt|randia|saffron|hindutva"),
    "teen/genz":     re.compile(r"teen|genz|gen_?z|zoomer|highschool|schoolkid"),
    "roast/comedy":  re.compile(r"roast|comedy|standup|stand_up|latent|funny|humou?r|banter|savage|insaan"),
}
# Indian-vibe subs whose names carry no obvious Indian token — name them explicitly.
CURATED = {s.lower() for s in [
    "SaimanSays", "TanmayBhat", "samayraina", "CarryMinati", "triggeredinsaan",
    "BeerBiceps", "IndiasGotLatent", "IndiansGotLatent", "SaiKiSenaForGenZ",
    "StandUpComedyIndia", "2bharat4u", "okbuddydesi", "suddenlycaste",
    "Frustrated_Indian", "dankruto", "IndianLeftist",
]}


def main() -> None:
    buckets: dict[str, list[tuple[str, int]]] = {k: [] for k in VIBE}
    buckets["curated/other"] = []
    other_indian_new = 0

    for low, (real, size) in CATALOG.items():
        if low in HAVE:
            continue  # already downloaded
        is_indian = bool(INDIAN.search(low))
        in_curated = low in CURATED
        vibe_hit = next((name for name, rx in VIBE.items() if rx.search(low)), None)

        if in_curated:
            buckets["curated/other"].append((real, size))
        elif is_indian and vibe_hit:
            buckets[vibe_hit].append((real, size))
        elif is_indian:
            other_indian_new += 1

    print(f"catalog: {len(CATALOG):,} subs | already have: {len(HAVE)}\n")
    grand_total = 0
    for bucket, rows in buckets.items():
        if not rows:
            continue
        rows.sort(key=lambda x: -x[1])
        tot = sum(s for _, s in rows) / 1e9
        grand_total += sum(s for _, s in rows)
        print(f"=== {bucket}  ({len(rows)} subs, {tot:.2f} GB) ===")
        for real, size in rows:
            flag = "  <- tiny/empty" if size < 2_000_000 else ""
            print(f"  {size/1e6:8.1f} MB  {real}{flag}")
        print()
    print(f"TOTAL new vibe-candidates: {grand_total/1e9:.2f} GB")
    print(f"(+ {other_indian_new:,} other new Indian subs with no vibe token — the opinion/hobby kind, skipped)")


if __name__ == "__main__":
    main()
