"""Pick specific subs from the torrent catalog -> write aria2 --select-file indices.

Usage: edit WANT (lowercase sub names), run. Writes data/raw/new_indices.txt and
prints the 1-based aria2 indices + total size.
"""
import sys
from pathlib import Path


def bdecode(d, i=0):
    c = d[i:i + 1]
    if c == b'i':
        j = d.index(b'e', i); return int(d[i + 1:j]), j + 1
    if c == b'l':
        i += 1; out = []
        while d[i:i + 1] != b'e':
            v, i = bdecode(d, i); out.append(v)
        return out, i + 1
    if c == b'd':
        i += 1; out = {}
        while d[i:i + 1] != b'e':
            k, i = bdecode(d, i); v, i = bdecode(d, i); out[k] = v
        return out, i + 1
    j = d.index(b':', i); n = int(d[i:j]); return d[j + 1:j + 1 + n], j + 1 + n


WANT = {s.lower() for s in (sys.argv[1:] or [
    "DesiVideoMemes", "TeensofKerala", "Real_teenindia", "funnyIndia", "dankindianmemes",
    "TeenagersBharat", "SamayRaina", "CarryMinati", "BetterTeenIndia", "GenZIndia",
    "DesiMemeTemplates", "DesiTeen",
])}

meta, _ = bdecode(Path("persub.torrent").read_bytes())
files = meta[b'info'][b'files']
picked = []
for idx, f in enumerate(files):  # aria2 indices are 1-based
    fn = f[b'path'][-1].decode("utf-8", "replace")
    if fn.endswith("_comments.zst") and fn[:-len("_comments.zst")].lower() in WANT:
        picked.append((idx + 1, fn[:-len("_comments.zst")], f[b'length']))

picked.sort(key=lambda x: -x[2])
print(f"selected {len(picked)}/{len(WANT)} subs, {sum(s for _,_,s in picked)/1e6:.0f} MB total")
for i, name, size in picked:
    print(f"  idx {i:>6}  {size/1e6:7.1f} MB  {name}")
Path("data/raw/new_indices.txt").write_text(",".join(str(i) for i, _, _ in picked))
print("\nwrote data/raw/new_indices.txt")
missing = WANT - {n.lower() for _, n, _ in picked}
if missing:
    print("NOT FOUND in catalog:", sorted(missing))
