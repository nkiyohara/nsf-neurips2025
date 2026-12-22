"""pixdiff.py A B: sizes and the row ranges (with x range) where the two screenshots differ."""
import sys
import numpy as np
from PIL import Image
a, b = (np.asarray(Image.open(p).convert("RGB")).astype(int) for p in sys.argv[1:3])
if a.shape != b.shape:
    print(f"  size differs: {a.shape[1]}x{a.shape[0]} vs {b.shape[1]}x{b.shape[0]}"); sys.exit(1)
d = np.abs(a - b).max(axis=2) > 0
if not d.any():
    print("  identical"); sys.exit(0)
rows = np.flatnonzero(d.any(axis=1)); runs = []; start = prev = rows[0]
for r in rows[1:]:
    if r > prev + 20: runs.append((start, prev)); start = r
    prev = r
runs.append((start, prev))
for y0, y1 in runs:
    cols = np.flatnonzero(d[y0:y1 + 1].any(axis=0))
    print(f"  rows {y0}-{y1}, columns {cols[0]}-{cols[-1]}, {int(d[y0:y1+1].sum())} px, max delta {int(np.abs(a-b)[y0:y1+1].max())}")
sys.exit(1)
