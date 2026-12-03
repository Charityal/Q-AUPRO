"""Validity check for the quantile-threshold AUPRO.

A reviewer will ask: "your metric reports 95.56 where the literature reports
95.08 on the same maps - which number is right?"

Ground truth = the trapezoid evaluated with a very dense threshold grid in *rank*
space (n_th = 4000), which is numerically converged and still monotone-invariant.

We then compare, on the same maps:
    standard AUPRO  (200 uniform thresholds in value space)
    quantile AUPRO  (K quantile thresholds, K = 50 ... 2000)
against that reference.  If the quantile estimator converges with K while the
standard one does not, the quantile number is the correct one.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast   # noqa: E402
from qaupro import aupro_rank        # noqa: E402
from fuse_eval import baseline_score       # noqa: E402

CATS = ["bottle", "wood", "screw", "transistor", "grid", "carpet"]
KS = [50, 100, 200, 500, 1000, 2000]
REF_K = 4000

rows = []
for cat in CATS:
    p = os.path.join(HERE, "maps", "mvtec", "test", f"{cat}.npz")
    if not os.path.isfile(p):
        continue
    d = np.load(p)
    d = {k: d[k] for k in d.files}
    n = d["x"].shape[0]
    masks = np.stack([d["seg"][i] for i in range(n)]).astype(np.uint8)
    base = np.stack([baseline_score({**{k: d[k][i] for k in ("x", "x0", "z0")},
                                     "xk": d["xk"][i], "zk": d["zk"][i]}, 5)
                     for i in range(n)]).astype(np.float32)
    row = {"category": cat, "std200": compute_pro_fast(masks, base, num_th=200),
           "ref": aupro_rank(masks, base, n_th=REF_K)}
    for K in KS:
        row[f"q{K}"] = aupro_rank(masks, base, n_th=K)
    rows.append(row)
    print(f"[{cat:12s}] ref={row['ref']:.4f} std200={row['std200']:.4f} q200={row['q200']:.4f}", flush=True)
    del d, base

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(os.path.join(HERE, "results")), exist_ok=True)
df.to_csv(os.path.join(HERE, "results", "quantile_convergence.csv"), index=False)
m = df.mean(numeric_only=True)
print(f"\n=== macro over {len(df)} categories; reference = {REF_K} quantile thresholds ===")
print(f"  standard 200-uniform      AUPRO={m.std200:.4f}   error vs ref = {(m.std200-m.ref)*100:+.3f} pp")
for K in KS:
    print(f"  quantile K={K:5d}            AUPRO={m[f'q{K}']:.4f}   error vs ref = {(m[f'q{K}']-m.ref)*100:+.3f} pp")
print(f"\n  reference (K={REF_K})        AUPRO={m.ref:.4f}")
