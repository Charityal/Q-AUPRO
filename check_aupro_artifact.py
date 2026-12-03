"""Sanity check: is the 'tmax a=0.5 gain' real, or an artefact of the finite
threshold grid used by compute_pro?

AUPRO should be invariant to any strictly monotone transform of the score map,
because both the PRO curve and the FPR curve are ranking-based.  But the
implementation samples only 200 thresholds between the map's min and max, so a
nonlinear transform (sqrt) moves those samples around and can shift the
trapezoid by a few tenths of a point.

This script measures that artefact directly: compare AUPRO(base) with
AUPRO(sqrt(base)) on the *same* map.  If the difference is as large as the
reported 'tmax a=0.5' gain, the gain is numerical, not physical.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast  # noqa: E402
from fuse_eval import baseline_score, build_step_stack  # noqa: E402

MAPS = os.path.join(HERE, "maps", "mvtec", "test")
CATS = ["bottle", "wood", "screw", "transistor", "carpet"]

rows = []
for cat in CATS:
    p = os.path.join(MAPS, f"{cat}.npz")
    d = np.load(p)
    d = {k: d[k] for k in d.files}
    n = d["x"].shape[0]
    masks = np.stack([d["seg"][i] for i in range(n)]).astype(np.uint8)
    base, sqrt_base, tmax, tmax_sqrt = [], [], [], []
    for i in range(n):
        rec = {**{k: d[k][i] for k in ("x", "x0", "z0")}, "xk": d["xk"][i], "zk": d["zk"][i]}
        b = baseline_score(rec, 5)
        st = build_step_stack(rec, "x0", 3.0, 5)
        tm = st.max(axis=0)
        base.append(b)
        sqrt_base.append(np.sqrt(np.maximum(b, 0.0) + 1e-8))
        tmax.append(tm)
        tmax_sqrt.append(np.sqrt(np.maximum(tm, 0.0) + 1e-8))
    f = lambda ms: compute_pro_fast(masks, np.stack(ms).astype(np.float32))
    a_base, a_sqrt = f(base), f(sqrt_base)
    a_tmax, a_tmsq = f(tmax), f(tmax_sqrt)
    same = float(np.abs(np.stack(tmax) - np.stack(base)).max())
    rows.append((cat, a_base, a_sqrt, a_tmax, a_tmsq, same))
    print(f"{cat:12s} base={a_base:.4f}  sqrt(base)={a_sqrt:.4f}  (d={a_sqrt-a_base:+.4f})  "
          f"| tmax={a_tmax:.4f}  sqrt(tmax)={a_tmsq:.4f}  | max|tmax-base|={same:.2e}")

arr = np.array([r[1:] for r in rows], dtype=float)
print("\nmean over categories:")
print(f"  AUPRO(base)          = {arr[:,0].mean():.4f}")
print(f"  AUPRO(sqrt(base))    = {arr[:,1].mean():.4f}   artefact = {(arr[:,1]-arr[:,0]).mean()*100:+.3f} pp")
print(f"  AUPRO(tmax)          = {arr[:,2].mean():.4f}   vs base = {(arr[:,2]-arr[:,0]).mean()*100:+.3f} pp")
print(f"  AUPRO(sqrt(tmax))    = {arr[:,3].mean():.4f}   vs sqrt(base) = {(arr[:,3]-arr[:,1]).mean()*100:+.3f} pp")
print(f"  max|tmax - base|     = {arr[:,4].max():.2e}")
