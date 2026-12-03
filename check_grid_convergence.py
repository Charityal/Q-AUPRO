"""Does the *uniform* threshold grid converge when K grows?

The paper claims the standard 200-uniform estimate is not consistent.  That is
only true for the conventional K=200: with K -> infinity the uniform grid also
becomes dense and the trapezoid must converge.  This script measures both grids
against the K=4000 quantile reference, so the claim can be stated correctly.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast  # noqa: E402
from qaupro import aupro_rank                     # noqa: E402
from fuse_eval import baseline_score                     # noqa: E402

CATS = ["bottle", "wood", "screw", "transistor", "grid", "carpet"]
KS = [50, 100, 200, 500, 1000, 2000, 4000]
MAPS = os.path.join(HERE, "maps", "mvtec", "test")


def uniform_aupro(masks, amaps, k):
    """Replicates compute_pro but with K uniform thresholds (and the same
    fpr<0.3 filter + normalisation by the observed max fpr)."""
    lo, hi = float(amaps.min()), float(amaps.max())
    if hi - lo < 1e-12:
        return np.nan
    ths = np.linspace(lo, hi, k + 1)[:-1]
    from skimage import measure
    regions = []
    for i, m in enumerate(masks):
        for r in measure.regionprops(measure.label(m)):
            regions.append((i, r.coords[:, 0], r.coords[:, 1], max(r.area, 1)))
    inv = (1 - masks).astype(bool)
    denom = max(float(inv.sum()), 1.0)
    srt = np.sort(amaps[inv])
    fpr = (srt.size - np.searchsorted(srt, ths, side="right")) / denom
    pro = np.zeros(len(ths))
    for i, rr, cc, a in regions:
        s = np.sort(amaps[i, rr, cc])
        pro += (s.size - np.searchsorted(s, ths, side="right")) / a
    pro /= max(len(regions), 1)
    keep = fpr < 0.3
    if keep.sum() < 3:
        return np.nan
    f, p = fpr[keep], pro[keep]
    f = f / f.max()
    return float(abs(np.trapz(p, f)))


rows = []
for cat in CATS:
    p = os.path.join(MAPS, f"{cat}.npz")
    if not os.path.isfile(p):
        continue
    d = np.load(p)
    d = {k: d[k] for k in d.files}
    n = d["x"].shape[0]
    masks = np.stack([d["seg"][i] for i in range(n)]).astype(np.uint8)
    maps = np.stack([baseline_score({**{k: d[k][i] for k in ("x", "x0", "z0")},
                                     "xk": d["xk"][i], "zk": d["zk"][i]}, 5)
                     for i in range(n)]).astype(np.float32)
    ref = aupro_rank(masks, maps, n_th=4000)
    for k in KS:
        rows.append(dict(category=cat, grid="uniform", K=k,
                         aupro=uniform_aupro(masks, maps, k), ref=ref))
        rows.append(dict(category=cat, grid="quantile", K=k,
                         aupro=aupro_rank(masks, maps, n_th=k), ref=ref))
    print(f"[{cat}] ref={ref:.4f}", flush=True)
    del d, maps

df = pd.DataFrame(rows)
df["err_pp"] = (df.aupro - df.ref) * 100
os.makedirs(os.path.dirname(os.path.join(HERE, "results")), exist_ok=True)
df.to_csv(os.path.join(HERE, "results", "grid_convergence.csv"), index=False)
g = df.groupby(["grid", "K"]).agg(err=("err_pp", "mean"), abs_err=("err_pp", lambda s: s.abs().mean()))
print("\n=== mean error vs the K=4000 quantile reference (pp) ===")
print(g.reset_index().pivot(index="K", columns="grid", values="err").to_string(float_format=lambda v: f"{v:+.3f}"))
print("\n=== mean |error| ===")
print(g.reset_index().pivot(index="K", columns="grid", values="abs_err").to_string(float_format=lambda v: f"{v:.3f}"))
