"""Quantify the AUPRO artefact: AUPRO vs monotone transform strength.

For p in a grid we apply x -> x**p to the *same* baseline score maps.  Every such
transform is strictly monotone, so any ranking-based metric must be constant.
The standard MVTec-style AUPRO (200 uniform thresholds in [min,max]) instead
drifts by several points, because the transform moves the threshold grid; the
quantile-threshold AUPRO stays flat.

This is the core figure for the metric paper.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast          # noqa: E402
from qaupro import aupro_rank               # noqa: E402
from fuse_eval import baseline_score, build_step_stack  # noqa: E402

MAPS = os.path.join(HERE, "maps")
OUT = os.path.join(HERE, "results")
CATS = {"mvtec": ["bottle", "wood", "screw", "transistor", "carpet", "grid"],
        "visa": ["cashew", "pcb4", "chewinggum", "candle", "fryum", "pcb1"]}
PS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def main():
    rows = []
    for ds, cats in CATS.items():
        for cat in cats:
            p = os.path.join(MAPS, ds, "test", f"{cat}.npz")
            if not os.path.isfile(p):
                continue
            d = np.load(p)
            d = {k: d[k] for k in d.files}
            n = d["x"].shape[0]
            masks = np.stack([d["seg"][i] for i in range(n)]).astype(np.uint8)
            base = np.stack([baseline_score(
                {**{k: d[k][i] for k in ("x", "x0", "z0")}, "xk": d["xk"][i], "zk": d["zk"][i]}, 5)
                for i in range(n)]).astype(np.float32)
            for pw in PS:
                m = np.power(np.maximum(base, 0.0) + 1e-8, pw).astype(np.float32)
                rows.append(dict(dataset=ds, category=cat, p=pw,
                                 aupro_std=compute_pro_fast(masks, m),
                                 aupro_rank=aupro_rank(masks, m),
                                 zero_frac=float((m <= 0).mean())))
            print(f"[{ds}/{cat}] done", flush=True)
            del d, base

    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "transform_sweep.csv"), index=False)
    g = df.groupby(["dataset", "p"], as_index=False)[["aupro_std", "aupro_rank", "zero_frac"]].mean()
    pd.set_option("display.width", 200)
    for ds in g.dataset.unique():
        sub = g[g.dataset == ds]
        print(f"\n=== {ds.upper()} : AUPRO vs monotone transform x^p (same maps!) ===")
        print(sub[["p", "aupro_std", "aupro_rank"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        s = sub.aupro_std
        r = sub.aupro_rank
        print(f"  standard AUPRO range = {(s.max()-s.min())*100:.2f} pp   "
              f"quantile AUPRO range = {(r.max()-r.min())*100:.2f} pp")


if __name__ == "__main__":
    main()
