"""Second controlled simulation: is the bias governed by the dynamic range?

Hypothesis: the uniform-threshold grid wastes most of its 200 thresholds in the
region above the 99th percentile, where very few pixels live.  The larger
max/p99, the fewer effective samples on the curve, and the larger the bias.

We keep the background and the defect identical across conditions and only add a
handful of extreme "hot" pixels with value r * p99(r).  If the hypothesis holds,
the bias grows monotonically with the dynamic range while the quantile metric
stays exactly flat.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast   # noqa: E402
from qaupro import aupro_rank        # noqa: E402

OUT = os.path.join(HERE, "results")
H = W = 256
N = 40
RS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]


def make_maps(ratio, seed):
    rng = np.random.default_rng(seed)
    masks, maps = [], []
    for _ in range(N):
        bg = gaussian_filter(rng.gamma(2.0, 0.5, size=(H, W)), sigma=1.5)
        cy, cx = rng.integers(60, H - 60), rng.integers(60, W - 60)
        ry, rx = rng.integers(8, 22), rng.integers(8, 22)
        yy, xx = np.mgrid[0:H, 0:W]
        blob = np.exp(-(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) / 2.0)
        score = bg + 2.0 * blob
        if ratio > 1:
            p99 = np.percentile(score, 99)
            n_hot = rng.integers(3, 9)
            idx = rng.integers(0, H * W, n_hot)
            score.reshape(-1)[idx] = ratio * p99
        masks.append((blob > 0.5).astype(np.uint8))
        maps.append(score.astype(np.float32))
    return np.stack(masks), np.stack(maps)


def main():
    rows = []
    for i, r in enumerate(RS):
        masks, maps = make_maps(r, seed=500 + i)
        flat = maps.reshape(-1)
        p99 = float(np.percentile(flat, 99))
        p50 = float(np.percentile(flat, 50)) + 1e-12
        dyn = float(flat.max() / p99)
        for pw in (0.5, 1.0, 2.0, 4.0):
            m = np.power(np.maximum(maps, 0.0), pw).astype(np.float32)
            rows.append(dict(ratio=r, dynamic_range=dyn, max_over_p50=float(flat.max() / p50),
                             p=pw,
                             aupro_std=compute_pro_fast(masks, m),
                             aupro_rank=aupro_rank(masks, m)))
        print(f"[ratio={r:6.1f} dyn={dyn:7.1f}] done", flush=True)

    df = pd.DataFrame(rows)
    df["bias_pp"] = (df.aupro_std - df.aupro_rank) * 100
    os.makedirs(os.path.dirname(os.path.join(HERE, "results")), exist_ok=True)
    df.to_csv(os.path.join(OUT, "sim_dynamic_range.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n=== synthetic maps: bias vs dynamic range (defect & ranking unchanged) ===")
    print(df.pivot_table(index="ratio", columns="p", values="bias_pp").to_string(
        float_format=lambda v: f"{v:+7.2f}"))
    print("\nquantile-AUPRO spread across p, per ratio:")
    print(df.groupby("ratio").aupro_rank.agg(lambda s: (s.max() - s.min()) * 100).to_string(
        float_format=lambda v: f"{v:.4f} pp"))
    sub = df[df.p == 1.0]
    print(f"\ncorr(bias@ p=1, dynamic_range) = {np.corrcoef(sub.bias_pp.abs(), sub.dynamic_range)[0,1]:+.3f}")
    print("-> results/sim_dynamic_range.csv")


if __name__ == "__main__":
    main()
