"""Controlled simulation: bias of the standard AUPRO as a function of score skew.

On real data the bias correlates with skewness, but correlation is not causation
and the ranking also changes across categories.  Here we build synthetic score
maps with *known* masks and a *tunable* score distribution, keep the defect
signal and the ranking rule fixed, and vary only the shape of the background
noise.  That isolates the mechanism.

Conditions
----------
gamma(k)      background drawn from Gamma(shape=k); k -> 0 gives a highly skewed,
              sparse map (like a diffusion score map), k -> large gives a
              symmetric one.
zero-inflated a gamma map with a fraction z of pixels set exactly to zero, which
              mimics what a hard persistence gate does to the score map.

For every condition we apply s -> s**p (purely monotone) and report the standard
200-uniform-threshold AUPRO and the quantile-threshold AUPRO.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import skew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast   # noqa: E402
from qaupro import aupro_rank        # noqa: E402

OUT = os.path.join(HERE, "results")
H = W = 256
N = 40
PS = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]


def make_condition(kind, param, seed):
    """Return (masks, maps) for one condition."""
    rng = np.random.default_rng(seed)
    masks, maps = [], []
    for _ in range(N):
        if kind == "gamma":
            bg = rng.gamma(shape=param, scale=1.0 / param, size=(H, W))
        else:
            bg = rng.gamma(shape=1.0, scale=1.0, size=(H, W))
            bg = np.where(rng.random((H, W)) < param, 0.0, bg)
        bg = gaussian_filter(bg, sigma=1.5)

        # one elliptical defect, amplitude fixed relative to the background level
        cy, cx = rng.integers(60, H - 60), rng.integers(60, W - 60)
        ry, rx = rng.integers(8, 22), rng.integers(8, 22)
        yy, xx = np.mgrid[0:H, 0:W]
        blob = np.exp(-(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) / 2.0)
        mask = (blob > 0.5).astype(np.uint8)
        amp = 1.2 + 1.5 * rng.random()
        score = bg + amp * blob
        masks.append(mask)
        maps.append(score.astype(np.float32))
    return np.stack(masks), np.stack(maps)


def main():
    conditions = [("gamma", k, f"gamma k={k}") for k in (0.25, 0.5, 1.0, 2.0, 5.0, 20.0)]
    conditions += [("zero", z, f"zero-inflated z={z}") for z in (0.2, 0.5, 0.8)]

    rows = []
    for ci, (kind, param, label) in enumerate(conditions):
        masks, maps = make_condition(kind, param, seed=100 + ci)
        flat = maps.reshape(-1)[::13]
        rows.append(dict(cond=label, kind=kind, param=param, p=1.0,
                         aupro_std=np.nan, aupro_rank=np.nan,
                         skew=float(skew(flat)),
                         zero_frac=float((maps.reshape(-1) <= 0).mean()),
                         keep=True))
        for pw in PS:
            m = np.power(maps, pw).astype(np.float32)
            rows.append(dict(cond=label, kind=kind, param=param, p=pw,
                             aupro_std=compute_pro_fast(masks, m),
                             aupro_rank=aupro_rank(masks, m),
                             skew=float(skew(flat)), zero_frac=float((flat <= 0).mean())))
        print(f"[{label:22s}] done", flush=True)

    df = pd.DataFrame(rows)
    df["bias_pp"] = (df.aupro_std - df.aupro_rank) * 100
    df = df[df.aupro_std.notna()]
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "sim_bias.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== synthetic maps: standard vs quantile AUPRO ===")
    for cond in df.cond.unique():
        sub = df[df.cond == cond]
        s = sub.aupro_std
        print(f"{cond:24s} skew={sub['skew'].iloc[0]:6.2f}  zero={sub['zero_frac'].iloc[0]:.2f}  "
              f"std AUPRO range={((s.max()-s.min())*100):6.2f} pp   "
              f"quantile AUPRO range={((sub.aupro_rank.max()-sub.aupro_rank.min())*100):5.3f} pp   "
              f"max sqrt-gain={((sub[sub.p==0.5].aupro_std.iloc[0]-sub[sub.p==1.0].aupro_std.iloc[0])*100):+.2f} pp")
    print(f"\ncorr(|bias|, skew) = {np.corrcoef(df.bias_pp.abs(), df['skew'])[0,1]:+.3f}")
    print("-> results/sim_bias.csv")


if __name__ == "__main__":
    main()
