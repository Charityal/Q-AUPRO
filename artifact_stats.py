"""Characterise *when* the standard AUPRO is unreliable.

For every category we take the baseline score maps and apply a family of global
monotone transforms s -> s**p (all rankings preserved by construction).  For each
transformed map we record

    aupro_std    standard 200-uniform-threshold AUPRO
    aupro_rank   quantile-threshold AUPRO (invariant)
    bias         aupro_std - aupro_rank
    zero_frac    fraction of pixels at the map minimum
    skew, kurt   shape of the pooled score distribution
    p99_over_p50 dynamic-range ratio

and then correlate the bias with the distribution statistics, so the paper can
state a concrete diagnostic ("the bias grows with point mass at the minimum /
with skewness") instead of only showing the worst case.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast          # noqa: E402
from qaupro import aupro_rank               # noqa: E402
from fuse_eval import baseline_score              # noqa: E402
from fuse_eval_config import CATS                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--maps-dir", default=os.path.join(HERE, "maps"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--ps", default="0.1,0.2,0.35,0.5,0.7,1.0,1.4,2.0,2.8,4.0")
    args = ap.parse_args()

    ps = [float(v) for v in args.ps.split(",")]
    cats = CATS[args.dataset]
    test_dir = os.path.join(args.maps_dir, args.dataset, "test")
    rows = []
    for cat in cats:
        p = os.path.join(test_dir, f"{cat}.npz")
        if not os.path.isfile(p):
            continue
        d = np.load(p)
        d = {k: d[k] for k in d.files}
        n = d["x"].shape[0]
        masks = np.stack([d["seg"][i] for i in range(n)]).astype(np.uint8)
        if not masks.any():
            continue
        base = np.stack([baseline_score({**{k: d[k][i] for k in ("x", "x0", "z0")},
                                         "xk": d["xk"][i], "zk": d["zk"][i]}, args.steps)
                         for i in range(n)]).astype(np.float32)
        mn = float(base.min())
        for pw in ps:
            m = np.power(np.maximum(base - mn, 0.0) + 1e-8, pw).astype(np.float32)
            flat = m.reshape(-1)
            sample = flat[::11]
            rows.append(dict(
                dataset=args.dataset, category=cat, p=pw,
                aupro_std=compute_pro_fast(masks, m),
                aupro_rank=aupro_rank(masks, m),
                zero_frac=float((flat <= np.float32(1e-8)).mean()),
                skew=float(skew(sample)), kurt=float(kurtosis(sample)),
                p99_over_p50=float(np.percentile(sample, 99) / (np.percentile(sample, 50) + 1e-12)),
                gini=float(np.mean(np.abs(sample[:, None] - sample[None, :])) / (2 * sample.mean() + 1e-12))
                if sample.size <= 4096 else np.nan,
            ))
        print(f"[{cat:12s}] n={n:4d}  ps={len(ps)}", flush=True)
        del d, base

    df = pd.DataFrame(rows)
    df["bias"] = (df.aupro_std - df.aupro_rank) * 100
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"artifact_stats_{args.dataset}.csv")
    df.to_csv(out, index=False)

    pd.set_option("display.width", 220)
    print(f"\n=== {args.dataset.upper()}: bias (pp) vs transform exponent ===")
    g = df.groupby("p", as_index=False).agg(aupro_std=("aupro_std", "mean"),
                                            aupro_rank=("aupro_rank", "mean"),
                                            bias=("bias", "mean"),
                                            zero_frac=("zero_frac", "mean"),
                                            skew=("skew", "mean"))
    print(g.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\n=== correlation of |bias| with distribution shape "
          f"(n={len(df)} category-transform pairs) ===")
    for col in ("zero_frac", "skew", "kurt", "p99_over_p50"):
        r = np.corrcoef(np.abs(df.bias), df[col])[0, 1]
        print(f"  corr(|bias|, {col:12s}) = {r:+.3f}")
    print(f"\n  bias range: [{df.bias.min():+.2f}, {df.bias.max():+.2f}] pp")
    print(f"  |bias| > 1 pp in {int((df.bias.abs() > 1).mean()*100)}% of cases")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
