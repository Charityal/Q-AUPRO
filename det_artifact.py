"""Does the AUPRO defect depend on the detector?  Evaluate several detector
families with the standard and the quantile-threshold AUPRO.

For each (detector, dataset) it reports
  * pixel AUROC  - sanity check that the detector is not a straw man
  * AUPRO standard vs quantile at p=1
  * the swing of each estimator over a grid of monotone transforms s -> s^p
  * the correlation between |bias| and the score map's dynamic range max/p99
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast   # noqa: E402
from qaupro import aupro_rank        # noqa: E402
from fuse_eval_config import CATS          # noqa: E402
from sklearn.metrics import roc_auc_score   # noqa: E402

PS = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]
DETS = ["vae_recon", "padim", "pca_patch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--maps-det", default=os.path.join(HERE, "maps_det"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--detectors", default=",".join(DETS))
    args = ap.parse_args()

    rows = []
    for det in args.detectors.split(","):
        for cat in CATS[args.dataset]:
            p = os.path.join(args.maps_det, det, args.dataset, "test", f"{cat}.npz")
            if not os.path.isfile(p):
                continue
            d = np.load(p)
            score = d["score"].astype(np.float32)
            seg = d["seg"].astype(np.uint8)
            if not seg.any():
                continue
            flat = score.reshape(-1)
            p99 = float(np.percentile(flat, 99)) + 1e-12
            dyn = float(flat.max() / p99)
            try:
                au = float(roc_auc_score(seg.reshape(-1), flat))
            except Exception:
                au = float("nan")
            row = {"dataset": args.dataset, "detector": det, "category": cat,
                   "dynamic_range": dyn, "auroc": au, "std": {}, "rank": {}}
            for pw in PS:
                m = np.power(np.maximum(score, 0.0) + 1e-8, pw).astype(np.float32)
                row["std"][pw] = compute_pro_fast(seg, m)
                row["rank"][pw] = aupro_rank(seg, m)
            rows.append(row)
            print(f"[{det}/{cat:12s}] std(p=1)={row['std'][1.0]:.4f} rank(p=1)={row['rank'][1.0]:.4f} "
                  f"dyn={dyn:.1f}", flush=True)
            del d

    # flatten
    flat_rows = []
    for r in rows:
        for pw in PS:
            flat_rows.append(dict(dataset=r["dataset"], detector=r["detector"], category=r["category"],
                                  p=pw, aupro_std=r["std"][pw], aupro_rank=r["rank"][pw],
                                  dynamic_range=r["dynamic_range"], auroc=r["auroc"]))
    df = pd.DataFrame(flat_rows)
    df["bias_pp"] = (df.aupro_std - df.aupro_rank) * 100
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, f"det_artifact_{args.dataset}.csv"), index=False)

    pd.set_option("display.width", 220)
    print(f"\n=== {args.dataset.upper()}: per-detector summary ===")
    out = []
    for det, sub in df.groupby("detector"):
        base = sub[sub.p == 1.0]
        swing_std = sub.groupby("category").aupro_std.agg(lambda s: s.max() - s.min()).mean() * 100
        swing_rank = sub.groupby("category").aupro_rank.agg(lambda s: s.max() - s.min()).mean() * 100
        out.append(dict(detector=det,
                        auroc=base.auroc.mean(),
                        aupro_std=base.aupro_std.mean(),
                        aupro_rank=base.aupro_rank.mean(),
                        bias_pp=(base.aupro_std - base.aupro_rank).mean() * 100,
                        swing_std_pp=swing_std,
                        swing_rank_pp=swing_rank,
                        dyn_mean=base.dynamic_range.mean(),
                        corr_dyn=np.corrcoef(sub.bias_pp.abs(), sub.dynamic_range)[0, 1]))
    out = pd.DataFrame(out).sort_values("swing_std_pp", ascending=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out.to_csv(os.path.join(args.out_dir, f"det_summary_{args.dataset}.csv"), index=False)


if __name__ == "__main__":
    main()
