"""Artefact-free comparison of every design choice under Q-AUPRO.

For each category this evaluates the final-state baseline together with the
candidate aggregation rules (cross-step mean, cross-step maximum, persistence
gate, median filter) and reports the macro average under the monotone-invariant
metric.  The point of the script is that under Q-AUPRO every rule lands within a
fraction of a point of the baseline, whereas under the value-uniform estimator
the same rules appear to differ by several points.

Usage
-----
    python baseline_eval.py --dataset mvtec
    python baseline_eval.py --dataset visa --steps 5
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fuse_eval import (baseline_score, build_step_stack,  # noqa: E402
                       calibrate_normals, fuse, thresholds_global)
from fuse_eval_config import CATS  # noqa: E402
from qaupro import aupro_rank  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mvtec")
    ap.add_argument("--maps-dir", default=os.path.join(HERE, "maps"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--categories", default="",
                    help="comma separated subset, e.g. bottle,wood (default: all)")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--reference", default="x0")
    ap.add_argument("--sigma-step", type=float, default=3.0)
    ap.add_argument("--q", type=float, default=0.95)
    args = ap.parse_args()

    cats = args.categories.split(",") if args.categories else CATS[args.dataset]
    test_dir = os.path.join(args.maps_dir, args.dataset, "test")
    train_dir = os.path.join(args.maps_dir, args.dataset, "train")
    cache = os.path.join(HERE, "calib",
                         f"{args.dataset}_ref{args.reference}"
                         f"_sig{args.sigma_step:g}_K{args.steps}.npz")
    calib = calibrate_normals(train_dir, args.reference, args.sigma_step,
                              args.steps, cats, cache)
    thr = thresholds_global(calib, args.q, args.steps)

    rows = []
    for cat in cats:
        p = os.path.join(test_dir, f"{cat}.npz")
        if not os.path.isfile(p):
            continue
        d = np.load(p)
        d = {k: d[k] for k in d.files}
        n = d["x"].shape[0]
        masks = [d["seg"][i] for i in range(n)]
        if not any(m.any() for m in masks):
            continue
        maps = {k: [] for k in ("baseline", "baseline_sqrt", "mean_a1", "mean_a05",
                                "tmax_a1", "tmax_a05", "gate_q95", "med5")}
        for i in range(n):
            rec = {**{k: d[k][i] for k in ("x", "x0", "z0")},
                   "xk": d["xk"][i], "zk": d["zk"][i]}
            b = baseline_score(rec, args.steps)
            st = build_step_stack(rec, args.reference, args.sigma_step, args.steps)
            maps["baseline"].append(b)
            maps["baseline_sqrt"].append(np.sqrt(np.maximum(b, 0.0) + 1e-8))
            maps["mean_a1"].append(st.mean(axis=0))
            maps["mean_a05"].append(np.sqrt(np.maximum(st.mean(axis=0), 0.0) + 1e-8))
            maps["tmax_a1"].append(st.max(axis=0))
            maps["tmax_a05"].append(np.sqrt(np.maximum(st.max(axis=0), 0.0) + 1e-8))
            g, _ = fuse(st, thr, 1.0, 1.0, 0.0, 0.0, 0.0, "ap")
            maps["gate_q95"].append(g)
            maps["med5"].append(median_filter(b, size=5))
        for tag, mm in maps.items():
            rows.append({"dataset": args.dataset, "category": cat, "config": tag,
                         "aupro_rank": aupro_rank(masks, np.stack(mm))})
        print(f"[{cat:12s}] n={n:4d} done", flush=True)
        del d, maps

    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, f"aupro_rank_{args.dataset}.csv"), index=False)
    macro = (df.groupby("config", as_index=False).mean(numeric_only=True)
             .sort_values("aupro_rank", ascending=False))
    macro.to_csv(os.path.join(args.out_dir, f"aupro_rank_macro_{args.dataset}.csv"),
                 index=False)
    base = macro[macro.config == "baseline"].aupro_rank.iloc[0]
    pd.set_option("display.width", 200)
    print(f"\n=== {args.dataset.upper()} Q-AUPRO (monotone-transform safe) ===")
    macro["delta_vs_base"] = macro.aupro_rank - base
    print(macro[["config", "aupro_rank", "delta_vs_base"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
