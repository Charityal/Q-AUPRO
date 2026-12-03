"""Re-run the key comparison with a converged quantile grid (K=1000).

The paper's tables used K=200, whose discretisation error vs the converged
reference is ~0.06 pp.  Since the inter-method differences are of the same
order, the null conclusion must be re-checked with K=1000 (error ~0.001 pp).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qaupro import aupro_rank                              # noqa: E402
from fuse_eval import (baseline_score, build_step_stack,          # noqa: E402
                       calibrate_normals, fuse, thresholds_global)
from fuse_eval_config import CATS                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--reference", default="x0")
    ap.add_argument("--sigma-step", type=float, default=3.0)
    ap.add_argument("--q", type=float, default=0.95)
    args = ap.parse_args()

    cats = CATS[args.dataset]
    test_dir = os.path.join(HERE, "maps", args.dataset, "test")
    train_dir = os.path.join(HERE, "maps", args.dataset, "train")
    cache = os.path.join(HERE, "calib", f"{args.dataset}_ref{args.reference}_sig{args.sigma_step:g}_K{args.steps}.npz")
    calib = calibrate_normals(train_dir, args.reference, args.sigma_step, args.steps, cats, cache)
    thr = thresholds_global(calib, args.q, args.steps)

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
        maps = {k: [] for k in ("baseline", "mean", "max", "gate", "med5")}
        for i in range(n):
            rec = {**{k: d[k][i] for k in ("x", "x0", "z0")}, "xk": d["xk"][i], "zk": d["zk"][i]}
            b = baseline_score(rec, args.steps)
            st = build_step_stack(rec, args.reference, args.sigma_step, args.steps)
            g, _ = fuse(st, thr, 1.0, 1.0, 0.0, 0.0, 0.0, "ap")
            maps["baseline"].append(b)
            maps["mean"].append(st.mean(axis=0))
            maps["max"].append(st.max(axis=0))
            maps["gate"].append(g)
            maps["med5"].append(median_filter(b, size=5))
        for tag, mm in maps.items():
            rows.append(dict(dataset=args.dataset, category=cat, config=tag,
                             aupro=aupro_rank(masks, np.stack(mm), n_th=args.k)))
        print(f"[{cat:12s}] done", flush=True)
        del d, maps

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.join(HERE, "results")), exist_ok=True)
    df.to_csv(os.path.join(HERE, "results", f"converged_{args.dataset}.csv"), index=False)
    macro = df.groupby("config", as_index=False).mean(numeric_only=True).sort_values("aupro", ascending=False)
    base = macro[macro.config == "baseline"].aupro.iloc[0]
    macro["delta_pp"] = (macro.aupro - base) * 100
    pd.set_option("display.width", 200)
    print(f"\n=== {args.dataset.upper()}  quantile AUPRO with K={args.k} (discretisation error ~0.001 pp) ===")
    print(macro[["config", "aupro", "delta_pp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
