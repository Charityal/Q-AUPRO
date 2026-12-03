"""Evaluate a whole grid of fusion variants in one pass over the dumped maps.

Maps are loaded once per category and the per-step score stack is computed once
per (reference, sigma_step) group, then every fusion variant in that group is
evaluated from the same stack.  This turns a 20-config ablation table from
~20 GPU runs into a single CPU pass.

Outputs (under results/sweep_<dataset>/):
    per_category.csv   one row per (config, category)
    image_scores.csv   one row per (config, category, image)
    macro.csv          macro average per config
    configs.json       the exact definition of every config
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fuse_eval import (EPS, apply_filter, baseline_score, build_step_stack,  # noqa: E402
                       calibrate_normals, evaluate_collection, fuse, thresholds_global)
from fuse_eval_config import CATS  # noqa: E402


def get_configs(dataset):
    """Every variant we want in the ablation table."""
    c = []
    # --- cheap post-hoc competitors on the original single-state score ---
    c.append(dict(tag="baseline", group="base", fusion="base", sigma_final=0.0))
    for s in (1.0, 2.0, 3.0, 4.0):
        c.append(dict(tag=f"base_gauss{s:g}", group="base", fusion="base", sigma_final=s))
    for k in (3, 5, 7):
        c.append(dict(tag=f"base_med{k}", group="base", fusion="base", sigma_final=0.0, filt="median", ksize=k))
    # --- cross-step averaging only (no persistence) ---
    c.append(dict(tag="A_only", group="x_s2", fusion="ap", alpha=1.0, beta=0.0, sigma_final=0.0))
    c.append(dict(tag="Asqrt_only", group="x_s2", fusion="ap", alpha=0.5, beta=0.0, sigma_final=0.0))
    if dataset == "mvtec":
        for s in (1.0, 2.0, 3.0):
            c.append(dict(tag=f"Asqrt_gauss{s:g}", group="x_s2", fusion="ap", alpha=0.5, beta=0.0, sigma_final=s))
    # --- persistence gate alone / gate on the original score / hybrid ---
    c.append(dict(tag="P_only_q95", group="x_s2", fusion="p0", beta=1.0, sigma_final=0.0, q=0.95))
    c.append(dict(tag="gate_only_q95", group="x_s2", fusion="gate", alpha=1.0, beta=1.0, sigma_final=0.0, q=0.95))
    c.append(dict(tag="hybrid_q95", group="x_s2", fusion="hybrid", alpha=1.0, beta=1.0, sigma_final=0.0, q=0.95))
    # --- the current method across the persistence quantile ---
    for q in (0.80, 0.85, 0.90, 0.95, 0.99):
        c.append(dict(tag=f"AP_q{int(round(q*100))}", group="x_s2", fusion="ap",
                      alpha=0.5, beta=1.0, sigma_final=1.0, q=q))
    c.append(dict(tag="AP_q95_nosmooth", group="x_s2", fusion="ap", alpha=0.5, beta=1.0,
                  sigma_final=0.0, q=0.95))
    c.append(dict(tag="AP_q95_pixgate", group="x_s2", fusion="ap", alpha=0.5, beta=1.0,
                  sigma_final=1.0, gate="pixelwise", zgate=3.0))
    # --- reference / per-step smoothing fix ---
    c.append(dict(tag="AP_q95_refx0", group="x0_s3", fusion="ap", alpha=0.5, beta=1.0,
                  sigma_final=1.0, q=0.95))
    c.append(dict(tag="A_only_refx0", group="x0_s3", fusion="ap", alpha=1.0, beta=0.0,
                  sigma_final=0.0))
    c.append(dict(tag="AP_q95_refx0s2", group="x0_s2", fusion="ap", alpha=0.5, beta=1.0,
                  sigma_final=1.0, q=0.95))
    c.append(dict(tag="AP_q95_refx0_nosmooth", group="x0_s3", fusion="ap", alpha=0.5, beta=1.0,
                  sigma_final=0.0, q=0.95))
    return c


GROUPS = {
    "x_s2": dict(reference="x", sigma_step=2.0, calib="x_s2"),
    "x0_s3": dict(reference="x0", sigma_step=3.0, calib="x0_s3"),
    "x0_s2": dict(reference="x0", sigma_step=2.0, calib="x0_s2"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mvtec", "visa"], required=True)
    ap.add_argument("--maps-dir", default=os.path.join(HERE, "maps"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--categories", default="")
    ap.add_argument("--top-percent", type=float, default=1.0)
    ap.add_argument("--max-per-cat", type=int, default=0)
    args = ap.parse_args()

    cats = args.categories.split(",") if args.categories else CATS[args.dataset]
    test_dir = os.path.join(args.maps_dir, args.dataset, "test")
    train_dir = os.path.join(args.maps_dir, args.dataset, "train")
    out_dir = os.path.join(args.out_dir, f"sweep_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)

    configs = get_configs(args.dataset)
    with open(os.path.join(out_dir, "configs.json"), "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=2)

    # ---------- calibrations ----------
    calib = {}
    thr_cache = {}
    for gname, g in GROUPS.items():
        used = [c for c in configs if c["group"] == gname]
        if not used:
            continue
        cache = os.path.join(HERE, "calib", f"{args.dataset}_ref{g['reference']}_sig{g['sigma_step']:g}_K{args.steps}.npz")
        calib[gname] = calibrate_normals(train_dir, g["reference"], g["sigma_step"], args.steps, cats, cache)
        print(f"[calib:{gname}] n={int(calib[gname]['n'])}", flush=True)
        for q in sorted({c.get("q", 0.95) for c in used if c.get("gate", "global") == "global"}):
            thr_cache[(gname, q)] = thresholds_global(calib[gname], q, args.steps)
            print(f"  q={q:.2f} thr={np.round(thr_cache[(gname, q)], 5)}", flush=True)

    rows, img_rows = [], []

    def _unused_run_config(cfg, cat, d, stack_fn):
        n = d["x"].shape[0]
        labels = d["label"].astype(int)
        masks = [d["seg"][i] for i in range(n)]
        maps = []
        for i in range(n):
            maps.append(stack_fn(i, cfg))
        r = evaluate_collection(maps, masks, labels, args.top_percent, pixel_extra=False)
        mx, tp = r.pop("_image_scores")
        r.update({"config": cfg["tag"], "dataset": args.dataset, "category": cat,
                  "n": n, "n_anom": int(labels.sum())})
        rows.append(r)
        for j in range(n):
            img_rows.append({"config": cfg["tag"], "dataset": args.dataset, "category": cat,
                             "label": int(labels[j]), "max_score": float(mx[j]),
                             "top_score": float(tp[j])})

    base_cfgs = [c for c in configs if c["group"] == "base"]
    real_groups = [(g, [c for c in configs if c["group"] == g]) for g in GROUPS]

    t_all = time.perf_counter()
    for ci, cat in enumerate(cats):
        p = os.path.join(test_dir, f"{cat}.npz")
        if not os.path.isfile(p):
            print(f"[miss] {cat}")
            continue
        d = np.load(p)
        d = {k: d[k] for k in d.files}
        if args.max_per_cat:
            n = min(args.max_per_cat, d["x"].shape[0])
            d = {k: v[:n] for k, v in d.items()}
        t0 = time.perf_counter()

        # original single-state score, shared by the baseline family and the gate/hybrid variants
        base_maps = []
        for i in range(d["x"].shape[0]):
            base_maps.append(baseline_score({**{k: d[k][i] for k in ("x", "x0", "z0")},
                                             "xk": d["xk"][i], "zk": d["zk"][i]}, args.steps))

        if base_cfgs:
            n = d["x"].shape[0]
            labels = d["label"].astype(int)
            masks = [d["seg"][i] for i in range(n)]
            for cfg in base_cfgs:
                maps = [apply_filter(base_maps[i], cfg.get("sigma_final", 0.0),
                                     cfg.get("filt", "gauss"), cfg.get("ksize", 5))
                        for i in range(n)]
                r = evaluate_collection(maps, masks, labels, args.top_percent, pixel_extra=False)
                mx, tp = r.pop("_image_scores")
                r.update({"config": cfg["tag"], "dataset": args.dataset, "category": cat,
                          "n": n, "n_anom": int(labels.sum())})
                rows.append(r)
                for j in range(n):
                    img_rows.append({"config": cfg["tag"], "dataset": args.dataset, "category": cat,
                                     "label": int(labels[j]), "max_score": float(mx[j]),
                                     "top_score": float(tp[j])})

        for gname, cfgs in real_groups:
            if not cfgs:
                continue
            g = GROUPS[gname]
            stacks = [build_step_stack({**{k: d[k][i] for k in ("x", "x0", "z0")},
                                        "xk": d["xk"][i], "zk": d["zk"][i]},
                                       g["reference"], g["sigma_step"], args.steps)
                      for i in range(d["x"].shape[0])]
            for cfg in cfgs:
                gate = cfg.get("gate", "global")
                thr = thr_cache.get((gname, cfg.get("q", 0.95))) if gate == "global" else None
                maps = []
                for i, st in enumerate(stacks):
                    use_base = base_maps[i] if cfg["fusion"] in ("gate", "hybrid") else None
                    m, _ = fuse(st, thr, cfg.get("alpha", 0.5), cfg.get("beta", 1.0),
                                cfg.get("gamma", 0.0), cfg.get("delta", 0.0),
                                cfg.get("sigma_final", 1.0), cfg["fusion"], base=use_base,
                                pix_mean=calib[gname]["pix_mean"] if gate == "pixelwise" else None,
                                pix_std=calib[gname]["pix_std"] if gate == "pixelwise" else None,
                                zgate=cfg.get("zgate", 3.0),
                                filt=cfg.get("filt", "gauss"), ksize=cfg.get("ksize", 5))
                    maps.append(m)
                n = d["x"].shape[0]
                labels = d["label"].astype(int)
                masks = [d["seg"][i] for i in range(n)]
                r = evaluate_collection(maps, masks, labels, args.top_percent, pixel_extra=False)
                mx, tp = r.pop("_image_scores")
                r.update({"config": cfg["tag"], "dataset": args.dataset, "category": cat,
                          "n": n, "n_anom": int(labels.sum())})
                rows.append(r)
                for j in range(n):
                    img_rows.append({"config": cfg["tag"], "dataset": args.dataset, "category": cat,
                                     "label": int(labels[j]), "max_score": float(mx[j]),
                                     "top_score": float(tp[j])})
            del stacks

        print(f"[{ci+1}/{len(cats)}] {cat:12s} n={d['x'].shape[0]:4d}  "
              f"{time.perf_counter()-t0:5.1f}s  ({len(configs)} configs)", flush=True)
        del d, base_maps

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_category.csv"), index=False)
    df.groupby("config", as_index=False).mean(numeric_only=True).to_csv(
        os.path.join(out_dir, "macro.csv"), index=False)
    pd.DataFrame(img_rows).to_csv(os.path.join(out_dir, "image_scores.csv"), index=False)
    print(f"[done] {(time.perf_counter()-t_all)/60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()

