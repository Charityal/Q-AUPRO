"""CPU-only fusion + evaluation engine.

Reads the per-category trajectory dumps produced by ``dump_trajectory.py`` and
evaluates any combination of the design choices we want to ablate:

  --reference {x,x0}        reference image for the per-step discrepancy
  --sigma-step              gaussian sigma applied to each step's image map
  --q                       persistence threshold quantile (normal calibration)
  --gate {global,pixelwise} how the persistence threshold is built
  --alpha/--beta/--gamma/--delta   evidence weights
  --sigma-final             gaussian sigma applied to the fused map
  --fusion {ap, hybrid}     A^a P^b  vs  max(A, S_final) * P^b

It reproduces the original baseline score exactly (same reference/smoothing/
clipping), so the baseline column is directly comparable with the stored logs.

Example
-------
    python fuse_eval.py --dataset mvtec --tag base --baseline-only
    python fuse_eval.py --dataset mvtec --tag ap_q95 --alpha .5 --beta 1 --q .95
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.transform import resize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from metrics_lib import (compute_pro_fast as compute_pro, f1_max_score,  # noqa: E402
                         roc_auc_score, average_precision_score)

EPS = 1e-6


# --------------------------------------------------------------------------- #
# per-step discrepancy (identical maths to the original evaluation script)
# --------------------------------------------------------------------------- #
def image_map_from(xk, ref, clip=0.4, scale=2.5, sigma=2.0):
    diff = np.abs(xk.astype(np.float32) - ref.astype(np.float32))
    diff = diff.max(axis=0)                     # channel max
    diff = np.clip(diff, 0.0, clip) * scale
    return gaussian_filter(diff, sigma=sigma).astype(np.float32)


def latent_map_from(zk, z0, clip=0.2, scale=5.0, sigma=1.0, size=None):
    diff = np.abs(zk.astype(np.float32) - z0.astype(np.float32)).mean(axis=0)
    diff = np.clip(diff, 0.0, clip) * scale
    diff = gaussian_filter(diff, sigma=sigma).astype(np.float32)
    if size is not None and diff.shape != tuple(size):
        diff = resize(diff, tuple(size)).astype(np.float32)
    return diff


def step_score(imap, lmap):
    return np.sqrt(np.clip(imap * lmap, 0.0, None) + EPS).astype(np.float32)


# --------------------------------------------------------------------------- #
def load_category(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def build_step_stack(rec, reference, sigma_step, k_max):
    """(K,H,W) float32 stack of per-step scores for one image."""
    ref = rec["x0"] if reference == "x0" else rec["x"]
    z0 = rec["z0"]
    size = ref.shape[1:]
    out = []
    for k in range(k_max):
        imap = image_map_from(rec["xk"][k], ref, sigma=sigma_step)
        lmap = latent_map_from(rec["zk"][k], z0, size=size)
        out.append(step_score(imap, lmap))
    return np.stack(out, axis=0)


def baseline_score(rec, k_max):
    """Original DeCo-Diff final-state score (reference x0, sigma_img = 3)."""
    imap = image_map_from(rec["xk"][k_max - 1], rec["x0"], sigma=3.0)
    lmap = latent_map_from(rec["zk"][k_max - 1], rec["z0"], size=rec["x0"].shape[1:])
    return step_score(imap, lmap)


# --------------------------------------------------------------------------- #
def calibrate_normals(train_dir, reference, sigma_step, k_max, cats, cache_path=None):
    """Global per-step Q-quantile is handled at fusion time from the stored
    normal step scores; here we store the flattened normal step scores per depth
    and the per-pixel moments needed by the pixelwise gate."""
    if cache_path and os.path.isfile(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}
    per_depth = {k: [] for k in range(k_max)}
    per_pixel_sum = np.zeros((k_max, 256, 256), dtype=np.float64)
    per_pixel_sq = np.zeros((k_max, 256, 256), dtype=np.float64)
    n = 0
    for cat in cats:
        p = os.path.join(train_dir, f"{cat}.npz")
        if not os.path.isfile(p):
            continue
        d = load_category(p)
        for i in range(d["x"].shape[0]):
            rec = {k: d[k][i] for k in ("x", "x0", "z0")}
            rec["xk"] = d["xk"][i]
            rec["zk"] = d["zk"][i]
            stack = build_step_stack(rec, reference, sigma_step, k_max)
            for k in range(k_max):
                per_depth[k].append(stack[k][::3, ::3].reshape(-1))
                per_pixel_sum[k] += stack[k]
                per_pixel_sq[k] += stack[k].astype(np.float64) ** 2
            n += 1
        print(f"  [calib] {cat}: {d['x'].shape[0]} normal images (total {n})", flush=True)
    mean = per_pixel_sum / max(n, 1)
    std = np.sqrt(np.maximum(per_pixel_sq / max(n, 1) - mean ** 2, 1e-12))
    out = {"n": np.int32(n), "pix_mean": mean.astype(np.float32), "pix_std": std.astype(np.float32)}
    for k in range(k_max):
        out[f"depth_{k}"] = np.concatenate(per_depth[k]).astype(np.float32)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


def thresholds_global(calib, q, k_max):
    return np.array([np.quantile(calib[f"depth_{k}"], q) for k in range(k_max)], dtype=np.float32)


# --------------------------------------------------------------------------- #
def apply_filter(m, sigma_final=0.0, filt="gauss", ksize=5):
    if filt == "median":
        from scipy.ndimage import median_filter
        return median_filter(m.astype(np.float32), size=ksize).astype(np.float32)
    if sigma_final and sigma_final > 0:
        return gaussian_filter(m.astype(np.float32), sigma=sigma_final).astype(np.float32)
    return m.astype(np.float32)


def fuse(stack, thr, alpha, beta, gamma, delta, sigma_final, fusion, base=None,
         pix_mean=None, pix_std=None, zgate=3.0, filt="gauss", ksize=5):
    if fusion == "base":
        # cheap post-hoc competitor: the original single-state score only
        return apply_filter(base, sigma_final, filt, ksize), None

    amplitude = stack.mean(axis=0).astype(np.float32)
    if pix_mean is not None:
        persistence = (stack > (pix_mean + zgate * pix_std)).mean(axis=0).astype(np.float32)
    else:
        persistence = (stack > np.asarray(thr, dtype=np.float32)[:, None, None]).mean(axis=0).astype(np.float32)
    cv = stack.std(axis=0) / (amplitude + EPS)
    consistency = np.clip(1.0 - cv, 0.0, 1.0).astype(np.float32)
    convergence = np.maximum(stack[0] - stack[-1], 0.0).astype(np.float32)

    if fusion == "gate":
        # persistence gate applied to the original score, no cross-step averaging
        fused = np.power(np.maximum(base, 0.0) + EPS, alpha) * np.power(persistence + EPS, beta)
    elif fusion == "p0":
        # persistence gate alone (alpha=0), used to price the gate itself
        fused = np.power(persistence + EPS, beta)
    elif fusion == "hybrid":
        evidence = np.maximum(amplitude, base) if base is not None else amplitude
        fused = np.power(evidence + EPS, alpha) * np.power(persistence + EPS, beta)
    else:
        fused = (np.power(amplitude + 1e-8, alpha)
                 * np.power(persistence + EPS, beta)
                 * np.power(consistency + EPS, gamma)
                 * np.power(1.0 + convergence, delta))
    return apply_filter(fused, sigma_final, filt, ksize), persistence


# --------------------------------------------------------------------------- #
def image_scores(amap, top_percent=1.0):
    flat = amap.reshape(-1)
    k = max(1, int(np.ceil(flat.size * top_percent / 100.0)))
    return float(flat.max()), float(np.partition(flat, -k)[-k:].mean())


def evaluate_collection(maps, masks, labels, top_percent=1.0, pixel_extra=True):
    """maps (N,H,W); returns dict with pixel and image metrics."""
    gt = np.stack(masks).astype(np.uint8)
    pred = np.stack(maps).astype(np.float32)
    res = {}
    res["pixel_auroc"] = roc_auc_score(gt.reshape(-1), pred.reshape(-1))
    res["pixel_aupro"] = compute_pro(gt, pred)
    res["pixel_f1max"] = f1_max_score(gt.reshape(-1), pred.reshape(-1)) if pixel_extra else np.nan
    res["pixel_ap"] = average_precision_score(gt.reshape(-1), pred.reshape(-1)) if pixel_extra else np.nan
    mx, tp = zip(*[image_scores(m, top_percent) for m in pred])
    res["image_max_auroc"] = roc_auc_score(labels, np.array(mx))
    res["image_max_ap"] = average_precision_score(labels, np.array(mx))
    res["image_max_f1max"] = f1_max_score(labels, np.array(mx))
    res["image_top_auroc"] = roc_auc_score(labels, np.array(tp))
    res["image_top_ap"] = average_precision_score(labels, np.array(tp))
    res["image_top_f1max"] = f1_max_score(labels, np.array(tp))
    res["_image_scores"] = (np.array(mx), np.array(tp))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mvtec", "visa"], required=True)
    ap.add_argument("--maps-dir", default=os.path.join(HERE, "maps"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--categories", default="")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--reference", choices=["x", "x0"], default="x")
    ap.add_argument("--sigma-step", type=float, default=2.0)
    ap.add_argument("--sigma-final", type=float, default=1.0)
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--gate", choices=["global", "pixelwise"], default="global")
    ap.add_argument("--zgate", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--fusion", choices=["ap", "hybrid", "gate", "base", "p0"], default="ap")
    ap.add_argument("--filter", choices=["gauss", "median"], default="gauss")
    ap.add_argument("--ksize", type=int, default=5)
    ap.add_argument("--top-percent", type=float, default=1.0)
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--method-only", action="store_true")
    ap.add_argument("--no-calib-cache", action="store_true")
    args = ap.parse_args()

    from fuse_eval_config import CATS  # noqa: E402
    cats = args.categories.split(",") if args.categories else CATS[args.dataset]
    test_dir = os.path.join(args.maps_dir, args.dataset, "test")
    train_dir = os.path.join(args.maps_dir, args.dataset, "train")
    out_dir = os.path.join(args.out_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    calib = None
    thr = None
    if not args.baseline_only:
        cache = os.path.join(HERE, "calib", f"{args.dataset}_ref{args.reference}_sig{args.sigma_step}_K{args.steps}.npz")
        calib = calibrate_normals(train_dir, args.reference, args.sigma_step, args.steps, cats,
                                  cache_path=None if args.no_calib_cache else cache)
        print(f"[calib] n={int(calib['n'])} normal images", flush=True)
        if args.gate == "global":
            thr = thresholds_global(calib, args.q, args.steps)
            print("[calib] global thresholds q=%.2f: %s" % (args.q, np.round(thr, 5)), flush=True)

    rows, per_image = [], []
    t0 = time.perf_counter()
    for cat in cats:
        p = os.path.join(test_dir, f"{cat}.npz")
        if not os.path.isfile(p):
            print(f"[miss] {cat}")
            continue
        d = load_category(p)
        n = d["x"].shape[0]
        labels = d["label"].astype(int)
        masks = [d["seg"][i] for i in range(n)]

        base_maps, fused_maps = [], []
        for i in range(n):
            rec = {k: d[k][i] for k in ("x", "x0", "z0")}
            rec["xk"] = d["xk"][i]
            rec["zk"] = d["zk"][i]
            base_maps.append(baseline_score(rec, args.steps))
            if not args.baseline_only:
                stack = build_step_stack(rec, args.reference, args.sigma_step, args.steps)
                fused, _ = fuse(stack, thr, args.alpha, args.beta, args.gamma, args.delta,
                                args.sigma_final, args.fusion, base=base_maps[-1], filt=args.filter, ksize=args.ksize,
                                pix_mean=calib["pix_mean"] if args.gate == "pixelwise" else None,
                                pix_std=calib["pix_std"] if args.gate == "pixelwise" else None,
                                zgate=args.zgate)
                fused_maps.append(fused)

        for name, maps in (("baseline", base_maps), ("method", fused_maps)):
            if not maps:
                continue
            r = evaluate_collection(maps, masks, labels, args.top_percent)
            mx, tp = r.pop("_image_scores")
            r.update({"dataset": args.dataset, "category": cat, "map": name, "n": n,
                      "n_anom": int(labels.sum()), "n_norm": int((1 - labels).sum())})
            rows.append(r)
            for j in range(n):
                per_image.append({"dataset": args.dataset, "category": cat, "map": name,
                                  "label": int(labels[j]), "max_score": mx[j], "top_score": tp[j]})
        print(f"[{cat:12s}] n={n:4d}  " + (f"base_aupro={rows[-2]['pixel_aupro']:.4f} "
              if not args.baseline_only else f"base_aupro={rows[-1]['pixel_aupro']:.4f}")
              + (f"meth_aupro={rows[-1]['pixel_aupro']:.4f}" if not args.baseline_only else ""), flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"per_category_{args.dataset}.csv"), index=False)
    macro = df.groupby("map", as_index=False).mean(numeric_only=True)
    macro.to_csv(os.path.join(out_dir, f"macro_{args.dataset}.csv"), index=False)
    pd.DataFrame(per_image).to_csv(os.path.join(out_dir, f"image_scores_{args.dataset}.csv"), index=False)
    with open(os.path.join(out_dir, f"config_{args.dataset}.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    print("\n=== MACRO " + args.dataset + " (" + args.tag + ") ===")
    cols = ["pixel_auroc", "pixel_aupro", "pixel_f1max", "pixel_ap",
            "image_max_auroc", "image_max_ap", "image_top_auroc", "image_top_ap"]
    print(macro[["map"] + cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"[time] {time.perf_counter()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

