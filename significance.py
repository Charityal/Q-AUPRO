"""Significance of the headline deltas.

For the chosen (baseline, method) pair it reports, per dataset:
  * macro pixel-AUPRO delta with a bootstrap CI over categories and a Wilcoxon test
  * macro image-AUROC delta, same
  * pooled FPR at 95% / 99% recall and recall at 1% FPR, with a stratified
    bootstrap CI (resample categories, then images inside each category)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(7)


def fpr_at_recall(norm, anom, target):
    return float(np.mean(np.asarray(norm) >= np.quantile(anom, 1.0 - target)))


def tpr_at_fpr(norm, anom, target):
    return float(np.mean(np.asarray(anom) >= np.quantile(norm, 1.0 - target)))


def zpool(img, cfg, col):
    zs, ys, cats = [], [], []
    for c, d in img[img.config == cfg].groupby("category"):
        norm = d[d.label == 0][col].values
        if len(norm) < 3:
            continue
        mu, sd = norm.mean(), norm.std() + 1e-12
        zs.append((d[col].values - mu) / sd)
        ys.append(d.label.values)
        cats.append(np.full(len(d), c))
    return np.concatenate(zs), np.concatenate(ys), np.concatenate(cats)


def boot_strat(z, y, cats, reps=2000):
    """Return dict of bootstrap CIs for pooled operating-point statistics."""
    uniq = np.unique(cats)
    idx_by_cat = {c: np.where(cats == c)[0] for c in uniq}
    stats = []
    for _ in range(reps):
        pick = RNG.choice(uniq, len(uniq), replace=True)
        idx = []
        for c in pick:
            ii = idx_by_cat[c]
            idx.append(RNG.choice(ii, len(ii), replace=True))
        idx = np.concatenate(idx)
        zz, yy = z[idx], y[idx]
        norm, anom = zz[yy == 0], zz[yy == 1]
        if len(norm) < 2 or len(anom) < 2:
            continue
        stats.append([roc_auc_score(yy, zz),
                      fpr_at_recall(norm, anom, 0.95),
                      fpr_at_recall(norm, anom, 0.99),
                      tpr_at_fpr(norm, anom, 0.01)])
    return np.array(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sweep-dir", default=None)
    ap.add_argument("--base", default="baseline")
    ap.add_argument("--configs", nargs="+", default=["A_only_refx0", "Asqrt_only", "AP_q95"])
    ap.add_argument("--pool", default="top_score")
    args = ap.parse_args()

    sdir = args.sweep_dir or os.path.join(HERE, "results", f"sweep_{args.dataset}")
    pc = pd.read_csv(os.path.join(sdir, "per_category.csv"))
    img = pd.read_csv(os.path.join(sdir, "image_scores.csv"))
    macro = pc.groupby("config", as_index=False).mean(numeric_only=True).set_index("config")

    print(f"\n########## {args.dataset.upper()}  (pool={args.pool}) ##########")
    for cfg in args.configs:
        if cfg not in macro.index:
            print(f"[skip] {cfg}")
            continue
        print(f"\n=== {cfg} vs {args.base} ===")
        for metric in ("pixel_aupro", "pixel_auroc", "image_max_auroc", "image_top_auroc"):
            a = pc[pc.config == args.base].set_index("category")[metric]
            b = pc[pc.config == cfg].set_index("category")[metric]
            j = a.index.intersection(b.index)
            d = (b[j] - a[j]).values
            boots = [RNG.choice(d, len(d), replace=True).mean() for _ in range(4000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            try:
                p = wilcoxon(b[j].values, a[j].values).pvalue
            except Exception:
                p = np.nan
            print(f"  {metric:16s} {a[j].mean():.4f} -> {b[j].mean():.4f}  "
                  f"d={d.mean()*100:+.2f}pp [{lo*100:+.2f},{hi*100:+.2f}]  "
                  f"wilcoxon p={p:.3f}  win={int((d>0).sum())}/{len(d)}")

        zb, yb, cb = zpool(img, args.base, args.pool)
        zm, ym, cm = zpool(img, cfg, args.pool)
        # paired strata: same categories, so bootstrap them jointly
        uniq = np.unique(cb)
        idxb = {c: np.where(cb == c)[0] for c in uniq}
        idxm = {c: np.where(cm == c)[0] for c in uniq}
        sb, sm = [], []
        for _ in range(1500):
            pick = RNG.choice(uniq, len(uniq), replace=True)
            ib = np.concatenate([RNG.choice(idxb[c], len(idxb[c]), replace=True) for c in pick])
            im = np.concatenate([RNG.choice(idxm[c], len(idxm[c]), replace=True) for c in pick])
            a_n, a_a = zb[ib][yb[ib] == 0], zb[ib][yb[ib] == 1]
            b_n, b_a = zm[im][ym[im] == 0], zm[im][ym[im] == 1]
            if min(len(a_n), len(a_a), len(b_n), len(b_a)) < 2:
                continue
            sb.append([roc_auc_score(yb[ib], zb[ib]),
                       fpr_at_recall(a_n, a_a, 0.95), tpr_at_fpr(a_n, a_a, 0.01)])
            sm.append([roc_auc_score(ym[im], zm[im]),
                       fpr_at_recall(b_n, b_a, 0.95), tpr_at_fpr(b_n, b_a, 0.01)])
        sb, sm = np.array(sb), np.array(sm)
        names = ["pooled_auroc", "fpr@95rec", "rec@1fpr"]
        print("  --- pooled operating point (stratified bootstrap, paired) ---")
        for i, nm in enumerate(names):
            d = sm[:, i] - sb[:, i]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p_sign = min((d <= 0).mean(), (d >= 0).mean())
            print(f"  {nm:14s} {sb[:,i].mean():.4f} -> {sm[:,i].mean():.4f}  "
                  f"d={d.mean()*100:+.2f}pp [{lo*100:+.2f},{hi*100:+.2f}]  "
                  f"P(sign flip)={p_sign:.3f}")


if __name__ == "__main__":
    main()
