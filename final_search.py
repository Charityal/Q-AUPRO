"""Search temporal fusion rules under the *rank-invariant* AUPRO.

Every previous conclusion in this project was obtained with the standard
AUPRO, which is not invariant to monotone transforms (see
check_aupro_artifact.py).  That means the earlier verdict on variance-based
evidence ("consistency hurts") was measured through a biased lens as well.

Here we evaluate a battery of temporal statistics with the invariant metric,
so the comparison is honest:

    mean, max, median, trim      plain temporal aggregations
    snr        mean / (std+eps)          temporal signal-to-noise
    snr_final  final / (std+eps)
    z_final    (final - mean) / (std+eps)   "is the last step unusual?"
    m_minus_s  mean - std
    cv_gate    mean * exp(-CV^2)
    novelty    max - mean
    slope      final - first
    mean_slope mean * (1 + relu(slope))
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fuse_eval import baseline_score, build_step_stack, evaluate_collection  # noqa: E402
from qaupro import aupro_rank  # noqa: E402
from fuse_eval_config import CATS  # noqa: E402

EPS = 1e-6
RULES = ["mean", "max", "median", "trim", "snr", "snr_final", "z_final",
         "m_minus_s", "cv_gate", "novelty", "slope", "mean_slope"]


def make(rule, S):
    mean = S.mean(axis=0)
    std = S.std(axis=0)
    fin = S[-1]
    if rule == "mean":
        return mean
    if rule == "max":
        return S.max(axis=0)
    if rule == "median":
        return np.median(S, axis=0)
    if rule == "trim":
        s = np.sort(S, axis=0)
        return s[1:-1].mean(axis=0)
    if rule == "snr":
        return mean / (std + EPS)
    if rule == "snr_final":
        return fin / (std + EPS)
    if rule == "z_final":
        return np.maximum((fin - mean) / (std + EPS), 0.0)
    if rule == "m_minus_s":
        return np.maximum(mean - std, 0.0)
    if rule == "cv_gate":
        cv = std / (mean + EPS)
        return mean * np.exp(-(cv ** 2))
    if rule == "novelty":
        return np.maximum(S.max(axis=0) - mean, 0.0)
    if rule == "slope":
        return np.maximum(fin - S[0], 0.0)
    if rule == "mean_slope":
        rel = np.maximum(fin - S[0], 0.0) / (mean + EPS)
        return mean * (1.0 + np.clip(rel, 0.0, 1.0))
    raise ValueError(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--maps-dir", default=os.path.join(HERE, "maps"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--reference", default="x0")
    ap.add_argument("--sigma-step", type=float, default=3.0)
    ap.add_argument("--rules", default=",".join(RULES))
    args = ap.parse_args()

    cats = CATS[args.dataset]
    test_dir = os.path.join(args.maps_dir, args.dataset, "test")
    out_dir = os.path.join(args.out_dir, f"final_{args.dataset}")
    os.makedirs(out_dir, exist_ok=True)
    rules = args.rules.split(",")

    rows = []
    for cat in cats:
        p = os.path.join(test_dir, f"{cat}.npz")
        if not os.path.isfile(p):
            continue
        d = np.load(p)
        d = {k: d[k] for k in d.files}
        n = d["x"].shape[0]
        labels = d["label"].astype(int)
        masks = [d["seg"][i] for i in range(n)]
        if not any(m.any() for m in masks):
            continue
        base, stacks = [], []
        for i in range(n):
            rec = {**{k: d[k][i] for k in ("x", "x0", "z0")}, "xk": d["xk"][i], "zk": d["zk"][i]}
            base.append(baseline_score(rec, args.steps))
            stacks.append(build_step_stack(rec, args.reference, args.sigma_step, args.steps))

        variants = {"baseline": base}
        for rule in rules:
            variants[rule] = [make(rule, s) for s in stacks]
        for tag, maps in variants.items():
            maps_arr = np.stack(maps).astype(np.float32) if tag != "baseline" else np.stack(base).astype(np.float32)
            row = {"dataset": args.dataset, "category": cat, "config": tag,
                   "aupro_rank": aupro_rank(masks, maps_arr)}
            r = evaluate_collection(list(maps_arr), masks, labels, 1.0, pixel_extra=False)
            row.update({k: v for k, v in r.items() if k != "_image_scores"})
            rows.append(row)
        print(f"[{cat:12s}] n={n:4d} rules={len(variants)}", flush=True)
        del d, base, stacks, variants, maps_arr

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_category.csv"), index=False)
    macro = df.groupby("config", as_index=False).mean(numeric_only=True).sort_values(
        "aupro_rank", ascending=False)
    macro.to_csv(os.path.join(out_dir, "macro.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"\n=== {args.dataset.upper()} temporal rules under RANK-INVARIANT AUPRO ===")
    cols = ["config", "aupro_rank", "pixel_auroc", "image_max_auroc", "image_top_auroc"]
    print(macro[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    b = macro[macro.config == "baseline"].aupro_rank.iloc[0]
    print(f"\nbaseline AUPRO(rank) = {b:.4f}")
    for _, r in macro.iterrows():
        print(f"  {r.config:12s} {r.aupro_rank:.4f}  ({(r.aupro_rank-b)*100:+.3f} pp)")


if __name__ == "__main__":
    main()
