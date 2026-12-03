"""Why does every fusion rule collapse to the baseline?

Hypothesis: the cross-step mean is nearly a scalar multiple of the final-state
score map, and AUPRO/AUROC are invariant to a global positive rescaling.
If so, "temporal fusion" carries almost no new ranking information, which is
exactly what the null results show.

Measure, per image, the Pearson correlation between the amplitude map A (mean
over the K step scores) and the baseline map, plus the best-fit slope and the
coefficient of variation of that slope across pixels.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fuse_eval import baseline_score, build_step_stack  # noqa: E402
from fuse_eval_config import CATS  # noqa: E402

rows = []
for ds in ("mvtec", "visa"):
    for cat in CATS[ds]:
        p = os.path.join(HERE, "maps", ds, "test", f"{cat}.npz")
        if not os.path.isfile(p):
            continue
        d = np.load(p)
        d = {k: d[k] for k in d.files}
        n = d["x"].shape[0]
        cs, sl, rel = [], [], []
        for i in range(n):
            rec = {**{k: d[k][i] for k in ("x", "x0", "z0")}, "xk": d["xk"][i], "zk": d["zk"][i]}
            b = baseline_score(rec, 5).reshape(-1)
            a = build_step_stack(rec, "x0", 3.0, 5).mean(axis=0).reshape(-1)
            if b.std() < 1e-9 or a.std() < 1e-9:
                continue
            cs.append(float(np.corrcoef(a, b)[0, 1]))
            k = float((a * b).sum() / (b * b).sum())
            sl.append(k)
            rel.append(float(np.std(a - k * b) / (np.std(a) + 1e-12)))
        rows.append(dict(dataset=ds, category=cat, n=len(cs),
                         corr_mean=float(np.mean(cs)), corr_min=float(np.min(cs)),
                         slope_mean=float(np.mean(sl)), slope_cv=float(np.std(sl) / (np.mean(sl) + 1e-12)),
                         residual_rel=float(np.mean(rel))))
        print(f"[{ds}/{cat:12s}] corr={rows[-1]['corr_mean']:.4f} slope={rows[-1]['slope_mean']:.3f} "
              f"resid={rows[-1]['residual_rel']:.3f}", flush=True)
        del d

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(os.path.join(HERE, "results")), exist_ok=True)
df.to_csv(os.path.join(HERE, "results", "amp_vs_base_corr.csv"), index=False)
print("\n=== is the cross-step mean a rescaled final score? ===")
for ds in df.dataset.unique():
    s = df[df.dataset == ds]
    print(f"  {ds}: per-image corr(A, base) = {s.corr_mean.mean():.4f} "
          f"(min class-mean {s.corr_min.min():.4f});  slope = {s.slope_mean.mean():.3f} "
          f"+/- {s.slope_cv.mean()*100:.1f}% ;  residual = {s.residual_rel.mean()*100:.1f}%")
