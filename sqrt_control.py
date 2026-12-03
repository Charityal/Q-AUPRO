"""Exact standard-vs-quantile AUPRO for the baseline map and its square root,
on all 15 MVTec categories.  Needed because the paper's control row must be
measured, not inferred."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics_lib import compute_pro_fast   # noqa: E402
from qaupro import aupro_rank        # noqa: E402
from fuse_eval import baseline_score       # noqa: E402
from fuse_eval_config import CATS          # noqa: E402

rows = []
for cat in CATS["mvtec"]:
    p = os.path.join(HERE, "maps", "mvtec", "test", f"{cat}.npz")
    if not os.path.isfile(p):
        continue
    d = np.load(p)
    d = {k: d[k] for k in d.files}
    n = d["x"].shape[0]
    masks = np.stack([d["seg"][i] for i in range(n)]).astype(np.uint8)
    base = np.stack([baseline_score({**{k: d[k][i] for k in ("x", "x0", "z0")},
                                     "xk": d["xk"][i], "zk": d["zk"][i]}, 5)
                     for i in range(n)]).astype(np.float32)
    sq = np.sqrt(np.maximum(base, 0.0) + 1e-8).astype(np.float32)
    rows.append(dict(category=cat,
                     base_std=compute_pro_fast(masks, base), base_rank=aupro_rank(masks, base),
                     sqrt_std=compute_pro_fast(masks, sq), sqrt_rank=aupro_rank(masks, sq)))
    print(f"[{cat:12s}] base_std={rows[-1]['base_std']:.4f} sqrt_std={rows[-1]['sqrt_std']:.4f} "
          f"base_rank={rows[-1]['base_rank']:.4f} sqrt_rank={rows[-1]['sqrt_rank']:.4f}", flush=True)
    del d, base, sq

df = pd.DataFrame(rows)
os.makedirs(os.path.dirname(os.path.join(HERE, "results")), exist_ok=True)
df.to_csv(os.path.join(HERE, "results", "sqrt_control_mvtec.csv"), index=False)
m = df.mean(numeric_only=True)
print("\n=== macro over %d classes ===" % len(df))
print(f"  baseline : standard={m.base_std:.4f}  quantile={m.base_rank:.4f}")
print(f"  sqrt     : standard={m.sqrt_std:.4f}  quantile={m.sqrt_rank:.4f}")
print(f"  sqrt gain (standard metric) = {(m.sqrt_std-m.base_std)*100:+.2f} pp")
print(f"  sqrt gain (quantile metric) = {(m.sqrt_rank-m.base_rank)*100:+.4f} pp  <- must be ~0")
