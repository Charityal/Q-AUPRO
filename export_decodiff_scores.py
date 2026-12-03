"""Export the DeCo-Diff final-state score as a 'detector' in the same npz format,
so that the cross-detector table uses one identical protocol."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fuse_eval import baseline_score      # noqa: E402
from fuse_eval_config import CATS         # noqa: E402

for ds in ("mvtec", "visa"):
    out = os.path.join(HERE, "maps_det", "decodiff", ds, "test")
    os.makedirs(out, exist_ok=True)
    for cat in CATS[ds]:
        p = os.path.join(HERE, "maps", ds, "test", f"{cat}.npz")
        if not os.path.isfile(p):
            continue
        d = np.load(p)
        d = {k: d[k] for k in d.files}
        n = d["x"].shape[0]
        score = np.stack([baseline_score({**{k: d[k][i] for k in ("x", "x0", "z0")},
                                          "xk": d["xk"][i], "zk": d["zk"][i]}, 5)
                          for i in range(n)]).astype(np.float16)
        np.savez(os.path.join(out, f"{cat}.npz"), score=score,
                 seg=d["seg"].astype(np.uint8), label=d["label"].astype(np.int8))
        print(f"[{ds}/{cat:12s}] n={n}", flush=True)
print("done")
