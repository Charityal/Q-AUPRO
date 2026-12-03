"""Self-contained demonstration of the AUPRO monotone-invariance defect.

No dataset is needed.  A synthetic score map is generated once, then rescaled by
several strictly monotone maps ``s -> s**p``.  Because every pixel ordering is
preserved, the exact AUPRO is unchanged, so any movement of the reported number
comes from the estimator.

Expected output
---------------
    p     uniform    quantile
    0.50     ...        same
    1.00     ...        same
    2.00     ...        same
    4.00     ...        same

The quantile column is constant to numerical precision; the uniform column is
not.  Run with ``python demo_invariance.py``.
"""
import numpy as np

from qaupro import aupro_quantile, aupro_uniform

P_VALUES = (0.5, 1.0, 2.0, 4.0)


def synthetic_map(seed=0, size=256):
    """Gamma background plus one elliptical defect, with a few extreme pixels."""
    rng = np.random.default_rng(seed)
    bg = rng.gamma(shape=1.5, scale=0.02, size=(size, size))

    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size // 2, size // 2
    defect = ((yy - cy) / 26.0) ** 2 + ((xx - cx) / 18.0) ** 2 <= 1.0

    score = bg.astype(np.float32)
    score[defect] += 0.25
    score += 0.02 * rng.standard_normal((size, size)).astype(np.float32)

    # A handful of extreme pixels: this is what makes max/p99 large and what the
    # value-uniform threshold grid loses its samples on.
    hot = rng.choice(size * size, 6, replace=False)
    score.reshape(-1)[hot] = float(np.percentile(score, 99)) * 3.0

    score = np.clip(score, 0.0, None)
    mask = defect.astype(np.uint8)
    return score, mask


def main():
    score, mask = synthetic_map()
    masks = [mask]
    amaps = [score]
    print(f"map: max/p99 = {score.max() / np.percentile(score, 99):.1f}, "
          f"zero fraction = {float((score == 0).mean()):.2f}")
    print(f"\n{'p':>5} {'uniform':>10} {'quantile':>10} {'bias (pp)':>11}")

    uni, qua = [], []
    for p in P_VALUES:
        s = np.power(amaps[0], p).astype(np.float32)
        u = aupro_uniform(masks, [s])
        q = aupro_quantile(masks, [s])
        uni.append(u)
        qua.append(q)
        print(f"{p:>5.2f} {u:>10.4f} {q:>10.4f} {(u - q) * 100:>+11.2f}")

    spread_u = (max(uni) - min(uni)) * 100
    spread_q = (max(qua) - min(qua)) * 100
    print(f"\nspread over p: uniform {spread_u:.2f} pp, quantile {spread_q:.4f} pp")
    assert spread_q < 1e-6, "quantile estimator is not invariant"
    assert spread_u > 1.0, "expected the uniform estimator to move"


if __name__ == "__main__":
    main()
