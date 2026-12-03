"""Metric helpers, copied verbatim from the original evaluation script so that
numbers stay comparable with the stored logs (including the FPR-normalisation
quirk of ``compute_pro``)."""
import numpy as np
import pandas as pd
from skimage import measure
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             roc_auc_score)


def compute_pro(masks, amaps, num_th=200):
    min_th = float(amaps.min())
    max_th = float(amaps.max())
    if max_th - min_th < 1e-12:
        return 0.0
    regions_per_image = []
    for mask in masks:
        regions = []
        for region in measure.regionprops(measure.label(mask)):
            regions.append((region.coords[:, 0], region.coords[:, 1], max(region.area, 1)))
        regions_per_image.append(regions)
    inverse_masks = 1 - masks
    denominator = max(float(inverse_masks.sum()), 1.0)
    delta = (max_th - min_th) / num_th
    rows = []
    for threshold in np.arange(min_th, max_th, delta):
        binary_amaps = amaps > threshold
        pros = []
        for binary_amap, regions in zip(binary_amaps, regions_per_image):
            for row_ids, column_ids, area in regions:
                pros.append(binary_amap[row_ids, column_ids].sum() / area)
        pro_mean = float(np.mean(pros)) if pros else 0.0
        fp = np.logical_and(inverse_masks, binary_amaps).sum()
        rows.append({"pro": pro_mean, "fpr": fp / denominator, "threshold": threshold})
    frame = pd.DataFrame(rows, columns=["pro", "fpr", "threshold"])
    frame = frame[frame["fpr"] < 0.3]
    if len(frame) == 0:
        return 0.0
    observed = float(frame["fpr"].max())
    if observed < 1e-12:
        return 0.0
    frame["fpr"] = frame["fpr"] / observed
    return float(auc(frame["fpr"], frame["pro"]))


def compute_pro_fast(masks, amaps, num_th=200):
    """Vectorised equivalent of :func:`compute_pro` (~50x faster).

    Same threshold grid, same strict ``>`` comparison, same FPR<0.3 filter and
    same normalisation by the observed maximum FPR, so the value is identical
    to the original implementation up to float rounding.
    """
    masks = np.asarray(masks, dtype=np.uint8)
    amaps = np.asarray(amaps, dtype=np.float32)
    min_th, max_th = float(amaps.min()), float(amaps.max())
    if max_th - min_th < 1e-12:
        return 0.0
    thresholds = np.arange(min_th, max_th, (max_th - min_th) / num_th)

    regions = []
    for i, m in enumerate(masks):
        for r in measure.regionprops(measure.label(m)):
            regions.append((i, r.coords[:, 0], r.coords[:, 1], max(r.area, 1)))
    if not regions:
        return 0.0

    pro = np.zeros(len(thresholds), dtype=np.float64)
    for i, rr, cc, area in regions:
        srt = np.sort(amaps[i, rr, cc])
        pro += (srt.size - np.searchsorted(srt, thresholds, side="right")) / area
    pro /= len(regions)

    inverse = (1 - masks).astype(bool)
    denom = max(float(inverse.sum()), 1.0)
    if denom < 1:
        return 0.0
    srt = np.sort(amaps[inverse])
    fpr = (srt.size - np.searchsorted(srt, thresholds, side="right")) / denom

    keep = fpr < 0.3
    if keep.sum() < 2:
        return 0.0
    f, p = fpr[keep], pro[keep]
    if f.max() < 1e-12:
        return 0.0
    f = f / f.max()
    return float(abs(np.trapz(p, f)))


def f1_max_score(y_true, y_score):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(np.max(f1))


def per_region_pro(mask, amap, n_th=200):
    """Per-region PRO curve, used for the area-stratified analysis."""
    regions = [(r.coords[:, 0], r.coords[:, 1], max(r.area, 1))
               for r in measure.regionprops(measure.label(mask))]
    if not regions:
        return None
    inverse = 1 - mask
    denom = max(float(inverse.sum()), 1.0)
    lo, hi = float(amap.min()), float(amap.max())
    if hi - lo < 1e-12:
        return None
    out = []
    for th in np.arange(lo, hi, (hi - lo) / n_th):
        b = amap > th
        pros = [b[rr, cc].sum() / a for rr, cc, a in regions]
        out.append((float(np.mean(pros)), float(np.logical_and(inverse, b).sum()) / denom))
    return out
