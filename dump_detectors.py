"""Dump score maps for several *detector families*, so that the AUPRO defect can
be shown to be metric-side rather than DeCo-Diff-side.

Detectors
---------
vae_recon   |x - decode(encode(x))| from the SD-VAE, i.e. a plain reconstruction
            residual with no diffusion sampling at all (reuses the existing
            trajectory dumps, so it costs no GPU time).
padim       PaDiM-lite: frozen ImageNet ResNet18, multi-layer patch features,
            per-class multivariate Gaussian, Mahalanobis distance.
pca_patch   8x8 patch PCA fitted on the normal training patches,
            score = reconstruction error.  Uses no pretrained model at all.

Output: maps_det/{detector}/{dataset}/{split}/{cat}.npz with
        score (N,H,W) float16, seg (N,H,W) uint8, label (N,)
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader
from torchvision import transforms

torch.set_grad_enabled(False)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("DECODIFF_ROOT", os.path.join(os.path.dirname(HERE), "DeCo-Diff"))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from MVTECDataLoader import MVTECDataset      # noqa: E402
from VISADataLoader import VISADataset        # noqa: E402
from fuse_eval_config import CATS             # noqa: E402

IMG = 288
CENTER = 256


def load_dataset(ds_name, cat, mode, data_dir):
    cls = MVTECDataset if ds_name == "mvtec" else VISADataset
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = cls(mode, object_class=cat, rootdir=data_dir, transform=tf,
             normal=(mode == "train"), anomaly_class="all",
             image_size=IMG, center_size=CENTER, center_crop=True)
    if mode == "train":
        ds.mode = "calibration"
    return ds


def to_imagenet(x):
    """[-1,1] tensor -> ImageNet-normalised tensor."""
    img = (x + 1.0) / 2.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (img - mean) / std


def save(out_dir, det, ds_name, split, cat, score, seg, label):
    d = os.path.join(out_dir, det, ds_name, split)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"{cat}.npz"),
             score=score.astype(np.float16), seg=seg.astype(np.uint8), label=label.astype(np.int8))


# --------------------------------------------------------------------------- #
def run_vae_recon(maps_src, out_dir, ds_name, cat):
    p = os.path.join(maps_src, ds_name, "test", f"{cat}.npz")
    d = np.load(p)
    x, x0 = d["x"].astype(np.float32), d["x0"].astype(np.float32)
    seg, label = d["seg"], d["label"]
    score = np.abs(x - x0).max(axis=1)
    score = np.stack([gaussian_filter(s, sigma=4.0) for s in score]).astype(np.float16)
    save(out_dir, "vae_recon", ds_name, "test", cat, score, seg, label)
    return len(score)


def run_padim(ds_name, cat, data_dir, out_dir, device, eps=0.01, subsample=2):
    """PaDiM on frozen ResNet18 (layer1/2/3)."""
    import torchvision
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval().to(device)
    feats = {}

    def hook(name):
        def fn(_, __, out):
            feats[name] = out
        return fn
    for nm, mod in (("l1", model.layer1), ("l2", model.layer2), ("l3", model.layer3)):
        mod.register_forward_hook(hook(nm))

    def embed(x):
        feats.clear()
        model(to_imagenet(x.to(device)))
        f1, f2, f3 = feats["l1"], feats["l2"], feats["l3"]
        h = f2.shape[-2]                                   # common grid: stride 8
        f1 = F.interpolate(f1, size=(h, h), mode="bilinear", align_corners=False)
        f3 = F.interpolate(f3, size=(h, h), mode="bilinear", align_corners=False)
        z = torch.cat([f1, f2, f3], dim=1)                 # (B,448,h,w)
        return z

    train_ds = load_dataset(ds_name, cat, "train", data_dir)
    tl = DataLoader(train_ds, batch_size=8, shuffle=False, num_workers=0)
    n = 0
    s1 = None
    s2 = None
    for x, _, _ in tl:
        z = embed(x)                                        # (B,448,h,w)
        z = z[..., ::subsample, ::subsample]                # subsample patches
        b, c, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, c).double().cpu().numpy()
        if s1 is None:
            s1 = np.zeros(c)
            s2 = np.zeros((c, c))
        s1 += flat.sum(axis=0)
        s2 += flat.T @ flat
        n += flat.shape[0]
    mu = s1 / n
    cov = s2 / n - np.outer(mu, mu)
    cov += eps * np.eye(cov.shape[0])
    # Cholesky of the inverse: Mahalanobis^2 = ||L^T (x-mu)||^2 with cov^-1 = L L^T
    L = np.linalg.cholesky(np.linalg.inv(cov)).astype(np.float32)
    print(f"  [padim] {cat}: fitted on {n} patches, dim={cov.shape[0]}", flush=True)

    test_ds = load_dataset(ds_name, cat, "test", data_dir)
    tl = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)
    scores, segs, labels = [], [], []
    for x, seg, _ in tl:
        z = embed(x)                                        # (B,448,h,w)
        b, c, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, c).cpu().numpy()
        d = (flat - mu) @ L                                 # (B*h*w, c)
        dist = (d * d).sum(axis=1).reshape(b, h, w)
        dist = torch.from_numpy(dist).unsqueeze(1).float()
        dist = F.interpolate(dist, size=(CENTER, CENTER), mode="bilinear", align_corners=False)
        dist = dist.squeeze(1).numpy()
        scores.append(np.stack([gaussian_filter(s, sigma=4.0) for s in dist]))
        seg_np = np.asarray(seg)
        segs.append((seg_np > 0).astype(np.uint8))
        labels.append((seg_np.reshape(seg_np.shape[0], -1).max(axis=1) > 0).astype(np.int8))
    score = np.concatenate(scores)
    save(out_dir, "padim", ds_name, "test", cat, score, np.concatenate(segs), np.concatenate(labels))
    return len(score)


def _patches(img, size=8, stride=4):
    """img (H,W,3) float32 -> (P, size*size*3) via stride tricks."""
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(img, (size, size, 3))[::stride, ::stride, 0]
    return win.reshape(-1, size * size * 3)


def run_pca(ds_name, cat, data_dir, out_dir, k=64):
    """Patch PCA reconstruction residual, no pretrained model."""
    train_ds = load_dataset(ds_name, cat, "train", data_dir)
    P = []
    for i in range(len(train_ds)):
        x, _, _ = train_ds[i]
        img = ((x.numpy().transpose(1, 2, 0) + 1.0) / 2.0)
        P.append(_patches(img)[::2])
    P = np.concatenate(P).astype(np.float32)
    mu = P.mean(axis=0)
    Pc = P - mu
    # eigendecomposition of the patch covariance (192x192)
    cov = (Pc.T @ Pc) / max(len(Pc) - 1, 1)
    w, V = np.linalg.eigh(cov)
    Vk = V[:, np.argsort(w)[::-1][:k]].astype(np.float32)
    print(f"  [pca] {cat}: fitted on {len(P)} patches, k={k}", flush=True)

    test_ds = load_dataset(ds_name, cat, "test", data_dir)
    scores, segs, labels = [], [], []
    for i in range(len(test_ds)):
        x, seg, _ = test_ds[i]
        img = ((x.numpy().transpose(1, 2, 0) + 1.0) / 2.0)
        pt = _patches(img) - mu
        rec = (pt @ Vk) @ Vk.T
        err = ((pt - rec) ** 2).mean(axis=1)
        grid = int(np.sqrt(len(err)))
        m = err.reshape(grid, grid)
        mt = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).float()
        m = F.interpolate(mt, size=(CENTER, CENTER), mode="bilinear",
                          align_corners=False)[0, 0].numpy()
        scores.append(gaussian_filter(m, sigma=2.0))
        seg_np = np.asarray(seg)
        segs.append((seg_np > 0).astype(np.uint8))
        labels.append(int(seg_np.max() > 0))
    save(out_dir, "pca_patch", ds_name, "test", cat,
         np.stack(scores), np.stack(segs), np.array(labels))
    return len(scores)



def run_patchcore(ds_name, cat, data_dir, out_dir, device, bank_size=2000, k=1):
    """PatchCore-lite: frozen ResNet18 features + random-subsampled memory bank,
    score = distance to the k-th nearest normal patch."""
    import torchvision
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval().to(device)
    feats = {}

    def hook(name):
        def fn(_, __, out):
            feats[name] = out
        return fn
    for nm, mod in (("l1", model.layer1), ("l2", model.layer2), ("l3", model.layer3)):
        mod.register_forward_hook(hook(nm))

    def embed(x):
        feats.clear()
        model(to_imagenet(x.to(device)))
        f1, f2, f3 = feats["l1"], feats["l2"], feats["l3"]
        h = f2.shape[-2]
        f1 = F.interpolate(f1, size=(h, h), mode="bilinear", align_corners=False)
        f3 = F.interpolate(f3, size=(h, h), mode="bilinear", align_corners=False)
        return torch.cat([f1, f2, f3], dim=1)

    train_ds = load_dataset(ds_name, cat, "train", data_dir)
    tl = DataLoader(train_ds, batch_size=8, shuffle=False, num_workers=0)
    bank = []
    for x, _, _ in tl:
        z = embed(x)
        b, c, h, w = z.shape
        bank.append(z.permute(0, 2, 3, 1).reshape(-1, c).detach().cpu())
    bank = torch.cat(bank, dim=0)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(bank.shape[0], generator=g)[:bank_size]
    bank = bank[idx].to(device).float()
    print(f"  [patchcore] {cat}: bank {tuple(bank.shape)} from {len(train_ds)} images", flush=True)

    test_ds = load_dataset(ds_name, cat, "test", data_dir)
    tl = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)
    scores, segs, labels = [], [], []
    for x, seg, _ in tl:
        z = embed(x)
        b, c, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, c).float()
        d = torch.cdist(flat, bank).topk(k, largest=False).values.mean(dim=1)
        smap = d.reshape(b, h, w).unsqueeze(1)
        smap = F.interpolate(smap, size=(CENTER, CENTER), mode="bilinear", align_corners=False)
        arr = smap.squeeze(1).detach().cpu().numpy()
        scores.append(np.stack([gaussian_filter(s, sigma=4.0) for s in arr]))
        seg_np = np.asarray(seg)
        segs.append((seg_np > 0).astype(np.uint8))
        labels.append((seg_np.reshape(seg_np.shape[0], -1).max(axis=1) > 0).astype(np.int8))
    save(out_dir, "patchcore", ds_name, "test", cat, np.concatenate(scores),
         np.concatenate(segs), np.concatenate(labels))
    return len(test_ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["vae_recon", "padim", "pca_patch", "patchcore"], required=True)
    ap.add_argument("--dataset", choices=["mvtec", "visa"], required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--maps-src", default=os.path.join(HERE, "maps"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "maps_det"))
    ap.add_argument("--categories", default="")
    args = ap.parse_args()

    data_dir = args.data_dir or os.path.join(REPO, f"{args.dataset}-dataset")
    cats = args.categories.split(",") if args.categories else CATS[args.dataset]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total = 0
    for cat in cats:
        out_path = os.path.join(args.out_dir, args.detector, args.dataset, "test", f"{cat}.npz")
        if os.path.isfile(out_path):
            print(f"[skip] {cat}")
            continue
        if args.detector == "vae_recon":
            n = run_vae_recon(args.maps_src, args.out_dir, args.dataset, cat)
        elif args.detector == "padim":
            n = run_padim(args.dataset, cat, data_dir, args.out_dir, device)
        elif args.detector == "patchcore":
            n = run_patchcore(args.dataset, cat, data_dir, args.out_dir, device)
        else:
            n = run_pca(args.dataset, cat, data_dir, args.out_dir)
        total += n
        print(f"[{args.detector}/{cat:12s}] n={n}", flush=True)
    print(f"[done] {args.detector}/{args.dataset}: {total} images")


if __name__ == "__main__":
    main()
