"""Dump the K-step progressive trajectory states once, so that every fusion /
ablation / threshold-sweep experiment afterwards is a pure-CPU operation.

Two phases per dataset (to avoid VRAM pressure that makes the VAE decoder
fall back to shared memory and become ~4x slower):

  phase 1  UNet in VRAM : encode + K-step progressive sampling -> latents only
  phase 2  UNet off GPU : decode z0 and every z_k, then write per-category npz

Output ``{out}/{dataset}/{split}/{cat}.npz`` with

    x    (N,3,H,W) float16   normalized input image
    x0   (N,3,H,W) float16   VAE reconstruction of the input (baseline reference)
    z0   (N,4,h,w) float16   VAE latent of the input (latent reference)
    xk   (N,K,3,H,W) f16     decoded state at each of the K progressive steps
    zk   (N,K,4,h,w) f16     latent state at each of the K progressive steps
    seg  (N,H,W)   uint8     ground-truth mask (all zeros for normal images)
    label(N,)      int8      1 = anomalous, 0 = normal

Usage
-----
    python dump_trajectory.py --dataset mvtec --split test
    python dump_trajectory.py --dataset visa  --split train --max-per-cat 60
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

torch.set_grad_enabled(False)

HERE = os.path.dirname(os.path.abspath(__file__))
# Path to a local clone of the DeCo-Diff repository (https://github.com/Beizaee/DeCo-Diff).
# Override with the DECODIFF_ROOT environment variable.
REPO = os.environ.get("DECODIFF_ROOT", os.path.join(os.path.dirname(HERE), "DeCo-Diff"))
sys.path.insert(0, REPO)

from diffusion import create_diffusion              # noqa: E402
from models import UNET_models                      # noqa: E402
from MVTECDataLoader import MVTECDataset            # noqa: E402
from VISADataLoader import VISADataset              # noqa: E402
from torch.utils.data import DataLoader, Subset      # noqa: E402
from torchvision import transforms                   # noqa: E402
from diffusers.models import AutoencoderKL           # noqa: E402

# Hugging Face id of the SD-VAE used by DeCo-Diff; a local path also works.
DEFAULT_VAE = "stabilityai/sd-vae-ft-ema"

CATS = {
    "mvtec": ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill",
              "screw", "toothbrush", "transistor", "zipper", "carpet", "grid",
              "leather", "tile", "wood"],
    "visa": ["candle", "cashew", "fryum", "macaroni2", "pcb2", "pcb4",
             "capsules", "chewinggum", "macaroni1", "pcb1", "pcb3", "pipe_fryum"],
}
NUM_CLASSES = {"mvtec": 15, "visa": 12}


def build_model(dataset, model_path, model_size, image_size, center_crop, center_size, use_ema, device):
    latent_size = int(center_size if center_crop else image_size) // 8
    model = UNET_models[model_size](latent_size=latent_size, ncls=NUM_CLASSES[dataset])
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in (("ema", "model") if use_ema else ("model", "ema")):
            if key in ckpt:
                ckpt = ckpt[key]
                break
        else:
            if "state_dict" in ckpt:
                ckpt = ckpt["state_dict"]
    print(model.load_state_dict(ckpt))
    del ckpt
    model.eval().to(device)
    return model


def decode_chunked(vae, latents, chunk=1):
    """latents: list of (n,4,h,w) float32 GPU tensors -> one (sum n,3,H,W) tensor."""
    outs = []
    for z in latents:
        for i in range(0, z.shape[0], chunk):
            outs.append(vae.decode(z[i:i + chunk] / 0.18215).sample.float())
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mvtec", "visa"], required=True)
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "maps"))
    ap.add_argument("--model-size", default="UNet_L")
    ap.add_argument("--image-size", type=int, default=288)
    ap.add_argument("--center-size", type=int, default=256)
    ap.add_argument("--center-crop", type=int, default=1)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-per-cat", type=int, default=0)
    ap.add_argument("--categories", default="")
    ap.add_argument("--vae-path", default=DEFAULT_VAE)
    ap.add_argument("--overwrite", type=int, default=0)
    args = ap.parse_args()

    data_dir = args.data_dir or os.path.join(REPO, f"{args.dataset}-dataset")
    model_path = args.model_path or os.path.join(REPO, "MVTEC-AD-model.pt" if args.dataset == "mvtec" else "VISA-model.pt")
    out_dir = os.path.join(args.out_dir, args.dataset, args.split)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[env] device={device} {args.dataset}/{args.split} K={args.steps} (fp32)")
    print(f"[env] data_dir={data_dir}")
    print(f"[env] out_dir={out_dir}")

    vae = AutoencoderKL.from_pretrained(args.vae_path).to(device).eval()
    model = build_model(args.dataset, model_path, args.model_size, args.image_size,
                        bool(args.center_crop), args.center_size, False, device)
    diffusion = create_diffusion(timestep_respacing=f"ddim{args.steps}", predict_deviation=True,
                                 sigma_small=False, predict_xstart=False, diffusion_steps=10)
    assert diffusion.num_timesteps == args.steps, diffusion.num_timesteps

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds_cls = MVTECDataset if args.dataset == "mvtec" else VISADataset
    cats = args.categories.split(",") if args.categories else CATS[args.dataset]

    todo = [c for c in cats if args.overwrite or not os.path.isfile(os.path.join(out_dir, f"{c}.npz"))]
    if not todo:
        print("[done] nothing to do")
        return
    print(f"[plan] {len(todo)} categories: {todo}")

    # ---------------- phase 1: sampling (UNet resident) ----------------
    t_phase1 = time.perf_counter()
    total = 0
    for cat in todo:
        lat_path = os.path.join(out_dir, f"{cat}.lat.npz")
        if os.path.isfile(lat_path) and not args.overwrite:
            print(f"[p1] {cat:12s} latents already dumped, skip sampling", flush=True)
            total += int(np.load(lat_path)["label"].shape[0])
            continue
        ds = ds_cls("test" if args.split == "test" else "train", object_class=cat,
                    rootdir=data_dir, transform=tf, normal=(args.split == "train"),
                    anomaly_class="all", image_size=args.image_size,
                    center_size=args.center_size, center_crop=bool(args.center_crop))
        if args.split == "train":
            ds.mode = "calibration"
        if args.max_per_cat and len(ds) > args.max_per_cat:
            idx = np.linspace(0, len(ds) - 1, args.max_per_cat).astype(int)
            ds = Subset(ds, idx.tolist())
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        X, Z0, ZK, SEG, LAB = [], [], [], [], []
        t0 = time.perf_counter()
        for x, seg, cls in loader:
            x = x.to(device)
            encoded = vae.encode(x).latent_dist.mean * 0.18215
            states = [o["sample"].float() for o in diffusion.ddim_deviation_sample_loop_progressive(
                model, encoded.shape, noise=encoded, clip_denoised=False, start_t=args.steps,
                model_kwargs={"context": cls.to(device).unsqueeze(1), "mask": None},
                progress=False, device=device, eta=0)]
            X.append(x.cpu().numpy().astype(np.float16))
            Z0.append(encoded.cpu().numpy().astype(np.float16))
            ZK.append(np.stack([s.cpu().numpy() for s in states], axis=1).astype(np.float16))
            SEG.append((seg.numpy() > 0).astype(np.uint8))
            LAB.append((seg.numpy().reshape(seg.shape[0], -1).max(axis=1) > 0).astype(np.int8))
            del states, encoded
        lat = dict(x=np.concatenate(X), z0=np.concatenate(Z0), zk=np.concatenate(ZK),
                   seg=np.concatenate(SEG), label=np.concatenate(LAB))
        np.savez(os.path.join(out_dir, f"{cat}.lat.npz"), **lat)
        n = lat["x"].shape[0]
        total += n
        del X, Z0, ZK, SEG, LAB, lat
        print(f"[p1] {cat:12s} n={n:4d}  {time.perf_counter()-t0:6.1f}s "
              f"({(time.perf_counter()-t0)/max(n,1):.2f}s/img)", flush=True)
    print(f"[p1] total {total} images in {(time.perf_counter()-t_phase1)/60:.1f} min", flush=True)

    # ---------------- phase 2: decoding (UNet evicted) ----------------
    model.to("cpu")
    del model
    torch.cuda.empty_cache()
    print(f"[p2] free VRAM {torch.cuda.mem_get_info()[0]/1e9:.2f} GB", flush=True)
    t_phase2 = time.perf_counter()
    for cat in todo:
        lat_path = os.path.join(out_dir, f"{cat}.lat.npz")
        _d = np.load(lat_path)
        rec = {k: _d[k] for k in _d.files}
        n = rec["x"].shape[0]
        t0 = time.perf_counter()
        zk = torch.from_numpy(rec["zk"]).float().to(device)   # (n,K,4,h,w)
        z0 = torch.from_numpy(rec["z0"]).float().to(device)   # (n,4,h,w)
        k = zk.shape[1]
        flat = zk.reshape(n * k, *zk.shape[2:])
        chunks = [flat[i:i + 16] for i in range(0, flat.shape[0], 16)]
        dec = decode_chunked(vae, chunks, chunk=1)           # (n*K,3,H,W)
        xk = dec.reshape(n, k, *dec.shape[1:]).cpu().numpy().astype(np.float16)
        x0 = decode_chunked(vae, [z0], chunk=1).cpu().numpy().astype(np.float16)
        pack = dict(x=rec["x"], x0=x0, z0=rec["z0"], xk=xk, zk=rec["zk"],
                    seg=rec["seg"], label=rec["label"])
        out_path = os.path.join(out_dir, f"{cat}.npz")
        np.savez(out_path, **pack)
        dt = time.perf_counter() - t0
        print(f"[p2] {cat:12s} n={n:4d}  {dt:6.1f}s ({dt/max(n,1):.2f}s/img)  "
              f"{os.path.getsize(out_path)/1e6:.0f} MB", flush=True)
        del zk, z0, flat, dec, xk, x0, pack, rec, _d
        torch.cuda.empty_cache()
    print(f"[done] {total} images, phase2 {(time.perf_counter()-t_phase2)/60:.1f} min")


if __name__ == "__main__":
    main()


