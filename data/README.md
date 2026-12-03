# Data

This directory is intentionally empty in the repository.

The datasets, the model checkpoints and the precomputed score maps are distributed through the
Baidu Netdisk archive linked in the top-level `README.md`. Extract that archive into the
repository root so that the layout becomes

```text
Q-AUPRO/
├── maps/
│   ├── mvtec/{test,train}/{category}.npz
│   └── visa/{test,train}/{category}.npz
├── maps_det/
│   ├── decodiff/{mvtec,visa}/test/{category}.npz
│   ├── patchcore/{mvtec,visa}/test/{category}.npz
│   ├── padim/{mvtec,visa}/test/{category}.npz
│   └── vae_recon/{mvtec,visa}/test/{category}.npz
└── ...
```

Each file follows the schema documented in the top-level `README.md`.

If you prefer to regenerate the dumps instead of downloading them, `scripts/dump_all.ps1` produces
`maps/` from a DeCo-Diff checkpoint, and `dump_detectors.py` produces `maps_det/`.

The original datasets are MVTec-AD (https://www.mvtec.com/company/research/datasets/mvtec-ad) and
VisA (https://github.com/amazon-science/spot-diff).
