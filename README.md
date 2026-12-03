# Q-AUPRO: monotone-invariant pixel-level AUPRO

Reference code for the paper *Monotone Invariance and Finite-Grid Bias in Pixel-Level AUPRO
with a Quantile-Threshold Remedy*.

Pixel-level AUPRO is the standard localisation metric for industrial anomaly detection, but the
widely used implementation evaluates the integral on 200 thresholds spaced **uniformly in value**
between the minimum and the maximum of a score map. AUPRO is a rank-based quantity, so a strictly
monotone rescaling of the same predictions must leave it unchanged. It does not.

<p align="center"><code>s → s<sup>p</sup></code> &nbsp;·&nbsp; same pixels, same ordering &nbsp;·&nbsp;
<b>uniform grid −36 points, quantile grid ±0.00</b></p>

This repository contains the metric implementation, the reference implementation used for
comparison, and experiment scripts for the study. The numerical-output commands are listed below.

---

## The problem in one example

```text
$ python demo_invariance.py

map: max/p99 = 3.0, zero fraction = 0.15

    p    uniform   quantile   bias (pp)
 0.50     0.9996     0.9995       +0.01
 1.00     0.9996     0.9995       +0.01
 2.00     0.9994     0.9995       -0.02
 4.00     0.5118     0.9995      -48.78

spread over p: uniform 48.79 pp, quantile 0.0000 pp
```

Every row is the *same* score map, raised to a power. The quantile estimator is constant to
numerical precision; the conventional estimator loses almost fifty points.

The effect is governed by the dynamic range of the map. In a controlled simulation the bias grows
from nearly zero to −99 points as `max/p99` increases, with a correlation of +0.978.

## What Q-AUPRO changes

Two estimators, one difference:

| | threshold grid | invariant to `s → s^p` | error at K = 200 |
|---|---|---|---|
| reference AUPRO | `t_k = min + k/K · (max − min)` | no | −0.50 pp |
| **Q-AUPRO** (this repo) | `t_k = Q(k / (K+1))` | **yes** | +0.06 pp |

Everything else is untouched: region enumeration, the `FPR < 0.3` filter and the normalisation of
the false-positive axis by its observed maximum. Q-AUPRO is a drop-in replacement that can be
reported next to the conventional number, and it converges about an order of magnitude faster
(0.001 pp at `K = 1000`).

## What is in this repository

- `qaupro.py` — the proposed estimator, plus the reference estimator for side-by-side comparison.
- `metrics_lib.py` — the reference AUPRO, both as a faithful transcription and as a vectorised
  equivalent used throughout the paper.
- `fuse_eval.py` — CPU-only re-implementation of the trajectory scoring and fusion engine.
- `dump_*.py` / `export_*.py` — GPU-side exporters that turn a trained DeCo-Diff checkpoint into
  per-category score maps (only needed if you want to regenerate the dumps).
- `*.py` experiment scripts — the simulations, sweeps and statistics behind the paper.
- `scripts/` — convenience wrappers for dumping and for reproducing the paper end to end.

**Large files are not stored in this GitHub repository.** Links to the shared dataset files and
model checkpoints are provided below. Precomputed trajectory and detector-score caches are
separate resources; no download link for those caches is currently listed here. The plotting
scripts are not included in this code release; experiment scripts write numerical results to CSV.

## Data and model downloads

The shared dataset files and pretrained model checkpoints are hosted on Baidu Netdisk. They are
not included in the GitHub repository. Open the appropriate link and use its extraction code if
prompted.

| Resource | Baidu Netdisk link | Extraction code |
| --- | --- | --- |
| Dataset files (two folders; including `visa-dataset`) | [Download datasets](https://pan.baidu.com/s/1SdwvVOruRTGWQJVNvah1TA?pwd=pvng) | `pvng` |
| Model checkpoints (two files; including `VISA-model.pt`) | [Download checkpoints](https://pan.baidu.com/s/12l3MP_XYZUXGPPXzIJNavA?pwd=f66x) | `f66x` |

Download the dataset and checkpoint corresponding to the experiment you want to run. Keep the
original dataset directory structure, including images and ground-truth masks. The datasets and
models originate from their respective providers; the sharing links do not change their terms.
Dataset source references are listed under Acknowledgements.

### Using the downloaded resources

Set `DECODIFF_ROOT` to a local DeCo-Diff source checkout as described in Installation. When your
resources are stored outside the upstream default locations, pass their paths explicitly. For
example, after placing the VisA dataset under `data/visa-dataset/` and its checkpoint under
`checkpoints/VISA-model.pt`, run from this repository's root:

```bash
python dump_trajectory.py --dataset visa --split test --data-dir data/visa-dataset --model-path checkpoints/VISA-model.pt --out-dir maps
```

This step generates trajectory caches and requires the GPU dependencies, the upstream source,
and the configured VAE. Use the matching dataset/checkpoint paths for MVTec AD. Generate both
train and test trajectories when the experiment needs normal-training calibration.

### Trajectory and detector-score caches

Raw dataset images and model checkpoints are different from the `.npz` arrays consumed by the
CPU evaluation scripts:

- `maps/{dataset}/{split}/{category}.npz`: progressive trajectory caches.
- `maps_det/{detector}/{dataset}/test/{category}.npz`: detector-score caches.

The two links above are listed for dataset files and model checkpoints, not as a confirmed
precomputed-cache download. Until a cache link is supplied separately, generate the required
inputs using `dump_trajectory.py`, `export_decodiff_scores.py`, and `dump_detectors.py`. Refer
to Data format and Reproducing the paper for the expected layouts and commands. End-to-end
regeneration from the resources in these shares has not been validated as part of this README
update.

Synthetic examples such as `demo_invariance.py` do not require the benchmark downloads. CPU
metric experiments that use prepared score caches do not require rerunning detector inference.

## Installation

The metric side is CPU-only.

```bash
git clone <this-repository>
cd Q-AUPRO
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Regenerating the dumps from a checkpoint additionally needs the GPU stack and a local clone of the
[DeCo-Diff](https://github.com/Beizaee/DeCo-Diff) repository, whose dataloaders and diffusion
sampler are imported directly:

```bash
pip install -r requirements-dump.txt
export DECODIFF_ROOT=/path/to/DeCo-Diff     # Windows: set DECODIFF_ROOT=D:\code\DeCo-Diff
```

## Quick start

Verify the invariance claim without any data:

```bash
python demo_invariance.py
```

Use the metric on your own maps:

```python
import numpy as np
from qaupro import aupro_quantile, aupro_uniform

masks = np.load("mask.npy")      # (N, H, W) uint8, 0/1
scores = np.load("scores.npy")   # (N, H, W) float32

print("reference :", aupro_uniform(masks, scores, n_th=200))
print("Q-AUPRO   :", aupro_quantile(masks, scores, n_th=200))
```

`aupro_quantile` accepts `n_th=500` or `n_th=1000` for a tighter estimate; the cost is a single
extra sort and is negligible against a forward pass. `aupro_rank` is an alias kept for the
experiment scripts.

## Data format

Every dump is a `.npz` file per category, produced by `dump_trajectory.py`:

| key | shape | dtype | meaning |
| --- | --- | --- | --- |
| `x` | `(N, 3, H, W)` | float16 | normalised input image |
| `x0` | `(N, 3, H, W)` | float16 | VAE reconstruction of the input |
| `z0` | `(N, 4, h, w)` | float16 | VAE latent of the input |
| `xk` | `(N, K, 3, H, W)` | float16 | decoded state at each of the `K` progressive steps |
| `zk` | `(N, K, 4, h, w)` | float16 | latent state at each step |
| `seg` | `(N, H, W)` | uint8 | ground-truth mask, all zeros for normal images |
| `label` | `(N,)` | int8 | 1 = anomalous, 0 = normal |

Trajectory dumps live in `maps/{dataset}/{split}/{category}.npz`; detector maps share the same
layout under `maps_det/{detector}/{dataset}/test/{category}.npz` with a single `score` array.

## Reproducing the paper

For benchmark-dependent commands, first obtain or generate the required `maps/` and
`maps_det/` inputs described above. Synthetic experiments do not require those caches:

| Paper item | Command | Output |
| --- | --- | --- |
| Fig. 2, Table I — AUPRO under `s → s^p` | `python transform_sweep.py` and `python artifact_stats.py --dataset mvtec` | `results/transform_sweep.csv`, `results/artifact_stats_mvtec.csv` |
| Fig. 3 — controlled simulation, dynamic range | `python sim_dynamic.py` | `results/sim_dynamic_range.csv` |
| Fig. 4 — convergence of the two grids | `python check_grid_convergence.py` | `results/grid_convergence.csv` |
| Fig. 5, Table II — cross-detector evidence | `python det_artifact.py --dataset mvtec` (and `visa`) | `results/det_artifact_*.csv`, `results/det_summary_*.csv` |
| Table III — trajectory aggregation | `python baseline_eval.py --dataset mvtec` (and `visa`) | `results/aupro_rank_*.csv` |
| Square-root control row | `python sqrt_control.py` | `results/sqrt_control_mvtec.csv` |
| Why every fusion rule collapses | `python amp_vs_base.py` | `results/amp_vs_base_corr.csv` |
| Bias versus skew (simulation) | `python sim_bias.py` | `results/sim_bias.csv` |
| Convergence sanity check | `python quantile_convergence.py` | `results/quantile_convergence.csv` |
| K = 1000 re-check | `python converged_check.py --dataset mvtec` | `results/converged_mvtec.csv` |

`scripts/reproduce_all.sh` runs the CPU-only sequence in order; `scripts/dump_all.ps1` regenerates
the trajectory dumps on a single GPU.

To regenerate the dumps from scratch:

```bash
export DECODIFF_ROOT=/path/to/DeCo-Diff
python dump_trajectory.py --dataset mvtec --split test  --out-dir maps
python dump_trajectory.py --dataset mvtec --split train --max-per-cat 60 --out-dir maps
python dump_trajectory.py --dataset visa  --split test  --out-dir maps
python dump_trajectory.py --dataset visa  --split train --max-per-cat 60 --out-dir maps
python export_decodiff_scores.py
python dump_detectors.py --detector patchcore --dataset mvtec
python dump_detectors.py --detector padim      --dataset mvtec
python dump_detectors.py --detector vae_recon  --dataset mvtec
```

## Repository layout

```text
.
├── qaupro.py                  # Q-AUPRO estimator (the proposed metric)
├── metrics_lib.py             # reference AUPRO, faithful + vectorised
├── demo_invariance.py         # self-contained demo, no data needed
├── fuse_eval.py               # CPU scoring / fusion engine
├── fuse_eval_config.py        # category lists
├── baseline_eval.py           # design-choice comparison under Q-AUPRO
├── transform_sweep.py         # AUPRO versus monotone transform strength
├── artifact_stats.py          # bias statistics and correlations
├── det_artifact.py            # cross-detector evidence
├── sim_bias.py                # simulation, bias versus score distribution
├── sim_dynamic.py             # simulation, bias versus dynamic range
├── check_grid_convergence.py  # convergence of both grids
├── quantile_convergence.py    # convergence sanity check
├── converged_check.py         # K = 1000 re-check
├── sqrt_control.py            # square-root control experiment
├── amp_vs_base.py             # correlation between cross-step mean and baseline
├── check_aupro_artifact.py    # first diagnostic of the defect
├── sweep.py                   # batch evaluation of fusion variants
├── final_search.py            # temporal rule search under Q-AUPRO
├── significance.py            # bootstrap and Wilcoxon tests
├── dump_trajectory.py         # GPU: progressive trajectory export
├── dump_detectors.py          # GPU/CPU: PatchCore / PaDiM / VAE score maps
├── export_decodiff_scores.py  # export the DeCo-Diff baseline as a detector
├── requirements.txt
├── requirements-dump.txt
├── scripts/
│   ├── dump_all.ps1
│   └── reproduce_all.sh
└── data/                      # placeholder, see data/README.md
```

## Caveats and scope

- Both estimators converge as the threshold count grows; the defect is a finite-grid effect. At the
  conventional `K = 200` the value-uniform grid is still 0.50 pp away from its limit, which is what
  the paper quantifies.
- Q-AUPRO coincides with the reference estimator when the score distribution is uniform on its
  support, so it never changes a well-behaved evaluation.
- The analysis is orthogonal to AUPIMO and to Bounded AUKS, which redefine the curve rather than
  its numerical evaluation. The three can be reported together.
- The dumps were produced with a single checkpoint per dataset. The defect is a property of the
  metric, so it does not depend on which checkpoint you use, only on the shape of the maps.

## Citation

```bibtex
@inproceedings{zhang2026qaupro,
  title     = {Monotone Invariance and Finite-Grid Bias in Pixel-Level {AUPRO}
               with a Quantile-Threshold Remedy},
  author    = {Zhang, Huaiqi and Huang, Yang},
  booktitle = {<venue to be added>},
  year      = {2026}
}
```

## License

Released under the MIT License, see [LICENSE](LICENSE).

## Acknowledgements

The trajectory export builds on the official
[DeCo-Diff](https://github.com/Beizaee/DeCo-Diff) implementation, and the datasets are
[MVTec-AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and
[VisA](https://github.com/amazon-science/spot-diff).
