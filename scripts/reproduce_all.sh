#!/usr/bin/env bash
# Reproduce every CPU-side result of the paper from the precomputed score maps.
#
# Usage
#   ./scripts/reproduce_all.sh            # everything
#   ./scripts/reproduce_all.sh metrics    # only the metric-side experiments
#
# Expects the extracted archive to sit in the repository root (maps/, maps_det/).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python}"
GROUP="${1:-all}"

say() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

need() {
  if [ ! -d "$1" ]; then
    echo "missing directory: $1"
    echo "download the precomputed score maps and extract them into $ROOT"
    exit 1
  fi
}

if [ "$GROUP" = "all" ] || [ "$GROUP" = "metrics" ]; then
  need maps
  say "AUPRO under monotone transforms (Fig. 2, Table I)"
  "$PY" transform_sweep.py
  "$PY" artifact_stats.py --dataset mvtec
  "$PY" artifact_stats.py --dataset visa

  say "controlled simulations (Fig. 3)"
  "$PY" sim_dynamic.py
  "$PY" sim_bias.py

  say "convergence of the two grids (Fig. 4)"
  "$PY" check_grid_convergence.py
  "$PY" quantile_convergence.py

  say "square-root control and the fusion collapse"
  "$PY" sqrt_control.py
  "$PY" amp_vs_base.py
fi

if [ "$GROUP" = "all" ] || [ "$GROUP" = "detectors" ]; then
  need maps_det
  say "cross-detector evidence (Fig. 5, Table II)"
  for ds in mvtec visa; do
    "$PY" det_artifact.py --dataset "$ds"
  done
fi

if [ "$GROUP" = "all" ] || [ "$GROUP" = "fusion" ]; then
  need maps
  say "trajectory aggregation under Q-AUPRO (Table III)"
  for ds in mvtec visa; do
    "$PY" baseline_eval.py --dataset "$ds"
  done

  say "temporal rule search"
  for ds in mvtec visa; do
    "$PY" final_search.py --dataset "$ds"
  done

  say "K = 1000 re-check"
  for ds in mvtec visa; do
    "$PY" converged_check.py --dataset "$ds"
  done
fi

say "done, see results/"
