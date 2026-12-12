#!/usr/bin/env bash
# Summaries of the logged results in analysis/results/, written to analysis/out/.
# summarize.py needs only the JSON logs. The other steps also need torch, torchvision, the data sets and the fitted
# parameters runs/final/main/<data>/<method>.pt copied to analysis/results/raw/params/main/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
python summarize.py > /dev/null         # test bits per dimension of every run, one table per family (out/summary.md)
if [ -d results/raw/params/main ]; then
  python units_ratio.py                 # units ratio and live components of the fitted mixtures
  python calibration.py mnist fmnist    # communalities and model/data variance ratios
  python tail_stats.py mnist fmnist     # per-image test likelihoods
  python conditioning.py                # condition numbers in raw and studentized coordinates
fi
echo "outputs in analysis/out/"
