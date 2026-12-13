#!/usr/bin/env bash
# Run one family of experiments.
#   bash scripts/reproduce.sh main      --gpus 0,1 --per-gpu 4   # main comparison: 6 data sets x 9 optimizers, 2000 epochs
#   bash scripts/reproduce.sh ablation  --gpus 0,1               # ablations on MNIST, Fashion-MNIST, KMNIST and CIFAR-10
#   bash scripts/reproduce.sh units     --gpus 0,1               # MNIST with pixels rescaled by 10^U(-r,r)
#   bash scripts/reproduce.sh lr        --gpus 0,1               # step sizes eta/10 ... 10 eta on MNIST
#   bash scripts/reproduce.sh k         --gpus 0,1               # number of factors k in {8, 16, 64}
#   bash scripts/reproduce.sh ppca      --gpus 0,1               # start from per-component PPCA fits
#   bash scripts/reproduce.sh logit     --gpus 0                 # MNIST in logit space
#   bash scripts/reproduce.sh planted   --gpus cpu --per-gpu 8   # planted factor models (CPU, float64)
#   bash scripts/reproduce.sh pilots    --gpus 0,1               # step-size selection (100 epochs)
# Every run writes runs/<...>.json (arguments and curves) and runs/<...>.pt (fitted parameters).
set -euo pipefail
cd "$(dirname "$0")/.."
family="${1:?usage: reproduce.sh <main|ablation|units|lr|k|ppca|logit|planted|pilots> [runner options]}"; shift
case "$family" in
  pilots) files="experiments/jobs/pilots/pilot_k8.txt experiments/jobs/pilots/pilot_k32.txt" ;;
  *)      files="experiments/jobs/${family}.txt" ;;
esac
python experiments/runner.py $files "$@"
