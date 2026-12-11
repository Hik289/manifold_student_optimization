#!/usr/bin/env bash
# Figures, tables and the numbers quoted in the paper, from the logged results in analysis/results/.
# Outputs go to analysis/out/. Needs numpy and matplotlib. The commented steps also need torch, torchvision and the
# fitted parameters runs/final/main/<data>/<method>.pt copied to analysis/results/raw/params/main/; units_ratio.py
# needs the parameters but not torch.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
# python units_ratio.py             # units ratio and live components of the fitted mixtures (needs the parameters)
python make_results_tex.py          # main results table, ablation and units tables, numbers quoted in the text
python make_live_table.py           # live components
python make_tail_table.py           # per-image likelihoods
python make_planted_table.py        # planted models
python make_pilot_table.py          # step-size pilot runs (100 epochs)
python make_logit_text.py           # runs on logit-transformed pixels
python make_planted_macros.py
python make_cost_table.py           # cost of one step
python fig_method.py                # method figure
python fig_curves.py                # validation curves
python fig_calibration.py mnist     # what the optimizers fit
python fig_calibration.py fmnist
python fig_units.py                 # units and strong factors
python fig_stepsize.py              # step-size sweep (2000 epochs) around the selected step sizes
python fig_ksweep.py                # number of factors per component
python make_ppca_table.py           # PPCA start (needs the fitted parameters for the live components)
python fig_planted.py               # planted models, all variants
# python make_sigma_map.py && python calibration.py mnist fmnist && python tail_stats.py mnist fmnist
# python fig_allcomp.py mnist && python conditioning.py
echo "outputs in analysis/out/"
