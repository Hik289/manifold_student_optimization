"""Units ratio and live components of the fitted mixtures, per data set.

For every data set and method, loads the parameters at the end of training (results/raw/params/main/<ds>/<m>.pt) and
computes, for every component c with weight pi_c > 1e-3 ("live"), the units ratio R_c = max_i sigma_ci / min_i
sigma_ci. Writes data/units_ratio.json with the pi-weighted median of R_c over the live components of the EM fit (the
reference fit, which keeps all components) and of every other fit, and the number of live components per method.
Run from analysis/:  python3 units_ratio.py
"""
import json
import numpy as np
from ptload import load
DATASETS = [('mnist', 'MNIST'), ('fmnist', 'Fashion-MNIST'), ('kmnist', 'KMNIST'), ('usps', 'USPS'),
            ('cifar10g', 'CIFAR-10'), ('svhng', 'SVHN')]

METHODS = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'oem', 'em', 'ours', 'ours_lf']


def wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w, float)[o])
    return float(np.asarray(x)[o][np.searchsorted(cw / cw[-1], 0.5)])


def fit_stats(ds, m):
    try:
        P = load(f'results/raw/params/main/{ds}/{m}.pt')
    except FileNotFoundError:
        return None
    if not all(np.all(np.isfinite(v)) for v in P.values()):
        return dict(live=None, R=None)
    a = P['a'].astype(np.float64)
    pi = np.exp(a - a.max())
    pi /= pi.sum()
    sig = np.exp(P['e'].astype(np.float64))
    R = sig.max(1) / sig.min(1)
    live = pi > 1e-3
    return dict(live=int(live.sum()), R=wmedian(R[live], pi[live]))


def main():
    out = {}
    for ds, _ in DATASETS:
        out[ds] = {m: fit_stats(ds, m) for m in METHODS}
    json.dump(out, open('results/units_ratio.json', 'w'), indent=1)
    for ds, _ in DATASETS:
        print(ds, {m: (v['live'], None if v['R'] is None else round(v['R'], 1)) for m, v in out[ds].items() if v})


if __name__ == '__main__':
    main()
