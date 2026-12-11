"""Calibration of the fitted mixtures: communalities and model-to-data variance ratios per (component, pixel).

For every method, loads the parameters at the end of training (results/raw/params/main/<ds>/<method>.pt), computes the
responsibilities of the test images, the responsibility-weighted variance v_ci of every pixel in every component,
and compares it with the model variance Sigma_ii = |lambda_i|^2 + sigma_i^2 and the communality h_i^2. A pair
(c, i) is "constant" when the pixel varies within the component by less than 4/256 (v_ci < (4/256)^2 / 12 * 12 =
(4/256)^2: four gray levels), and "active" otherwise. Saves data/calibration_<ds>.npz (summary numbers and the
communality maps of the components closest to four class means) for fig_calibration.py and the tables.
Run from analysis/ (needs torch and torchvision):  python3 calibration.py mnist fmnist
"""
import sys, os, json
import numpy as np
import torch, torchvision

sys.path.insert(0, '../src')
from studentizedadam.mfa import responsibilities

DATA = os.environ.get('STUDENTIZEDADAM_DATA', '../data')
METHODS = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'oem', 'em', 'ours', 'ours_lf']
CLASSES = {'mnist': (0, 1, 3, 7), 'fmnist': (0, 1, 7, 8)}     # fmnist: T-shirt, trouser, sneaker, bag


def test_set(ds):
    T = torchvision.datasets
    D = (T.MNIST if ds == 'mnist' else T.FashionMNIST)(DATA, train=False, download=False)
    g = torch.Generator().manual_seed(1)
    X = (D.data.reshape(-1, 784).double() + torch.rand(D.data.shape[0], 784, generator=g, dtype=torch.float64)) / 256
    return X, D.targets


def main(ds):
    X, y = test_set(ds)
    refs = [X[y == c].mean(0) for c in CLASSES[ds]]
    out = {}
    for m in METHODS:
        p = f'results/raw/params/main/{ds}/{m}.pt'
        if not os.path.exists(p):
            continue
        P = {k: v.double() for k, v in torch.load(p).items()}
        if not all(torch.isfinite(v).all() for v in P.values()):
            continue
        sig = torch.exp(P['e'])
        ll2 = (P['L'] ** 2).sum(2)
        Sii = ll2 + sig ** 2
        h2 = ll2 / Sii
        R, _ = responsibilities(X, P['a'], P['mu'], P['L'], P['e'], chunk=5)
        Wt = R / R.sum(1, keepdim=True).clamp_min(1e-12)
        mu_d = Wt @ X
        v = (Wt @ X ** 2 - mu_d ** 2).clamp_min(1e-12)
        mass = R.sum(1) / R.sum()
        act = v > (4 / 256) ** 2
        ratio = (Sii / v)
        w = mass[:, None].expand_as(v)
        def wq(x, msk, q):
            xv, wv = x[msk].numpy(), w[msk].numpy()
            o = np.argsort(xv); cw = np.cumsum(wv[o]); cw /= cw[-1]
            return float(xv[o][np.searchsorted(cw, q)])
        comps = [int(((P['mu'] - r) ** 2).sum(1).argmin()) for r in refs]
        out[m] = dict(
            ratio_act_med=wq(ratio, act, 0.5), ratio_act_q90=wq(ratio, act, 0.9),
            ratio_const_med=wq(ratio, ~act, 0.5),
            h2_const_med=wq(h2, ~act, 0.5), h2_act_med=wq(h2, act, 0.5),
            lam_act_med=wq(ll2.sqrt(), act, 0.5),
            sig_min=float(sig.min()), sig_max=float(sig.max()),
            # units ratio inside a component (median over components) and across components (over pixels)
            R_comp_med=float(np.median((sig.max(1).values / sig.min(1).values).numpy())),
            Rmix_max=float((sig.max(0).values / sig.min(0).values).max()),
            Rmix_med=float((sig.max(0).values / sig.min(0).values).median()),
            maps=h2[comps].numpy().reshape(-1, 28, 28), means=P['mu'][comps].numpy().reshape(-1, 28, 28),
            sigmaps=sig[comps].numpy().reshape(-1, 28, 28),
            allmaps=h2.numpy().astype(np.float32).reshape(-1, 28, 28),
            allmeans=P['mu'].numpy().astype(np.float32).reshape(-1, 28, 28),
            allsig=sig.numpy().astype(np.float32).reshape(-1, 28, 28), mass=mass.numpy(),
            logratio_hist=np.histogram(np.log10(ratio[act].numpy()), bins=np.linspace(-1, 5, 61),
                                       weights=w[act].numpy())[0],
        )
        print(f"{ds} {m:9s} ratio(active) med {out[m]['ratio_act_med']:9.2f} q90 {out[m]['ratio_act_q90']:9.1f} | "
              f"h2 const med {out[m]['h2_const_med']:.2f} active {out[m]['h2_act_med']:.2f} | "
              f"|lam| active med {out[m]['lam_act_med']:.3f}", flush=True)
    np.savez(f'results/calibration_{ds}.npz', **{f'{m}__{k}': np.asarray(v) for m, d in out.items() for k, v in d.items()})
    json.dump({m: {k: v for k, v in d.items() if not isinstance(v, np.ndarray)} for m, d in out.items()},
              open(f'results/calibration_{ds}.json', 'w'), indent=1)


def fmt(x):
    if x >= 100:
        return f"{x:,.0f}".replace(',', '{,}')
    if x >= 10:
        return f"{x:.0f}"
    if x >= 1.5:
        return f"{x:.1f}"
    return f"{x:.2f}"


def write_macros():
    """Numbers quoted in the text: \\Cal<Method> = median model/data variance ratio of active pixels (MNIST), etc."""
    mac = []
    for ds, key in [('mnist', ''), ('fmnist', 'Fashion')]:
        p = f'results/calibration_{ds}.json'
        if not os.path.exists(p):
            continue
        J = json.load(open(p))
        for m, d in J.items():
            name = ''.join(w.title() for w in m.split('_'))
            mac.append(f"\\newcommand{{\\Cal{key}{name}}}{{{fmt(d['ratio_act_med'])}}}")
            mac.append(f"\\newcommand{{\\Hconst{key}{name}}}{{{d['h2_const_med']:.2f}}}")
            mac.append(f"\\newcommand{{\\Lam{key}{name}}}{{{d['lam_act_med']:.2f}}}")
        if 'ours' in J:
            mac.append(f"\\newcommand{{\\Rcomp{key}}}{{{fmt(J['ours']['R_comp_med'])}}}")
            mac.append(f"\\newcommand{{\\Rmix{key}}}{{{fmt(J['ours']['Rmix_med'])}}}")
            mac.append(f"\\newcommand{{\\RmixMax{key}}}{{{fmt(J['ours']['Rmix_max'])}}}")
    open('out/calibration_macros.tex', 'w').write('\n'.join(mac) + '\n')
    print('\n'.join(mac))


if __name__ == '__main__':
    for ds in sys.argv[1:]:
        main(ds)
    write_macros()
