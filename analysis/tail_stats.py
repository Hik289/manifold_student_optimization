"""Distribution of the per-image test bits per dimension of the final mixtures (MNIST and Fashion-MNIST), and the
largest standard deviation that any component assigns to rarely inked pixels. Explains why full-batch EM has a good
median but a poor mean test likelihood. Writes results/tail_<ds>.json.
Run from analysis/ (needs torch and torchvision):  python3 tail_stats.py mnist fmnist
"""
import sys, os, json, math
import numpy as np
import torch, torchvision

sys.path.insert(0, '../src')
from studentizedadam.mfa import mfa_loglik

DATA = os.environ.get('STUDENTIZEDADAM_DATA', '../data')
METHODS = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'oem', 'em', 'ours']
L2, L256 = math.log(2), math.log(256)


def load(ds, train):
    T = torchvision.datasets
    D = (T.MNIST if ds == 'mnist' else T.FashionMNIST)(DATA, train=train, download=False)
    return D.data.reshape(-1, 784)


def run(ds):
    te8, tr8 = load(ds, False), load(ds, True)[:55000]
    g = torch.Generator().manual_seed(1)
    X = (te8.double() + torch.rand(te8.shape, generator=g, dtype=torch.float64)) / 256
    rare = ((tr8 > 0).double().mean(0) < 1e-3) & (tr8.max(0).values > 0)
    out = {}
    for m in METHODS:
        p = f'results/raw/params/main/{ds}/{m}.pt'
        if not os.path.exists(p):
            continue
        P = {k: v.double() for k, v in torch.load(p).items()}
        if not all(torch.isfinite(v).all() for v in P.values()):
            continue
        with torch.no_grad():
            ll = torch.cat([mfa_loglik(X[i:i + 1000], P['a'], P['mu'], P['L'], P['e']) for i in range(0, len(X), 1000)])
        b = ((-ll / 784 + L256) / L2).numpy()
        w = torch.softmax(P['a'], 0)
        alive = w > 1e-3                              # Lion leaves dead components whose sigma drifts without bound
        sd = ((P['L'][alive] ** 2).sum(2) + torch.exp(2 * P['e'][alive])).sqrt().max(0).values
        q = np.quantile(b, [0.5, 0.9, 0.99, 0.999])
        inks_rare = (te8[:, rare | (tr8.max(0).values == 0)] > 0).any(1).numpy()
        worst = np.argsort(-b)[:10]
        hist = json.load(open(f'results/raw/final/main/{ds}/{m}.json'))['hist']
        out[m] = dict(mean=float(b.mean()), median=float(q[0]), q90=float(q[1]), q99=float(q[2]), q999=float(q[3]),
                      max=float(b.max()), trim=float(np.sort(b)[:int(0.99 * len(b))].mean()),
                      rare_sd=float(sd[rare].median()) if rare.any() else None, dead=int((~alive).sum()),
                      emax=float(P['e'].max()), worst10_rare=int(inks_rare[worst].sum()),
                      frac_rare=float(inks_rare.mean()), train_final=(hist[-1]['train'] + L256) / L2)
        print(ds, m, {k: round(v, 4) if v is not None else None for k, v in out[m].items()}, flush=True)
    json.dump(out, open(f'results/tail_{ds}.json', 'w'), indent=1)
    return out


res = {ds: run(ds) for ds in (sys.argv[1:] or ['mnist'])}
