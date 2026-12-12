"""Planted factor models and mixtures with stochastic minibatch gradients ("theory in numbers").

Scenarios (one sweep variable each):
  units:       one factor analyzer; units ratio R = sigma_max / sigma_min across the variables;
  mixture:     two components; in component 2 a random half of the variables have unique standard deviations
               smaller by the factor rho than in component 1 ("background variables");
  communality: one factor analyzer with all communalities equal to h2 (R = 1).
Fresh minibatches of 256 points are drawn from the planted model at every step. Every method runs T steps with a
constant learning rate from a grid. We report the excess negative log-likelihood per dimension on a fixed test
sample relative to the planted model, averaged over the last three checkpoints (steps 0.9T, 0.95T, T).
"""
import argparse
import json
import math
import os
import time
import torch
from .optim import make_optimizer
from .em import OnlineEM
from .mfa import mfa_loglik

torch.set_default_dtype(torch.float64)


def planted(scenario, value, d, k, gen):
    comps = []
    dirs = torch.randn(d, k, generator=gen)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    if scenario == 'communality':
        h2 = torch.full((d,), value)
        R = 1.0
    else:
        h2 = 0.3 + 0.5 * torch.rand(d, generator=gen)
        R = value if scenario == 'units' else 10.0
    B = dirs * torch.sqrt(h2 / (1 - h2))[:, None]
    u = torch.rand(d, generator=gen) * 2 - 1
    u[0], u[1] = -1.0, 1.0
    sig = 10.0 ** (u * 0.5 * math.log10(R))
    mu = sig * 3.0 * torch.randn(d, generator=gen)
    comps.append(dict(mu=mu, L=sig[:, None] * B, e=torch.log(sig)))
    if scenario == 'mixture':
        rho = value
        bg = torch.rand(d, generator=gen) < 0.5
        sig2 = sig * torch.where(bg, torch.full((d,), 1.0 / rho), torch.ones(d))
        dirs2 = torch.randn(d, k, generator=gen)
        dirs2 = dirs2 / dirs2.norm(dim=1, keepdim=True)
        B2 = dirs2 * torch.sqrt(h2 / (1 - h2))[:, None]
        mu2 = mu + sig * 6.0 * torch.sign(torch.randn(d, generator=gen))
        comps.append(dict(mu=mu2, L=sig2[:, None] * B2, e=torch.log(sig2)))
    return comps


def sample(comps, n, gen):
    C = len(comps)
    d, k = comps[0]['L'].shape
    lab = torch.randint(C, (n,), generator=gen)
    z = torch.randn(n, k, generator=gen)
    eps = torch.randn(n, d, generator=gen)
    X = torch.empty(n, d)
    for c, P in enumerate(comps):
        m = lab == c
        X[m] = P['mu'] + z[m] @ P['L'].T + eps[m] * torch.exp(P['e'])
    return X, lab


def stack(comps):
    return dict(a=torch.zeros(len(comps)), mu=torch.stack([c['mu'] for c in comps]),
                L=torch.stack([c['L'] for c in comps]), e=torch.stack([c['e'] for c in comps]))


def run(method, lr, comps, Xte, nll_star, units, T, bs, delta, gen_init, gen_data):
    C = len(comps)
    d, k = comps[0]['L'].shape
    P = {}
    mus, Ls, es = [], [], []
    for c in comps:                                     # initialization in each component's data units
        msd = torch.sqrt((c['L'] ** 2).sum(1) + torch.exp(2 * c['e']))
        mus.append(c['mu'] + delta * msd * torch.randn(d, generator=gen_init))
        Ls.append(0.1 * msd[:, None] * torch.randn(d, k, generator=gen_init) / math.sqrt(k))
        es.append(torch.log(msd))
    P = dict(a=torch.zeros(C), mu=torch.stack(mus), L=torch.stack(Ls), e=torch.stack(es))
    grad = method != 'oem'
    for v in P.values():
        v.requires_grad_(grad)
    opt = make_optimizer(method, P, lr, data_units=units) if grad else OnlineEM(P, lr)
    checks = sorted(set([int(T * f) for f in (0.9, 0.95, 1.0)] + [int(T * j / 20) for j in range(1, 21)]))
    curve = []
    for t in range(1, T + 1):
        Xb, _ = sample(comps, bs, gen_data)
        if grad:
            loss = -mfa_loglik(Xb, P['a'], P['mu'], P['L'], P['e']).mean() / d
            if not torch.isfinite(loss):
                return None, curve
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            try:
                opt.step_batch(Xb)
            except RuntimeError:
                return None, curve
        if t in checks:
            with torch.no_grad():
                ex = (-mfa_loglik(Xte, P['a'], P['mu'], P['L'], P['e']).mean() / d).item() - nll_star
            if not math.isfinite(ex):
                return None, curve
            curve.append((t, ex))
    final = sum(e for t, e in curve if t >= int(0.9 * T)) / 3.0
    return final, curve


GRIDS = {'sgdm': [10 ** (j / 2) for j in range(-16, -1)], 'lion': [10 ** (j / 2) for j in range(-12, -1)],
         'oem': [0.55, 0.6, 0.7, 0.85]}
DEFAULT = [10 ** (j / 2) for j in range(-10, 1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scenario', default='units')            # units | mixture | communality
    p.add_argument('--value', type=float, required=True)
    p.add_argument('--d', type=int, default=30)
    p.add_argument('--k', type=int, default=3)
    p.add_argument('--T', type=int, default=3000)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--delta', type=float, default=1.0)
    p.add_argument('--n_test', type=int, default=20000)
    p.add_argument('--methods', default='adam,rmsprop,sgdm,lion,adam_std,oem,ours_unique,ours,ours_lf')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    comps = planted(a.scenario, a.value, a.d, a.k, torch.Generator().manual_seed(7))
    Xte, _ = sample(comps, a.n_test, torch.Generator().manual_seed(8))
    S = stack(comps)
    nll_star = (-mfa_loglik(Xte, S['a'], S['mu'], S['L'], S['e']).mean() / a.d).item()
    Xu, _ = sample(comps, 20000, torch.Generator().manual_seed(9))
    units = Xu.std(0)
    res = dict(args=vars(a), nll_star=nll_star, methods={})
    for m in a.methods.split(','):
        best, rows, t0 = None, [], time.time()
        for lr in GRIDS.get(m, DEFAULT):
            fin, curve = run(m, lr, comps, Xte, nll_star, units, a.T, a.bs, a.delta,
                             torch.Generator().manual_seed(10), torch.Generator().manual_seed(11))
            rows.append(dict(lr=lr, final=fin))
            if fin is not None and (best is None or fin < best['final']):
                best = dict(lr=lr, final=fin, curve=curve)
        res['methods'][m] = dict(best=best, grid=rows, time=time.time() - t0)
        print(m, None if best is None else (best['lr'], f"{best['final']:.3e}"), f"{time.time()-t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w'))


if __name__ == '__main__':
    main()
