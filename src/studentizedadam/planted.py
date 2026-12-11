"""Planted factor models ("theory in numbers").

Population setting with exact gradients: for a planted model (mu*, Lambda*, e*) the loss per dimension is
    f(theta) = [ 1/2 log det Sigma + 1/2 tr(Sigma^{-1} (Sigma* + (mu-mu*)(mu-mu*)^T)) ] / d,
and we record the number of steps each optimizer needs to bring the excess loss f - f* below eps,
with its learning rate tuned over a grid. Two sweeps:
  units:       units ratio R = sigma_max / sigma_min in {1, ..., 1e6}, communalities fixed;
  communality: all communalities equal to h2 in {0.5, ..., 0.999}, R = 1.
Problems with different R are related by an exact change of units, and the initialization is expressed in
data units (marginal standard deviations), so unit-equivariant methods give identical step counts for all R.
"""
import argparse
import json
import math
import os
import time
import torch
from .optim import make_optimizer
from .em import mstep

torch.set_default_dtype(torch.float64)


def make_problem(d, k, R, h2, delta, gen):
    """Planted model with units ratio R (log-uniform unit standard deviations, extremes exact) and
    communalities h2 (tensor of length d)."""
    dirs = torch.randn(d, k, generator=gen)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    Bs = dirs * torch.sqrt(h2 / (1 - h2))[:, None]
    u = torch.rand(d, generator=gen) * 2 - 1
    u[0], u[1] = -1.0, 1.0
    sig = 10.0 ** (u * 0.5 * math.log10(R))
    Ls = sig[:, None] * Bs
    mus = sig * 3.0 * torch.randn(d, generator=gen)
    Sig = Ls @ Ls.T + torch.diag(sig ** 2)
    msd = torch.sqrt(torch.diagonal(Sig))                     # marginal standard deviations ("data units")
    z0 = torch.randn(d, generator=gen)
    G0 = torch.randn(d, k, generator=gen)
    init = dict(mu=mus + delta * msd * z0, L=0.1 * msd[:, None] * G0 / math.sqrt(k), e=torch.log(msd))
    fstar = 0.5 * torch.logdet(Sig).item() / d + 0.5
    return dict(mus=mus, Ls=Ls, es=torch.log(sig), Sig=Sig, msd=msd, init=init, fstar=fstar, B=Bs)


def loss(Pr, mu, L, e):
    d = mu.shape[-1]
    Sig = L @ L.T + torch.diag(torch.exp(2 * e))
    dm = (mu - Pr['mus'])[:, None]
    Ch, info = torch.linalg.cholesky_ex(Sig)
    if info.item() != 0:
        return None
    A = torch.cholesky_solve(Pr['Sig'] + dm @ dm.T, Ch)
    return (torch.log(torch.diagonal(Ch)).sum() + 0.5 * torch.trace(A)) / d


@torch.no_grad()
def em_step(Pr, P):
    mu, L, e = P['mu'][0], P['L'][0], P['e'][0]
    k = L.shape[1]
    Sig = L @ L.T + torch.diag(torch.exp(2 * e))
    beta = torch.linalg.solve(Sig, L).T                       # Lambda^T Sigma^{-1}
    Cz = torch.eye(k) - beta @ L                              # Cov(z | x)
    off = Pr['mus'] - mu
    C2 = Pr['Sig'] + torch.outer(off, off)                    # E[(x-mu)(x-mu)^T]
    S = dict(S0=torch.ones(1), Sx=Pr['mus'][None],
             Sxx=(torch.diagonal(Pr['Sig']) + Pr['mus'] ** 2)[None],
             Sxz=((Pr['Sig'] + torch.outer(Pr['mus'], off)) @ beta.T)[None],
             Sz=(beta @ off)[None], Szz=(beta @ C2 @ beta.T + Cz)[None])
    new = mstep(S)
    for kk in ('mu', 'L', 'e'):
        P[kk].copy_(new[kk])


def run(Pr, method, lr, eps, T, d, k):
    P = dict(a=torch.zeros(1), mu=Pr['init']['mu'].clone()[None], L=Pr['init']['L'].clone()[None],
             e=Pr['init']['e'].clone()[None])
    grad = method != 'em'
    for v in P.values():
        v.requires_grad_(grad)
    if grad:
        opt = make_optimizer(method, P, lr, data_units=Pr['msd'])
    curve, hit = [], None
    marks = set(int(round(10 ** (j / 20))) for j in range(0, 20 * int(math.log10(T)) + 1))
    for t in range(1, T + 1):
        if grad:
            f = loss(Pr, P['mu'][0], P['L'][0], P['e'][0])
            if f is None:
                return None, curve
            ex = f.item() - Pr['fstar']
            opt.zero_grad()
            f.backward()
            opt.step()
        else:
            with torch.no_grad():
                f = loss(Pr, P['mu'][0], P['L'][0], P['e'][0])
            if f is None:
                return None, curve
            ex = f.item() - Pr['fstar']
            em_step(Pr, P)
        if not math.isfinite(ex) or ex > 1e6:
            return None, curve
        if t - 1 in marks or t == 1:
            curve.append((t - 1, ex))
        if ex <= eps:
            hit = t - 1
            curve.append((t - 1, ex))
            break
    return hit, curve


GRIDS = {'sgdm': [10 ** (j / 4) for j in range(-48, 1)], 'em': [0.0]}
DEFAULT = [10 ** (j / 4) for j in range(-24, 3)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sweep', default='units')               # units | communality
    p.add_argument('--value', type=float, required=True)     # R for units, h2 for communality
    p.add_argument('--d', type=int, default=30)
    p.add_argument('--k', type=int, default=3)
    p.add_argument('--eps', type=float, default=1e-4)
    p.add_argument('--T', type=int, default=20000)
    p.add_argument('--delta', type=float, default=3.0)
    p.add_argument('--methods', default='adam,rmsprop,sgdm,lion,adam_std,em,ours_unique,ours,ours_lf')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(7)
    if a.sweep == 'units':
        h2 = 0.3 + 0.5 * torch.rand(a.d, generator=torch.Generator().manual_seed(11))
        Pr = make_problem(a.d, a.k, a.value, h2, a.delta, gen)
    else:
        Pr = make_problem(a.d, a.k, 1.0, torch.full((a.d,), a.value), a.delta, gen)
    s = torch.linalg.eigvalsh(Pr['B'].T @ Pr['B'])
    res = dict(args=vars(a), snr=s.tolist(), methods={})
    for m in a.methods.split(','):
        best, rows, t0 = None, [], time.time()
        for lr in GRIDS.get(m, DEFAULT):
            hit, curve = run(Pr, m, lr, a.eps, a.T, a.d, a.k)
            rows.append(dict(lr=lr, steps=hit))
            if hit is not None and (best is None or hit < best['steps']):
                best = dict(lr=lr, steps=hit, curve=curve)
        res['methods'][m] = dict(best=best, grid=rows, time=time.time() - t0)
        print(m, None if best is None else (best['lr'], best['steps']), f"{time.time()-t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'))


if __name__ == '__main__':
    main()
