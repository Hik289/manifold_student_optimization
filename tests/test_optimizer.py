"""StudentizedAdam: exact equivariance under changes of units (Adam is not), step bounds, and descent."""
import math

import pytest
import torch

from studentizedadam import MFA, OPTIMIZERS, StudentizedAdam, make_optimizer, mfa_loglik

torch.set_default_dtype(torch.float64)


def planted(n=2000, d=8, k=2, C=2, units_ratio=1.0, seed=0):
    """Samples of a planted MFA whose variables have unique standard deviations spread over units_ratio."""
    g = torch.Generator().manual_seed(seed)
    sig = units_ratio ** (torch.rand(C, d, generator=g) - 0.5)
    L = sig[:, :, None] * torch.randn(C, d, k, generator=g)
    mu = 3 * sig * torch.randn(C, d, generator=g)
    lab = torch.randint(C, (n,), generator=g)
    z, eps = torch.randn(n, k, generator=g), torch.randn(n, d, generator=g)
    X = mu[lab] + torch.einsum('ndk,nk->nd', L[lab], z) + sig[lab] * eps
    return X


def run(method, X, P0, steps=6, lr=0.05, bs=64):
    P = {kk: v.clone().requires_grad_(True) for kk, v in P0.items()}
    opt = make_optimizer(method, P, lr, data_units=X.std(0))
    g = torch.Generator().manual_seed(5)
    for _ in range(steps):
        idx = torch.randint(X.shape[0], (bs,), generator=g)
        loss = -mfa_loglik(X[idx], **P).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {kk: v.detach() for kk, v in P.items()}


def transformed(P, delta, c):
    return dict(a=P['a'], mu=delta * P['mu'] + c, L=delta[None, :, None] * P['L'], e=P['e'] + torch.log(delta))


@pytest.mark.parametrize('method', ['ours', 'ours_tau', 'ours_unique', 'ours_row', 'ours_lf'])
def test_studentizedadam_commutes_with_changes_of_units(method):
    X = planted()
    P0 = {kk: v.detach() for kk, v in MFA(8, 2, 2).init_kmeans(X).param_dict().items()}
    g = torch.Generator().manual_seed(1)
    delta, c = torch.exp(2.5 * torch.randn(8, generator=g)), 5 * torch.randn(8, generator=g)
    P1 = run(method, X, P0)
    P2 = run(method, delta * X + c, transformed(P0, delta, c))
    T1 = transformed(P1, delta, c)
    for kk in P1:
        assert torch.allclose(P2[kk], T1[kk], rtol=1e-9, atol=1e-9), kk


def test_adam_does_not_commute_with_changes_of_units():
    X = planted()
    P0 = {kk: v.detach() for kk, v in MFA(8, 2, 2).init_kmeans(X).param_dict().items()}
    delta, c = torch.exp(2.5 * torch.randn(8, generator=torch.Generator().manual_seed(1))), torch.zeros(8)
    P1, P2 = run('adam', X, P0), run('adam', delta * X + c, transformed(P0, delta, c))
    T1 = transformed(P1, delta, c)
    assert not torch.allclose(P2['mu'], T1['mu'], rtol=1e-3, atol=1e-6)


def test_first_step_moves_every_coordinate_by_at_most_lr_standard_deviations():
    X = planted(units_ratio=1e3)
    m = MFA(8, 2, 2).init_kmeans(X)
    P = m.param_dict()
    mu0, e0, sig0 = P['mu'].detach().clone(), P['e'].detach().clone(), torch.exp(P['e'].detach())
    opt = StudentizedAdam(m, lr=0.1, mean_frame='unique')
    loss = -m.log_prob(X[:256]).mean()
    loss.backward()
    opt.step()
    assert torch.all((P['e'].detach() - e0).abs() <= 0.1 * (1 + 1e-6))
    assert torch.all(((P['mu'].detach() - mu0) / sig0).abs() <= 0.1 * (1 + 1e-6))


def test_studentizedadam_beats_adam_with_heterogeneous_units():
    X = planted(n=4000, units_ratio=1e3, seed=3)
    Xtr, Xte = X[:3000], X[3000:]
    P0 = {kk: v.detach() for kk, v in MFA(8, 2, 2).init_kmeans(Xtr).param_dict().items()}
    nll = {}
    for method, lr in (('ours', 0.02), ('adam', 0.02)):
        P = run(method, Xtr, P0, steps=300, lr=lr, bs=128)
        nll[method] = -float(mfa_loglik(Xte, **P).mean()) / 8
    assert math.isfinite(nll['ours']) and nll['ours'] < nll['adam']


def test_every_named_optimizer_takes_a_step():
    X = planted(n=500)
    for name in OPTIMIZERS:
        P = run(name, X, {kk: v.detach() for kk, v in MFA(8, 2, 2).init_kmeans(X).param_dict().items()}, steps=2)
        assert all(torch.isfinite(v).all() for v in P.values()), name
