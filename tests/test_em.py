"""EM and online EM for mixtures of factor analyzers."""
import torch

from studentizedadam import MFA, OnlineEM, estep_stats, mfa_loglik, mstep

torch.set_default_dtype(torch.float64)


def data(n=3000, d=6, k=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    L, mu = torch.randn(2, d, k, generator=g), 4 * torch.randn(2, d, generator=g)
    lab = torch.randint(2, (n,), generator=g)
    return mu[lab] + torch.einsum('ndk,nk->nd', L[lab], torch.randn(n, k, generator=g)) + 0.3 * torch.randn(n, d, generator=g)


def test_em_increases_the_likelihood():
    X = data()
    P = {kk: v.detach() for kk, v in MFA(6, 2, 2).init_kmeans(X).param_dict().items()}
    ll = [float(mfa_loglik(X, **P).mean())]
    for _ in range(15):
        S, _ = estep_stats(X, **P)
        P = mstep(S, ridge=0.0)
        ll.append(float(mfa_loglik(X, **P).mean()))
    assert all(b >= a - 1e-9 for a, b in zip(ll, ll[1:]))
    assert ll[-1] > ll[0]


def test_online_em_runs_and_improves():
    X = data()
    m = MFA(6, 2, 2).init_kmeans(X)
    P = {kk: v.detach().clone() for kk, v in m.param_dict().items()}
    before = float(mfa_loglik(X, **P).mean())
    opt = OnlineEM(P, alpha=0.6)
    g = torch.Generator().manual_seed(1)
    for _ in range(200):
        opt.step_batch(X[torch.randint(X.shape[0], (128,), generator=g)])
    assert float(mfa_loglik(X, **P).mean()) > before
