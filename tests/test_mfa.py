"""The Woodbury log-density, partial standard deviations and communalities against dense linear algebra."""
import math

import torch

from studentizedadam import MFA, communalities, comp_logpdf, mfa_loglik, partial_std

torch.set_default_dtype(torch.float64)


def random_mfa(C=3, d=7, k=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(a=torch.randn(C, generator=g), mu=torch.randn(C, d, generator=g),
                L=torch.randn(C, d, k, generator=g), e=0.5 * torch.randn(C, d, generator=g))


def dense_cov(P):
    return P['L'] @ P['L'].transpose(1, 2) + torch.diag_embed(torch.exp(2 * P['e']))


def test_component_logpdf_matches_dense_gaussian():
    P = random_mfa()
    X = torch.randn(11, 7, generator=torch.Generator().manual_seed(1))
    S = dense_cov(P)
    for c in range(3):
        ref = torch.distributions.MultivariateNormal(P['mu'][c], covariance_matrix=S[c]).log_prob(X)
        assert torch.allclose(comp_logpdf(X, P['mu'], P['L'], P['e'])[c], ref, atol=1e-10)


def test_mixture_loglik_is_logsumexp_of_components():
    P = random_mfa()
    X = torch.randn(5, 7, generator=torch.Generator().manual_seed(2))
    lp = comp_logpdf(X, P['mu'], P['L'], P['e']) + torch.log_softmax(P['a'], 0)[:, None]
    assert torch.allclose(mfa_loglik(X, **P), torch.logsumexp(lp, 0), atol=1e-12)


def test_partial_std_and_communality_ordering():
    P = random_mfa()
    S = dense_cov(P)
    tau_ref = torch.diagonal(torch.linalg.inv(S), dim1=1, dim2=2) ** -0.5
    tau = partial_std(P['L'], P['e'])
    assert torch.allclose(tau, tau_ref, atol=1e-10)
    sig, marg = torch.exp(P['e']), torch.diagonal(S, dim1=1, dim2=2).sqrt()
    # Guttman: unique sd <= partial sd <= marginal sd, hence SMC <= communality
    assert torch.all(sig <= tau + 1e-12) and torch.all(tau <= marg + 1e-12)
    h2 = communalities(P['L'], P['e'])
    assert torch.allclose(h2, (P['L'] ** 2).sum(2) / marg ** 2, atol=1e-12)
    smc = 1 - tau ** 2 / marg ** 2
    assert torch.all(smc <= h2 + 1e-12)


def test_module_init_and_log_prob():
    X = torch.rand(300, 10, generator=torch.Generator().manual_seed(3))
    m = MFA(10, 4, 2, dtype=torch.float64).init_kmeans(X)
    lp = m.log_prob(X)
    assert lp.shape == (300,) and torch.isfinite(lp).all()
    assert torch.allclose(m.unique_std()[0], X.std(0).clamp_min(1e-3))
    assert math.isfinite(float(m.communalities().mean()))
