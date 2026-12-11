"""The Fisher information in studentized coordinates: it depends on the standardized loadings B only, and its
loading block has the closed-form spectrum of the paper (Theorem 2.1)."""
import itertools

import torch

torch.set_default_dtype(torch.float64)


def fisher_in_frame(mu, L, e):
    """Fisher information per observation of N(mu, L L^T + diag(exp 2e)) in the frame coordinates
    (omega, beta, epsilon): d mu = S omega, d L = S beta, d e = epsilon. Computed from Jacobians by autograd."""
    d, k = L.shape
    S = torch.diag(torch.exp(e))

    def mean_cov(z):
        om, be, ep = z[:d], z[d:d + d * k].reshape(d, k), z[d + d * k:]
        mu1, L1, e1 = mu + S @ om, L + S @ be, e + ep
        return mu1, L1 @ L1.T + torch.diag(torch.exp(2 * e1))

    z0 = torch.zeros(d + d * k + d)
    Jm = torch.autograd.functional.jacobian(lambda z: mean_cov(z)[0], z0)            # (d, p)
    Jc = torch.autograd.functional.jacobian(lambda z: mean_cov(z)[1], z0)            # (d, d, p)
    Si = torch.linalg.inv(L @ L.T + torch.diag(torch.exp(2 * e)))
    p = z0.numel()
    G = Jm.T @ Si @ Jm
    A = torch.einsum('ij,jkp->ikp', Si, Jc)                                           # Sigma^{-1} dSigma
    G = G + 0.5 * torch.einsum('ijp,jiq->pq', A, A)
    return G.reshape(p, p)


def model(d=5, k=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(d, generator=g), torch.randn(d, k, generator=g), 0.7 * torch.randn(d, generator=g)


def test_fisher_does_not_depend_on_units():
    mu, L, e = model()
    g = torch.Generator().manual_seed(1)
    delta = torch.exp(3 * torch.randn(5, generator=g))           # units spread over several orders of magnitude
    c = 10 * torch.randn(5, generator=g)
    G1 = fisher_in_frame(mu, L, e)
    G2 = fisher_in_frame(delta * mu + c, delta[:, None] * L, e + torch.log(delta))
    assert torch.allclose(G1, G2, atol=1e-9, rtol=1e-9)


def test_fisher_closed_form_in_standardized_loadings():
    mu, L, e = model()
    d, k = L.shape
    B = L / torch.exp(e)[:, None]
    St_inv = torch.linalg.inv(B @ B.T + torch.eye(d))
    G = fisher_in_frame(mu, L, e)
    assert torch.allclose(G[:d, :d], St_inv, atol=1e-10)                           # mean block
    rng = torch.Generator().manual_seed(2)
    for _ in range(5):                                                              # whole quadratic form
        om, be, ep = torch.randn(d, generator=rng), torch.randn(d, k, generator=rng), torch.randn(d, generator=rng)
        Xi = be @ B.T + B @ be.T + 2 * torch.diag(ep)
        q = om @ St_inv @ om + 0.5 * torch.trace(St_inv @ Xi @ St_inv @ Xi)
        z = torch.cat([om, be.reshape(-1), ep])
        assert torch.allclose(z @ G @ z, q, atol=1e-9)


def test_loading_block_spectrum():
    mu, L, e = model(d=6, k=3, seed=4)
    d, k = L.shape
    G = fisher_in_frame(mu, L, e)
    Gbb = G[d:d + d * k, d:d + d * k]
    B = L / torch.exp(e)[:, None]
    s = torch.linalg.eigvalsh(B.T @ B).flip(0)
    pred = [0.0] * (k * (k - 1) // 2)
    pred += [float(sj / (1 + sj)) for sj in s for _ in range(d - k)]
    pred += [float(2 * sj / (1 + sj) ** 2) for sj in s]
    pred += [float((s[j] + s[l]) / ((1 + s[j]) * (1 + s[l]))) for j, l in itertools.combinations(range(k), 2)]
    got = torch.linalg.eigvalsh(Gbb)
    assert torch.allclose(got, torch.tensor(sorted(pred)), atol=1e-8)
    assert float(got.max()) <= 1 + 1e-10                                            # all at most one
