"""Gaussian factor models: the log-density of a mixture of factor analyzers (MFA) through the Woodbury identity.

Parameters of a C-component MFA in R^d with k factors:

    a   (C,)       mixture logits, weights pi = softmax(a)
    mu  (C, d)     component means
    L   (C, d, k)  factor loadings Lambda_c
    e   (C, d)     log unique standard deviations, sigma_c = exp(e_c), uniquenesses psi_c = exp(2 e_c)

and Sigma_c = L_c L_c^T + diag(exp(2 e_c)). Every function below costs O(C n d k + C d k^2) operations; no d x d
matrix is ever formed.
"""
import math

import torch

LOG2PI = math.log(2 * math.pi)


def comp_logpdf(X, mu, L, e, chunk=None):
    """log N(x_n; mu_c, Sigma_c) for every component c and every row x_n of X. Returns a (C, n) tensor."""
    C, d, k = L.shape
    pinv = torch.exp(-2.0 * e)                                   # (C,d) inverse uniquenesses
    Lp = L * pinv[:, :, None]                                    # Psi^{-1} Lambda
    M = torch.einsum('cdk,cdl->ckl', L, Lp)                      # Lambda^T Psi^{-1} Lambda
    I = torch.eye(k, device=X.device, dtype=X.dtype)
    Ch = torch.linalg.cholesky_ex(I + M).L
    logdet = 2.0 * e.sum(1) + 2.0 * torch.log(torch.diagonal(Ch, dim1=1, dim2=2)).sum(1)
    out = []
    cs = C if chunk is None else chunk
    for c0 in range(0, C, cs):
        sl = slice(c0, c0 + cs)
        R = X[None, :, :] - mu[sl, None, :]                      # (c,n,d)
        q1 = torch.einsum('cnd,cd->cn', R * R, pinv[sl])
        u = torch.einsum('cnd,cdk->cnk', R, Lp[sl])
        w = torch.linalg.solve_triangular(Ch[sl], u.transpose(1, 2), upper=False)   # Ch^{-1} u
        q2 = (w * w).sum(1)                                      # u^T (I+M)^{-1} u
        out.append(-0.5 * (d * LOG2PI + logdet[sl, None] + q1 - q2))
    return torch.cat(out, 0)


def mfa_loglik(X, a, mu, L, e, chunk=None):
    """Per-row log-likelihood of the mixture, shape (n,)."""
    lp = comp_logpdf(X, mu, L, e, chunk) + torch.log_softmax(a, 0)[:, None]
    return torch.logsumexp(lp, 0)


def responsibilities(X, a, mu, L, e, chunk=None):
    """Posterior component probabilities (C, n) and the per-row log-likelihood (n,)."""
    lp = comp_logpdf(X, mu, L, e, chunk) + torch.log_softmax(a, 0)[:, None]
    return torch.softmax(lp, 0), torch.logsumexp(lp, 0)


def partial_std(L, e):
    """Partial (anti-image) standard deviations tau_i = (Sigma^{-1})_ii^{-1/2}, shape (C, d)."""
    s = torch.exp(e)
    B = L / s[:, :, None]                                        # standardized loadings
    k = L.shape[2]
    M = torch.einsum('cdk,cdl->ckl', B, B)
    Ch = torch.linalg.cholesky_ex(torch.eye(k, device=L.device, dtype=L.dtype) + M).L
    W = torch.linalg.solve_triangular(Ch, B.transpose(1, 2), upper=False)   # (C,k,d)
    w = (W * W).sum(1).clamp(max=1 - 1e-7)                       # b_i^T (I + B^T B)^{-1} b_i
    return s / torch.sqrt(1 - w)


def communalities(L, e):
    """Communalities h_i^2 = |lambda_i|^2 / (|lambda_i|^2 + psi_i), shape (C, d)."""
    ll = (L * L).sum(2)
    return ll / (ll + torch.exp(2 * e))


class MFA(torch.nn.Module):
    """A mixture of factor analyzers as a module with the four parameters a, mu, L, e described above.

    The optimizers of this package update the dictionary ``model.param_dict()``; ``model.log_prob(X)`` gives the
    per-row log-likelihood.
    """

    def __init__(self, d, n_components, n_factors, dtype=None, device=None):
        super().__init__()
        C, k = n_components, n_factors
        kw = dict(dtype=dtype or torch.get_default_dtype(), device=device)
        self.a = torch.nn.Parameter(torch.zeros(C, **kw))
        self.mu = torch.nn.Parameter(torch.zeros(C, d, **kw))
        self.L = torch.nn.Parameter(torch.zeros(C, d, k, **kw))
        self.e = torch.nn.Parameter(torch.zeros(C, d, **kw))

    def param_dict(self):
        return dict(a=self.a, mu=self.mu, L=self.L, e=self.e)

    def log_prob(self, X, chunk=None):
        return mfa_loglik(X, self.a, self.mu, self.L, self.e, chunk)

    def unique_std(self):
        return torch.exp(self.e)

    def communalities(self):
        return communalities(self.L, self.e)

    @torch.no_grad()
    def init_kmeans(self, X, iters=10, n_init=1, loading_scale=0.1, std_floor=1e-3, generator=None):
        """k-means++ seeding and Lloyd steps on X (best of n_init restarts by within-cluster sum of squares); small
        random loadings; unique standard deviations equal to the standard deviations of the data. With n_init=1
        this is the initialization of the experiments."""
        C, d, k = self.L.shape
        g = generator if generator is not None else torch.Generator().manual_seed(3)
        Z = X.to(self.mu.dtype)
        best, best_sse = None, float('inf')
        for _ in range(n_init):
            idx = [int(torch.randint(Z.shape[0], (1,), generator=g))]
            d2 = ((Z - Z[idx[0]]) ** 2).sum(1)
            for _ in range(C - 1):
                j = int(torch.multinomial((d2 / d2.sum()).cpu(), 1, generator=g))
                idx.append(j)
                d2 = torch.minimum(d2, ((Z - Z[j]) ** 2).sum(1))
            mu = Z[idx].clone()
            for _ in range(iters):
                lab = torch.cdist(Z, mu).argmin(1)
                for c in range(C):
                    m = lab == c
                    if m.any():
                        mu[c] = Z[m].mean(0)
            sse = float(torch.cdist(Z, mu).min(1).values.pow(2).sum())
            if sse < best_sse:
                best, best_sse = mu, sse
        sd = Z.std(0).clamp_min(std_floor)
        self.mu.copy_(best)
        self.L.copy_(torch.randn(C, d, k, generator=g).to(sd) * loading_scale * sd[None, :, None] / math.sqrt(k))
        self.e.copy_(torch.log(sd)[None, :].expand(C, d))
        self.a.zero_()
        return self
