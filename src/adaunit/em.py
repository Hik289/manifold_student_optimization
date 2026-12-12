"""Expectation-maximization for mixtures of factor analyzers (Ghahramani and Hinton, 1996):
full-batch EM and online EM (Cappe and Moulines, 2009) with step sizes gamma_t = (t+1)^(-alpha)."""
import torch
from .mfa import responsibilities


@torch.no_grad()
def estep_stats(X, a, mu, L, e, chunk=None):
    """Sufficient statistics of one batch. Returns dict of sums and the summed log-likelihood."""
    C, d, k = L.shape
    R_, ll = responsibilities(X, a, mu, L, e, chunk)             # (C,n), (n,)
    pinv = torch.exp(-2.0 * e)
    Lp = L * pinv[:, :, None]
    M = torch.einsum('cdk,cdl->ckl', L, Lp)
    I = torch.eye(k, device=X.device, dtype=X.dtype)
    Minv = torch.linalg.inv_ex(I + M, check_errors=False).inverse  # Cov(z | x); no host sync (same kernel as inv)
    beta = torch.einsum('ckl,cdl->ckd', Minv, Lp)                 # Lambda^T Sigma^{-1}
    S0 = R_.sum(1)                                                # (C,)
    Sx = R_ @ X                                                   # (C,d)
    Sxx = R_ @ (X * X)                                            # (C,d)
    # E[z|x] = beta (x - mu)
    XB = torch.einsum('nd,ckd->cnk', X, beta) - torch.einsum('cd,ckd->ck', mu, beta)[:, None, :]
    rXB = XB * R_[:, :, None]
    Sxz = torch.einsum('nd,cnk->cdk', X, rXB)                     # sum r x Ez^T
    Sz = rXB.sum(1)                                               # (C,k)
    Szz = torch.einsum('cnk,cnl->ckl', rXB, XB) + S0[:, None, None] * Minv
    return dict(S0=S0, Sx=Sx, Sxx=Sxx, Sxz=Sxz, Sz=Sz, Szz=Szz), ll.sum()


def mstep(S, eps_var=1e-10, ridge=1e-6):
    S0 = S['S0'].clamp_min(1e-10)
    C, d, k = S['Sxz'].shape
    A = torch.cat([S['Sxz'], S['Sx'][:, :, None]], 2)             # (C,d,k+1)
    Bz = torch.zeros(C, k + 1, k + 1, device=A.device, dtype=A.dtype)
    Bz[:, :k, :k] = S['Szz']
    Bz[:, :k, k] = S['Sz']
    Bz[:, k, :k] = S['Sz']
    Bz[:, k, k] = S0
    # solve in double precision with a relative ridge of 1e-6 on the latent moments (numerical safeguard; the same for
    # batch EM and online EM): without it the (k+1)x(k+1) system of a component becomes singular in single precision
    dt = A.dtype
    Bz = Bz.double()
    Bz = Bz + ridge * S0.double()[:, None, None] * torch.eye(k + 1, device=A.device, dtype=torch.float64)
    A64 = A.double()
    Lt = torch.linalg.solve_ex(Bz, A64.transpose(1, 2), check_errors=False).result.transpose(1, 2)   # A Bz^{-1}, no sync
    psi = (S['Sxx'].double() - (Lt * A64).sum(2)) / S0.double()[:, None]
    psi = psi.clamp_min(eps_var)
    Lt = Lt.to(dt)
    return dict(a=torch.log(S0 / S0.sum()), mu=Lt[:, :, k].contiguous(), L=Lt[:, :, :k].contiguous(),
                e=(0.5 * torch.log(psi)).to(dt))


class OnlineEM:
    def __init__(self, P, alpha):
        self.P, self.alpha, self.t, self.S = P, alpha, 0, None

    @torch.no_grad()
    def step_batch(self, X):
        P = self.P
        Sb, _ = estep_stats(X, P['a'], P['mu'], P['L'], P['e'])
        n = X.shape[0]
        Sb = {kk: v / n for kk, v in Sb.items()}
        g = (self.t + 1.0) ** (-self.alpha)
        if self.S is None:
            self.S = Sb
        else:
            for kk in self.S:
                self.S[kk].mul_(1 - g).add_(Sb[kk], alpha=g)
        self.t += 1
        new = mstep(self.S)
        for kk in P:
            P[kk].copy_(new[kk])
