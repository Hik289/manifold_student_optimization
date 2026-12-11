"""Quick start (CPU, about a minute): fit a mixture of factor analyzers to data whose variables live on very
different scales, with Adam and with StudentizedAdam, from the same initialization and the same minibatches.

    python examples/quickstart.py
"""
import torch

from studentizedadam import MFA, StudentizedAdam

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

# ---- data: a planted 4-component, 3-factor mixture in d = 20 dimensions whose unique standard deviations
#      range over three orders of magnitude, like the background and stroke pixels of an image
d, k, C, n = 20, 3, 4, 12000
sig = 10.0 ** (3 * torch.rand(C, d) - 3)                       # 1e-3 ... 1
L = sig[:, :, None] * torch.randn(C, d, k)
mu = 4 * torch.randn(C, d)
lab = torch.randint(C, (n,))
X = mu[lab] + torch.einsum('ndk,nk->nd', L[lab], torch.randn(n, k)) + sig[lab] * torch.randn(n, d)
Xtr, Xte = X[:10000], X[10000:]

init = MFA(d, C, k).init_kmeans(Xtr, n_init=10)


def fit(make_opt, steps=2000, bs=256):
    model = MFA(d, C, k)
    model.load_state_dict(init.state_dict())
    opt = make_opt(model)
    g = torch.Generator().manual_seed(1)
    for t in range(steps):
        xb = Xtr[torch.randint(len(Xtr), (bs,), generator=g)]
        loss = -model.log_prob(xb).mean() / d
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return -model.log_prob(Xte).mean().item() / d, model


nll_adam, _ = fit(lambda m: torch.optim.Adam(m.parameters(), lr=3e-3))
nll_ours, model = fit(lambda m: StudentizedAdam(m, lr=1e-2))
with torch.no_grad():
    best = -torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(torch.ones(C)),
        torch.distributions.MultivariateNormal(mu, L @ L.transpose(1, 2) + torch.diag_embed(sig ** 2))
    ).log_prob(Xte).mean().item() / d
print(f'test NLL per dimension  planted model {best:8.4f}')
print(f'                        Adam          {nll_adam:8.4f}')
print(f'                        StudentizedAdam {nll_ours:6.4f}')
print('fitted unique standard deviations span', f'{model.unique_std().min():.1e} ... {model.unique_std().max():.1e}')
