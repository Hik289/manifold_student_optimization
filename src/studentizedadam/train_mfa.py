"""Train a mixture of factor analyzers on dequantized images with one optimizer and log the curves to JSON.

    python -m studentizedadam.train_mfa --data mnist --method ours --lr 0.01 --C 20 --k 32 --epochs 2000 \
        --eval_every 20 --bs 256 --sig_min 0.0011277 --out runs/final/main/mnist/ours.json

Writes <out>.json (arguments, validation/test/train curves in nats per dimension, best epoch) and <out>.pt (the
fitted parameters), and <out>_best.pt (the parameters at the epoch with the best validation likelihood). Methods: see
studentizedadam.optim.OPTIMIZERS, plus 'em' (full-batch EM) and 'oem' (online EM, --lr is the exponent alpha of the
step sizes (t+1)^-alpha). --init kmeans (default) is the start of the main experiments; --init ppca starts every
component from the probabilistic PCA of its k-means cluster. --scale_range r multiplies pixel i by 10^{u_i},
u_i ~ U[-r, r]; the start, the floor and the reported likelihood are carried to the new units.
"""
import argparse, json, math, os, time
import torch
from .mfa import mfa_loglik
from .optim import make_optimizer
from .em import OnlineEM, estep_stats, mstep
from . import data as D

p = argparse.ArgumentParser()
p.add_argument('--data', default='mnist')
p.add_argument('--C', type=int, default=20)
p.add_argument('--k', type=int, default=8)
p.add_argument('--method', default='ours')
p.add_argument('--lr', type=float, default=3e-3)          # for online EM: the exponent alpha
p.add_argument('--epochs', type=int, default=2000)
p.add_argument('--bs', type=int, default=256)
p.add_argument('--eval_every', type=int, default=20)
p.add_argument('--n_train', type=int, default=0)          # 0 = all
p.add_argument('--out', required=True)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--device', default='cuda')
p.add_argument('--scale_range', type=float, default=0.0)  # optional rescaling of pixels by 10^U(-r,r) (units sweep)
p.add_argument('--space', default='raw')                  # raw: dequantized pixels in [0,1]; logit: MAF-style logit space
p.add_argument('--lam', type=float, default=1e-6)         # logit offset lambda
p.add_argument('--sig_min', type=float, default=0.0)      # floor on unique standard deviations (all methods)
p.add_argument('--graph', type=int, default=0)            # capture the training step in a CUDA graph
p.add_argument('--init', default='kmeans')                # kmeans: shared sd, small random loadings; ppca: PPCA per cluster
args = p.parse_args()
torch.set_num_threads(args.threads)
dev = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
torch.manual_seed(0)

Xtr8, Xva8, Xte8 = D.load(args.data)
if args.n_train:
    Xtr8 = Xtr8[:args.n_train]
Xtr8, Xva8, Xte8 = Xtr8.to(dev), Xva8.to(dev), Xte8.to(dev)
N, d = Xtr8.shape
LOG256 = math.log(256.0)
g = torch.Generator().manual_seed(1)
Xva = D.dequantize(Xva8.cpu(), g).to(dev)
Xte = D.dequantize(Xte8.cpu(), g).to(dev)
Xsub = D.dequantize(Xtr8[:10000].cpu(), g).to(dev)          # fixed subset for the training NLL
# optional heterogeneous units: x -> s * x with log10 s ~ U(-r, r) (log-Jacobian added back to the NLL)
if args.scale_range > 0:
    gs = torch.Generator().manual_seed(2)
    unit = (10.0 ** ((2 * torch.rand(d, generator=gs) - 1) * args.scale_range)).to(dev)
else:
    unit = torch.ones(d, device=dev)
logjac = torch.log(unit).sum().item()


def transform(x):
    """Map dequantized pixels to modelling space; returns (y, log|dy/dx| summed over pixels)."""
    if args.space == 'logit':
        q = args.lam + (1 - 2 * args.lam) * x
        y = torch.log(q) - torch.log1p(-q)
        ld = (math.log(1 - 2 * args.lam) - torch.log(q) - torch.log1p(-q)).sum(1)
    else:
        y, ld = x, torch.zeros(x.shape[0], device=x.device)
    return y * unit, ld + logjac


Xva, ldva = transform(Xva)
Xte, ldte = transform(Xte)
Xsub, ldsub = transform(Xsub)


def init_params(C, k):
    """k-means++ seeding and 10 Lloyd steps on 10000 training images, computed in the original pixel units and then
    mapped to the modelling units (so that the start commutes with --scale_range; identical to the earlier code when
    --scale_range 0).
    kmeans: every component gets the standard deviations of the data and small random loadings.
    ppca:   every component gets the probabilistic PCA of its k-means cluster (Tipping and Bishop, 1999): the top-k
            principal directions scaled by sqrt(eigenvalue - noise), the residual variance of every pixel as its
            uniqueness (floored), and the cluster fraction as its weight."""
    gi = torch.Generator().manual_seed(3)
    Z = Xsub / unit
    idx = [int(torch.randint(Z.shape[0], (1,), generator=gi))]
    d2 = ((Z - Z[idx[0]]) ** 2).sum(1)
    for _ in range(C - 1):
        pr = (d2 / d2.sum()).cpu()
        j = int(torch.multinomial(pr, 1, generator=gi))
        idx.append(j)
        d2 = torch.minimum(d2, ((Z - Z[j]) ** 2).sum(1))
    mu = Z[idx].clone()
    for _ in range(10):
        lab = torch.cdist(Z, mu).argmin(1)
        for c in range(C):
            m = lab == c
            if m.any():
                mu[c] = Z[m].mean(0)
    sd = Z.std(0).clamp_min(max(1e-3, args.sig_min))
    L = torch.randn(C, d, k, generator=gi).to(dev) * 0.1 * sd[None, :, None] / math.sqrt(k)
    e = torch.log(sd)[None, :].repeat(C, 1)
    a = torch.zeros(C, device=dev)
    if args.init in ('ppca', 'ppca_wide'):
        lab = torch.cdist(Z, mu).argmin(1)
        for c in range(C):
            Zc = Z[lab == c]
            nc = Zc.shape[0]
            if nc > k + 1:
                R = Zc - mu[c]
                _, S_, Vh = torch.linalg.svd(R, full_matrices=False)
                var = S_ ** 2 / nc
                noise = var[k:].sum() / (d - k)
                L[c] = Vh[:k].T * torch.sqrt((var[:k] - noise).clamp_min(0))[None, :]
                resid = R.var(0, unbiased=False) - (L[c] ** 2).sum(1)
                if args.init == 'ppca':
                    e[c] = 0.5 * torch.log(resid.clamp_min(max(1e-3, args.sig_min) ** 2))
                # ppca_wide keeps e[c] = log of the pooled standard deviations (zero-communality start of the uniquenesses)
            a[c] = math.log(max(nc, 1) / Z.shape[0])
    elif args.init != 'kmeans':
        raise ValueError(args.init)
    return dict(a=a, mu=mu * unit, L=L * unit[None, :, None], e=e + torch.log(unit)[None, :])


P = init_params(args.C, args.k)
for v in P.values():
    v.requires_grad_(args.method not in ('em', 'oem'))


@torch.no_grad()
def nll(X, ld, bs=None):
    bs = bs or (500 if d <= 1024 else 200)
    tot = 0.0
    for i in range(0, X.shape[0], bs):
        tot += -(mfa_loglik(X[i:i + bs], P['a'], P['mu'], P['L'], P['e']) + ld[i:i + bs]).sum().item()
    return tot / X.shape[0] / d    # nats per dimension of the dequantized pixels in [0,1]


# floor on the unique standard deviations, in the units of each pixel (so the floor commutes with --scale_range)
loge_min = (math.log(args.sig_min) + torch.log(unit))[None, :] if args.sig_min > 0 else None


def floor_():
    if loge_min is not None:
        with torch.no_grad():
            torch.maximum(P['e'], loge_min, out=P['e'])


if args.method == 'oem':
    opt = OnlineEM(P, args.lr)
elif args.method != 'em':
    use_graph = bool(args.graph) and dev.type == 'cuda'
    opt = make_optimizer(args.method, P, args.lr, data_units=Xsub.std(0).clamp_min(1e-6), graph=use_graph)

hist, best = [], dict(val=float('inf'))
best_params = None
graph, nsteps = None, 0
side = torch.cuda.Stream() if dev.type == 'cuda' else None
if args.method in ('em', 'oem'):
    use_graph = False
t0 = time.time(); status = 'ok'
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(N, device=dev)
    if args.method == 'em':
        with torch.no_grad():
            S = None
            ch = 1000 if d <= 1024 else 300
            for i in range(0, N, ch):
                Xb = transform(D.dequantize(Xtr8[perm[i:i + ch]]))[0]
                Sb, _ = estep_stats(Xb, P['a'], P['mu'], P['L'], P['e'])
                S = Sb if S is None else {kk: S[kk] + Sb[kk] for kk in S}
            new = mstep(S)
            for kk in P:
                P[kk].copy_(new[kk])
            floor_()
    else:
        for i in range(0, N - args.bs + 1, args.bs):
            Xb = transform(D.dequantize(Xtr8[perm[i:i + args.bs]]))[0]
            if args.method == 'oem':
                opt.step_batch(Xb)
                floor_()
                continue
            if graph is not None:
                static_x.copy_(Xb)
                graph.replay()
                continue
            if use_graph:                      # 3 eager warm-up steps on a side stream, then capture one step
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    loss = -mfa_loglik(Xb, P['a'], P['mu'], P['L'], P['e']).mean() / d
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    floor_()
                torch.cuda.current_stream().wait_stream(side)
            else:
                loss = -mfa_loglik(Xb, P['a'], P['mu'], P['L'], P['e']).mean() / d
                opt.zero_grad()
                loss.backward()
                opt.step()
                floor_()
            nsteps += 1
            if use_graph and nsteps == 3:
                torch.cuda.synchronize()
                static_x = torch.empty_like(Xb)
                static_x.copy_(Xb)
                opt.zero_grad()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gl = -mfa_loglik(static_x, P['a'], P['mu'], P['L'], P['e']).mean() / d
                    gl.backward()
                    opt.step()
                    floor_()
    if ep % args.eval_every == 0 or ep == args.epochs or ep <= 5 and args.eval_every > 5 and ep in (1, 5):
        va, te, trn = nll(Xva, ldva), nll(Xte, ldte), nll(Xsub, ldsub)
        if not all(math.isfinite(x) for x in (va, te, trn)):
            status = f'diverged@{ep}'
            hist.append(dict(ep=ep, train=None, val=None, test=None, time=time.time() - t0))
            break
        hist.append(dict(ep=ep, train=trn, val=va, test=te, time=time.time() - t0))
        if va < best['val']:
            best = dict(val=va, test=te, train=trn, ep=ep)
            best_params = {kk: v.detach().cpu().clone() for kk, v in P.items()}
        print(f"ep {ep} train {trn:.4f} val {va:.4f} test {te:.4f} ({time.time()-t0:.0f}s)", flush=True)
bpd = lambda v: (v + LOG256) / math.log(2) if v is not None else None
res = dict(args=vars(args), status=status, hist=hist, best=best,
           final=hist[-1] if hist else None,
           best_bpd=bpd(best.get('test')), time=time.time() - t0)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(res, open(args.out, 'w'))
torch.save({kk: v.detach().cpu() for kk, v in P.items()}, args.out.replace('.json', '.pt'))
if best_params is not None:                                  # parameters at the reported (best validation) epoch
    torch.save(best_params, args.out.replace('.json', '_best.pt'))
print('done', status, best)
