"""Time of one training step (forward, backward, optimizer) of the MFA used in the experiments (C=20, k=32, d=784,
batch 256), per optimizer, on the local CPU. Writes data/cost.json.  Run from analysis/:  python3 cost_bench.py"""
import sys, time, json, math
import torch
sys.path.insert(0, '../src')
from studentizedadam.mfa import mfa_loglik
from studentizedadam.optim import make_optimizer
from studentizedadam.em import OnlineEM
torch.manual_seed(0); torch.set_num_threads(4)
C, k, d, n = 20, 32, 784, 256
X = torch.rand(4096, d)
out = {}
for m in ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'ours', 'ours_tau', 'ours_lf', 'oem']:
    P = dict(a=torch.zeros(C), mu=torch.rand(C, d), L=0.01 * torch.randn(C, d, k), e=torch.full((C, d), math.log(0.2)))
    if m == 'oem':
        opt = OnlineEM(P, 0.85)
        ts = []
        for it in range(25):
            xb = X[torch.randint(4096, (n,))]
            t0 = time.perf_counter(); opt.step_batch(xb); t2 = time.perf_counter()
            if it >= 5:
                ts.append(t2 - t0)
        out[m] = dict(step_ms=1e3 * sorted(ts)[len(ts) // 2], opt_ms=None)
        print(m, f"step {out[m]['step_ms']:.1f} ms", flush=True)
        continue
    for v in P.values(): v.requires_grad_(True)
    opt = make_optimizer(m, P, 1e-3, data_units=X.std(0))
    ts, to = [], []
    for it in range(25):
        xb = X[torch.randint(4096, (n,))]
        t0 = time.perf_counter()
        loss = -mfa_loglik(xb, P['a'], P['mu'], P['L'], P['e']).mean() / d
        opt.zero_grad(); loss.backward()
        t1 = time.perf_counter()
        opt.step()
        t2 = time.perf_counter()
        if it >= 5:
            ts.append(t2 - t0); to.append(t2 - t1)
    out[m] = dict(step_ms=1e3 * sorted(ts)[len(ts) // 2], opt_ms=1e3 * sorted(to)[len(to) // 2])
    print(m, f"step {out[m]['step_ms']:.1f} ms, optimizer {out[m]['opt_ms']:.2f} ms", flush=True)
json.dump(out, open('results/cost.json', 'w'), indent=1)
