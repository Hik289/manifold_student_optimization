"""Time of one training step of the MFA used in the experiments (C=20, k=32, d=784, batch 256), per optimizer, on
the local CPU. For a gradient method a step is forward, backward and update, and the update is the optimizer alone.
For EM a step is the E-step on one minibatch and the update is the M-step, run once per epoch; online EM runs both
after every minibatch, and its update is the averaging of the statistics and the M-step.
Writes results/cost.json; with method names as arguments, only those are timed and merged into the existing file.
Run from analysis/:  python3 cost_bench.py [method ...]"""
import os, sys, time, json, math
import torch
sys.path.insert(0, '../src')
from adaunit.mfa import mfa_loglik
from adaunit.optim import make_optimizer
from adaunit.em import OnlineEM, estep_stats, mstep
torch.manual_seed(0); torch.set_num_threads(4)
C, k, d, n = 20, 32, 784, 256
X = torch.rand(4096, d)
ALL = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'ours', 'ours_tau', 'ours_lf', 'oem', 'em']
todo = sys.argv[1:] or ALL
out = json.load(open('results/cost.json')) if sys.argv[1:] and os.path.exists('results/cost.json') else {}
med = lambda ts: 1e3 * sorted(ts)[len(ts) // 2]
for m in todo:
    P = dict(a=torch.zeros(C), mu=torch.rand(C, d), L=0.01 * torch.randn(C, d, k), e=torch.full((C, d), math.log(0.2)))
    if m in ('oem', 'em'):
        opt = OnlineEM(P, 0.85)
        ts, to = [], []
        for it in range(25):
            xb = X[torch.randint(4096, (n,))]
            t0 = time.perf_counter()
            Sb, _ = estep_stats(xb, P['a'], P['mu'], P['L'], P['e'])
            t1 = time.perf_counter()
            if m == 'oem':                                  # the update of online EM: averaging and M-step
                Sb = {kk: v / n for kk, v in Sb.items()}
                g = (opt.t + 1.0) ** (-opt.alpha)
                if opt.S is None:
                    opt.S = Sb
                else:
                    for kk in opt.S:
                        opt.S[kk].mul_(1 - g).add_(Sb[kk], alpha=g)
                opt.t += 1
                new = mstep(opt.S)
                for kk in P:
                    P[kk].copy_(new[kk])
            else:                                           # the update of EM: one M-step (once per epoch)
                new = mstep(Sb)
            t2 = time.perf_counter()
            if it >= 5:
                ts.append(t2 - t0 if m == 'oem' else t1 - t0); to.append(t2 - t1)
        out[m] = dict(step_ms=med(ts), opt_ms=med(to))
        print(m, f"step {out[m]['step_ms']:.1f} ms, update {out[m]['opt_ms']:.2f} ms", flush=True)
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
    out[m] = dict(step_ms=med(ts), opt_ms=med(to))
    print(m, f"step {out[m]['step_ms']:.1f} ms, optimizer {out[m]['opt_ms']:.2f} ms", flush=True)
json.dump(out, open('results/cost.json', 'w'), indent=1)
