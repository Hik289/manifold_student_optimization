"""Distribution of the per-image test bits per dimension of the final mixtures (MNIST and Fashion-MNIST), and the
largest standard deviation that any component assigns to rarely inked pixels. Explains why full-batch EM has a good
median but a poor mean test likelihood. Writes data/tail_<ds>.json, out/tail_macros.tex (MNIST numbers
quoted in Section 5) and out/tail_table.tex (appendix table).
Run from analysis/ (needs torch and torchvision):  python3 tail_stats.py mnist fmnist
"""
import sys, os, json, math
import numpy as np
import torch, torchvision

sys.path.insert(0, '../src')
from studentizedadam.mfa import mfa_loglik
import style

DATA = os.environ.get('STUDENTIZEDADAM_DATA', '../data')
METHODS = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'oem', 'em', 'ours']
L2, L256 = math.log(2), math.log(256)


def load(ds, train):
    T = torchvision.datasets
    D = (T.MNIST if ds == 'mnist' else T.FashionMNIST)(DATA, train=train, download=False)
    return D.data.reshape(-1, 784)


def run(ds):
    te8, tr8 = load(ds, False), load(ds, True)[:55000]
    g = torch.Generator().manual_seed(1)
    X = (te8.double() + torch.rand(te8.shape, generator=g, dtype=torch.float64)) / 256
    rare = ((tr8 > 0).double().mean(0) < 1e-3) & (tr8.max(0).values > 0)
    out = {}
    for m in METHODS:
        p = f'results/raw/params/main/{ds}/{m}.pt'
        if not os.path.exists(p):
            continue
        P = {k: v.double() for k, v in torch.load(p).items()}
        if not all(torch.isfinite(v).all() for v in P.values()):
            continue
        with torch.no_grad():
            ll = torch.cat([mfa_loglik(X[i:i + 1000], P['a'], P['mu'], P['L'], P['e']) for i in range(0, len(X), 1000)])
        b = ((-ll / 784 + L256) / L2).numpy()
        w = torch.softmax(P['a'], 0)
        alive = w > 1e-3                              # Lion leaves dead components whose sigma drifts without bound
        sd = ((P['L'][alive] ** 2).sum(2) + torch.exp(2 * P['e'][alive])).sqrt().max(0).values
        q = np.quantile(b, [0.5, 0.9, 0.99, 0.999])
        inks_rare = (te8[:, rare | (tr8.max(0).values == 0)] > 0).any(1).numpy()
        worst = np.argsort(-b)[:10]
        hist = json.load(open(f'results/raw/final/main/{ds}/{m}.json'))['hist']
        out[m] = dict(mean=float(b.mean()), median=float(q[0]), q90=float(q[1]), q99=float(q[2]), q999=float(q[3]),
                      max=float(b.max()), trim=float(np.sort(b)[:int(0.99 * len(b))].mean()),
                      rare_sd=float(sd[rare].median()) if rare.any() else None, dead=int((~alive).sum()),
                      emax=float(P['e'].max()), worst10_rare=int(inks_rare[worst].sum()),
                      frac_rare=float(inks_rare.mean()), train_final=(hist[-1]['train'] + L256) / L2)
        print(ds, m, {k: round(v, 4) if v is not None else None for k, v in out[m].items()}, flush=True)
    json.dump(out, open(f'results/tail_{ds}.json', 'w'), indent=1)
    return out


res = {ds: run(ds) for ds in (sys.argv[1:] or ['mnist'])}
mac = []
WORDS = ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
f2 = lambda x: f'{x:.3f}'
f1 = lambda x: f'{x:.1f}' if x < 100 else f'{x:.0f}'
for ds, dk in [('mnist', ''), ('fmnist', 'Fashion')]:
    if ds not in res:
        continue
    R = res[ds]
    for m, key in [('em', 'Em'), ('ours', 'Ours'), ('adam_std', 'AdamStd')]:
        if m in R:
            mac += [f"\\newcommand{{\\TailMed{dk}{key}}}{{{f2(R[m]['median'])}}}",
                    f"\\newcommand{{\\TailQ{dk}{key}}}{{{f1(R[m]['q999'])}}}",
                    f"\\newcommand{{\\TailMax{dk}{key}}}{{{f1(R[m]['max'])}}}",
                    f"\\newcommand{{\\TailRare{dk}{key}}}{{{R[m]['rare_sd']:.3f}}}",
                    f"\\newcommand{{\\TrainFinal{dk}{key}}}{{{R[m]['train_final']:.3f}}}"]
    for m, key in [('adam', 'Adam'), ('rmsprop', 'Rmsprop'), ('lion', 'Lion'), ('adam_std', 'AdamStd')]:
        if m in R:
            mac.append(f"\\newcommand{{\\Dead{dk}{key}}}{{{WORDS[R[m]['dead']] if R[m]['dead'] <= 10 else R[m]['dead']}}}")
    if 'lion' in R:
        mac.append(f"\\newcommand{{\\LionLogSigma{dk}}}{{{R['lion']['emax']:.0f}}}")
    if 'em' in R:
        mac.append(f"\\newcommand{{\\WorstRare{dk}Em}}{{{(WORDS[:10] + ['all ten'])[R['em']['worst10_rare']]}}}")
        mac.append(f"\\newcommand{{\\FracRare{dk}}}{{{100 * R['em']['frac_rare']:.1f}}}")
open('out/tail_macros.tex', 'w').write('\n'.join(mac) + '\n')
rows = []
for ds, name in [('mnist', 'MNIST'), ('fmnist', 'Fashion-MNIST')]:
    if ds not in res:
        continue
    rows.append(r'\rowcolor{groupbg}\multicolumn{9}{@{}>{\bandLR}l@{}}{\textit{\,' + name + r'}}\\')
    for m in [m for m in METHODS if m in res[ds]]:
        v = res[ds][m]
        cells = [f"{v['mean']:.3f}", f"{v['trim']:.3f}", f"{v['median']:.3f}", f"{v['q99']:.2f}",
                 f"{v['q999']:.1f}", f"{v['max']:.1f}", '--' if v['rare_sd'] is None else f"{v['rare_sd']:.3f}",
                 str(v['dead'])]
        rows.append((r'\rowcolor{oursbg} ' if m == 'ours' else '') + style.NAME[m] + ' & ' + ' & '.join(cells) + r'\\')
tex = r"""\begin{table*}[h]
\setlength{\abovecaptionskip}{2pt}
\caption{\textbf{Per-image test bits per dimension} of the mixtures after $2000$ epochs: mean (it differs from
Table~\ref{tab:main}, which reports the epoch of best validation likelihood, for the methods that overfit), mean
without the worst $1\%$ of the test images, and quantiles. Rare-pixel sd: the largest model standard deviation that a
live component (weight above $10^{-3}$) assigns to a pixel inked in fewer than $0.1\%$ of the training images, median
over these pixels. Dead: components of weight below $10^{-3}$.}
\label{tab:tail}
\centering
\small
\colortables
\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}>{\bandL}lccccccc>{\bandR}c@{}}
\toprule
\rowcolor{headbg} Optimizer & mean & trimmed mean & median & $99\%$ & $99.9\%$ & max & rare-pixel sd & dead\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open('out/tail_table.tex', 'w').write(tex)
print('\n'.join(mac))
