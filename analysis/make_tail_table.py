"""Appendix table of per-image test likelihoods, formatted from data/tail_<ds>.json (written by tail_stats.py).
Writes out/tail_table.tex.  Run from analysis/:  python3 make_tail_table.py
"""
import json, os
import style

METHODS = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'em', 'ours']


def sig2(x):
    """Two significant digits, plain notation (no exponent, no leading zeros)."""
    v = float(f'{x:.2g}')
    return f'{v:.0f}' if v >= 10 else f'{v:.1f}'


rows = []
for ds, name in [('mnist', 'MNIST'), ('fmnist', 'Fashion-MNIST')]:
    p = f'results/tail_{ds}.json'
    if not os.path.exists(p):
        continue
    R = json.load(open(p))
    rows.append(r'\rowcolor{groupbg}\multicolumn{7}{@{}>{\bandLR}l@{}}{\textit{\,' + name + r'}}\\')
    k = 0
    for m in [m for m in METHODS if m in R]:
        v = R[m]
        cells = [f"{v['mean']:.2f}", f"{v['median']:.2f}", f"{v['q99']:.1f}", (f"{v['q999']:.1f}" if v['q999'] < 100 else f"{v['q999']:.0f}"),
                 f"{v['max']:.0f}", '--' if v['rare_sd'] is None else sig2(1e3 * v['rare_sd'])]
        bg = 'oursbg' if m == 'ours' else ('otherbg' if k % 2 == 0 else 'zebrabg')
        k += 1
        rows.append(f'\\rowcolor{{{bg}}} ' + style.NAME[m] + ' & ' + ' & '.join(cells) + r'\\')
tex = r"""\begin{table}[h]
\setlength{\abovecaptionskip}{2pt}
\caption{\textbf{Per-image test bits per dimension} at the end of training: mean, median, quantiles and maximum
over the test images, and the rare-pixel standard deviation in units of $10^{-3}$ (Appendix~\ref{app:res-tail}).}
\label{tab:tail}
\centering
\small
\colortables
\setlength{\tabcolsep}{7pt}
\begin{tabular}{@{}>{\bandL}lccccc>{\bandR}c@{}}
\toprule
\rowcolor{headbg} Optimizer & mean & median & $99\%$ & $99.9\%$ & max & rare-pixel s.d.\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('out/tail_table.tex', 'w').write(tex)
print('wrote tail_table.tex')
