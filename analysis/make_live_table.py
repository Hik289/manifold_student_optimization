"""Appendix table: live mixture components (weight above 1e-3) at the end of training, per method and data set,
from data/units_ratio.json (written by units_ratio.py). Writes out/live_table.tex.
Run from analysis/:  python3 make_live_table.py
"""
import json
import style

U = json.load(open('results/units_ratio.json'))
GRAD = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std']


def cell(ds, m):
    v = U[ds].get(m)
    return '--' if v is None or v['live'] is None else str(v['live'])


rows = []
for i, m in enumerate(GRAD):
    bg = 'otherbg' if i % 2 == 0 else 'zebrabg'
    rows.append(f'\\rowcolor{{{bg}}} ' + style.NAME[m] + ' & ' + ' & '.join(cell(ds, m) for ds, _ in style.DATASETS) + r'\\')
rows.append(r'\rowcolor{oursbg} ' + style.NAME['ours'] + ' & ' + ' & '.join(cell(ds, 'ours') for ds, _ in style.DATASETS) + r'\\')
rows.append(r'\midrule')
for i, m in enumerate(['oem', 'em']):
    bg = 'otherbg' if i % 2 == 0 else 'zebrabg'
    rows.append(f'\\rowcolor{{{bg}}} ' + style.NAME[m] + ' & ' + ' & '.join(cell(ds, m) for ds, _ in style.DATASETS) + r'\\')
tex = r"""\begin{table}[h]
\setlength{\abovecaptionskip}{2pt}
\caption{\textbf{Live components} (weight above $10^{-3}$) of the $20$ at the end of training. --: the run diverged.}
\label{tab:live}
\centering
\small
\colortables
\setlength{\tabcolsep}{7pt}
\begin{tabular}{@{}>{\bandL}l*{5}{c}>{\bandR}c@{}}
\toprule
\rowcolor{headbg} Optimizer & """ + ' & '.join(n for _, n in style.DATASETS) + r"""\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('out/live_table.tex', 'w').write(tex)
print('wrote live_table.tex')
