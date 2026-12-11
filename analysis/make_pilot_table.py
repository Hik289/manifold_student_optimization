"""Appendix table of the pilot runs (100 epochs, C=20): test bits per dimension at the best validation epoch with
k=8 and k=32 factors on MNIST and Fashion-MNIST, each method at the step size used in the final runs.
Reads results/raw/pilot1 (k=8, no floor) and results/raw/pilot2 (k=32; MNIST with and without the floor).
Writes out/pilot_table.tex.  Run from analysis/:  python3 make_pilot_table.py
"""
import json, math, os
from style import NAME

LOG2, LOG256 = math.log(2.0), math.log(256.0)
LR = json.load(open('../experiments/lr_final.json'))
METHODS = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'oem', 'em', 'ours', 'ours_lf']
COLS = [('pilot1/mnist_raw', 'MNIST', 8), ('pilot2/mnist_C20k32', 'MNIST', 32),
        ('pilot1/fmnist_raw', 'Fashion', 8), ('pilot2/fmnist_C20k32', 'Fashion', 32)]


def lr_str(lr):
    return f'{lr:g}' if lr else '0'


def get(d, m):
    """test bpd at the best validation epoch; for k=32 MNIST prefer the unfloored run, as for k=8."""
    for name in [f'{m}_lr{lr_str(LR[m])}', f'{m}_fix_lr{lr_str(LR[m])}', f'{m}_floor_lr{lr_str(LR[m])}']:
        p = f'results/raw/{d}/{name}.json'
        if os.path.exists(p):
            r = json.load(open(p))
            b = r['best']
            if b.get('test') is None or not math.isfinite(b['test']):
                return 'div', r['status']
            return (b['test'] + LOG256) / LOG2, r['status'] + ('|floor' if 'floor' in name or 'fix' in name else '')
    return None, None


rows = []
best = {}
vals = {(m, j): get(d, m) for m in METHODS for j, (d, _, _) in enumerate(COLS)}
for j in range(len(COLS)):
    xs = [v[0] for (m, jj), v in vals.items() if jj == j and isinstance(v[0], float)]
    best[j] = min(xs) if xs else None
for i, m in enumerate(METHODS):
    cells = []
    for j in range(len(COLS)):
        v, st = vals[(m, j)]
        if v is None:
            cells.append('--')
        elif v == 'div':
            cells.append('\\textit{div.}')
        else:
            c = f'{v:.3f}'
            if best[j] is not None and abs(v - best[j]) < 5e-4:
                c = f'\\textbf{{{c}}}'
            if st.startswith('diverged'):
                c += '$^\\ddagger$'
            if st.endswith('|floor'):
                c += '$^\\ast$'
            cells.append(c)
    bg = 'oursbg' if m.startswith('ours') else ('zebrabg' if i % 2 else 'otherbg')
    rows.append(f'\\rowcolor{{{bg}}} {NAME[m]} & ' + ' & '.join(cells) + '\\\\')

tex = r"""\begin{table}[h]
\centering
\caption{\textbf{Pilot runs} ($100$ epochs, $C=20$): test bits per dimension at the best validation epoch with
$k=8$ and $k=32$ factors, every method at the step size of the final runs. $^\ast$: run with the variance floor
(the other pilot runs have none); $^\ddagger$: diverged later. The gaps between the methods grow with $k$.}
\label{tab:pilot}
\small
\colortables
\setlength{\tabcolsep}{8pt}
\begin{tabular}{@{}>{\bandL}lccc>{\bandR}c@{}}
\toprule
\rowcolor{headbg} & \multicolumn{2}{c}{MNIST} & \multicolumn{2}{c}{Fashion-MNIST}\\
\rowcolor{headbg} Optimizer & $k=8$ & $k=32$ & $k=8$ & $k=32$\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('out/pilot_table.tex', 'w').write(tex)
for r in rows:
    print(r)
