"""Appendix table: excess test NLL per dimension of every method on the three planted sweeps (best step size of
each method). Writes out/planted_table.tex.  Run from analysis/:  python3 make_planted_table.py
"""
import glob, json, math
import style

RAW = 'results/raw/planted'
ROWS = ['sgdm', 'lion', 'rmsprop', 'adam', 'adam_std', 'oem', 'ours_unique', 'ours_row', 'ours_tau', 'ours_lf', 'ours']
SWEEPS = [('units', r'Units ratio $R$ of one factor analyzer'),
          ('mixture', r'Units ratio $\rho$ between two components'),
          ('communality', r'Common communality $h^2$ at $R=1$')]


def load(scen):
    out = {}
    for f in glob.glob(f'{RAW}/{scen}_*.json'):
        r = json.load(open(f))
        v = r['args']['value']
        for m, d in r['methods'].items():
            out.setdefault(m, {})[v] = None if d['best'] is None else d['best']['final']
    return out


def sci(x):
    e = math.floor(math.log10(x))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f'{m:.1f}{{\\cdot}}10^{{{e}}}'


def head(scen, v):
    if scen == 'communality':
        return f'${v:g}$'
    e = round(math.log10(v))
    return '$1$' if e == 0 else ('$10$' if e == 1 else f'$10^{{{e}}}$')


lines = []
for scen, title in SWEEPS:
    V = load(scen)
    vals = sorted({v for m in V for v in V[m]})
    if not vals:
        continue
    best = {v: min(V[m][v] for m in ROWS if m in V and V[m].get(v) is not None) for v in vals}
    lines.append(r'\midrule' if lines else '')
    lines.append(r'\rowcolor{headbg} \textit{' + title + '} & ' +
                 ' & '.join(head(scen, v) for v in vals) + ' ' * 0 +
                 ''.join(' &' for _ in range(7 - len(vals))) + r'\\')
    lines.append(r'\midrule')
    k = 0
    for m in ROWS:
        if m not in V:
            continue
        cells = []
        for v in vals:
            y = V[m].get(v)
            if y is None:
                cells.append('div.')
            else:
                c = '$' + sci(y) + '$'
                cells.append(r'$\mathbf{' + sci(y) + '}$' if y == best[v] else c)
        cells += [''] * (7 - len(vals))
        name = style.NAME[m]
        if m == 'ours':
            bg = 'oursbg'
        elif m.startswith('ours_'):
            bg = 'oursvarbg'
        else:
            bg = 'otherbg' if k % 2 == 0 else 'zebrabg'
            k += 1
        row = f'\\rowcolor{{{bg}}} ' + name + ' & ' + ' & '.join(cells) + r'\\'
        lines.append(row)
body = '\n'.join(l for l in lines if l)
tex = r"""\begin{table*}[h]
\setlength{\abovecaptionskip}{2pt}
\caption{\textbf{Planted problems}: excess test negative log-likelihood per dimension after $3000$ steps, at the
best step size of every method; lowest per column in bold.}
\label{tab:planted}
\centering
\footnotesize
\colortables
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}>{\bandL}l*{6}{c}>{\bandR}c@{}}
\toprule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open('out/planted_table.tex', 'w').write(tex)
print(tex[:1500])
