"""Table: predictions of Section 4 against measurements (planted sweeps, rescaled MNIST, calibration on MNIST).
Missing measurements are printed as '--', so the script runs on partial results.
Writes out/theory_numbers.tex.  Run from analysis/:  python3 make_theory_table.py
"""
import glob, json, math, os

RAW = 'results/raw'


def planted(scen):
    out = {}
    for f in glob.glob(f'{RAW}/planted/{scen}_*.json'):
        r = json.load(open(f))
        v = r['args']['value']
        for m, d in r['methods'].items():
            if d['best'] is not None:
                out.setdefault(m, {})[v] = d['best']['final']
    return out


def growth(S, m):
    if m not in S or len(S[m]) < 2:
        return None
    return S[m][max(S[m])] / S[m][min(S[m])]


def fx(x):
    if x is None:
        return '--'
    if x >= 100:
        return r'$\times' + f'{x:,.0f}'.replace(',', '{,}') + '$'
    if x >= 10:
        return r'$\times' + f'{x:.0f}' + '$'
    return r'$\times' + f'{x:.1f}' + '$'


def spread(S, m):
    if m not in S or len(S[m]) < 2:
        return None
    v = list(S[m].values())
    return max(v) / min(v) - 1


def sci(x):
    if x is None:
        return '--'
    if x == 0:
        return '$0$'
    e = math.floor(math.log10(x))
    return f'${x / 10 ** e:.0f}{{\\cdot}}10^{{{e}}}$'


U, MX, CM = planted('units'), planted('mixture'), planted('communality')


def bpd(path):
    try:
        r = json.load(open(path))
    except Exception:
        return None
    b = r.get('best') or {}
    return None if b.get('test') is None else (b['test'] + math.log(256)) / math.log(2)


rs = [bpd(f'{RAW}/final/{e}/mnist/ours.json') for e in ['main', 'units_r1', 'units_r2', 'units_r3']]
ra = [bpd(f'{RAW}/final/{e}/mnist/adam.json') for e in ['main', 'units_r1', 'units_r2', 'units_r3']]
mn = lambda v: None if any(x is None for x in v) else (max(v) - min(v)) / min(v)
cal = {}
if os.path.exists('results/calibration_mnist.json'):
    cal = json.load(open('results/calibration_mnist.json'))
cr = lambda m: '--' if m not in cal else (f"${cal[m]['ratio_act_med']:,.0f}$".replace(',', '{,}') if cal[m]['ratio_act_med'] >= 10
                                        else f"${cal[m]['ratio_act_med']:.2f}$")
pct = lambda x: '--' if x is None else f'${100 * x:.2f}\\%$'

def rng(*xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '--'
    lo, hi = fx(min(xs)), fx(max(xs))
    return lo if lo == hi else lo[:-1] + r'\text{--}' + hi[len(r'$\times'):]


ours_r = '--' if mn(rs) is None else (r'$<0.01\%$' if mn(rs) < 1e-4 else pct(mn(rs)))
rows = [
    (r'Flat in units ratio $R$ (Thm.~\ref{thm:main-separation})',
     fx(growth(U, 'ours')), r'raw ' + rng(growth(U, 'adam'), growth(U, 'rmsprop'), growth(U, 'lion'))),
    (r'Flat in $\rho$ across components (Prop.~\ref{prop:main-standardize})',
     fx(growth(MX, 'ours')), r'standardized ' + fx(growth(MX, 'adam_std'))),
    (r'Slower as $h^2\to1$ (Thm.~\ref{thm:main-px})',
     fx(growth(CM, 'ours')) + r', mixing ' + fx(growth(CM, 'ours_lf')), r'online EM ' + fx(growth(CM, 'oem'))),
    (r'MNIST flat in rescaling $r$ (Thm.~\ref{thm:e-equivariance})', ours_r, r'Adam ' + pct(mn(ra))),
    (r'Variance ratio $1$ at a fit (Lem.~\ref{lem:h-moment-match})', cr('ours'), r'Adam ' + cr('adam')),
]
body = '\n'.join((r'\rowcolor{zebrabg} ' if i % 2 else '') + ' & '.join(r) + r'\\' for i, r in enumerate(rows))
tex = r"""\begin{table}[t]
\setlength{\abovecaptionskip}{2pt}
\caption{\textbf{Predictions against measurements.} Rows 1--3: growth of the excess loss over the planted sweeps
of Figure~\ref{fig:units}, $R$ from $1$ to $10^6$, $\rho$ from $1$ to $10^4$ and $h^2$ from $0.5$ to $0.999$
(raw: Adam, RMSprop, Lion; mixing: latent mixing). Row 4: relative spread of the MNIST test bits per dimension
over $r\in\{0,1,2,3\}$. Row 5: median model-to-data variance ratio on MNIST.}
\label{tab:predictions}
\centering
\scriptsize
\colortables
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}>{\bandL}lc>{\bandR}l@{}}
\toprule
\rowcolor{headbg} Prediction & \our{} & Baselines\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('out/theory_numbers.tex', 'w').write(tex)
print(body)
