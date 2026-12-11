"""Appendix text and table for the logit-space runs on MNIST (final/logit/mnist/{ours,adam,adam_std}.json).
Writes out/logit_text.tex. The sentence that compares the methods is generated from the numbers with
the 3% criterion of the paper. Run from analysis/:  python3 make_logit_text.py
"""
import json, math

RAW = 'results/raw/final'
M = [('adam', 'Adam'), ('adam_std', 'Adam, standardized data'), ('ours', r'\our{}')]


def bpd(path):
    try:
        r = json.load(open(path))
    except Exception:
        return None, None
    b = r.get('best') or {}
    if b.get('test') is None:
        return None, r.get('status')
    return (b['test'] + math.log(256)) / math.log(2), r.get('status')


rows, vals = [], {}
for m, name in M:
    v, st = bpd(f'{RAW}/logit/mnist/{m}.json')
    raw, _ = bpd(f'{RAW}/main/mnist/{m}.json')
    vals[m] = v
    dag = r'$^\ddagger$' if st and str(st).startswith('diverged') else ''
    cell = lambda x: '--' if x is None else f'{x:.3f}'
    rows.append((r'\rowcolor{oursbg} ' if m == 'ours' else '') + f'{name} & {cell(raw)} & {cell(v)}{dag}' + r'\\')

intro = r"""Masked autoregressive flows and other density models are often trained in the logit space of
\citet{papamakarios2017masked}, $y=\operatorname{logit}(\lambda+(1-2\lambda)x)$ with $\lambda=10^{-6}$, which stretches
the pixels near $0$ and $1$. A background pixel whose dequantization noise has standard deviation $1.1\cdot10^{-3}$ in
$[0,1]$ then varies over several units of $y$, so the unique standard deviations of the background and the stroke
pixels become comparable, and the units effect of Section~\ref{sec:theory-steps} is much weaker. We fit the same
mixture in this space with \our{}, Adam and Adam on standardized data, at the step sizes of
Table~\ref{tab:exp-lr}, and report bits per dimension of the original pixels (the log-Jacobian of the transform is
added back). No floor is needed in this space, where the dequantization noise of a background pixel spans several
units."""
if all(vals[m] is not None for m, _ in M):
    o, a, s = vals['ours'], vals['adam'], vals['adam_std']
    best_base = min(a, s)
    gain = 100 * (best_base - o) / best_base
    raws = {m: bpd(f'{RAW}/main/mnist/{m}.json')[0] for m, _ in M}
    graw = None if None in raws.values() else 100 * (min(raws['adam'], raws['adam_std']) - raws['ours']) / min(
        raws['adam'], raws['adam_std'])
    if gain > 3:
        rel = '' if graw is None else (f", against {graw:.1f}\\% on raw pixels")
        cmp = (f"In logit space \\our{{}} is still the best method, {gain:.1f}\\% below the better baseline{rel}.")
    elif gain >= -3:
        cmp = (f"In logit space the three methods are within $3\\%$ of each other (\\our{{}} {o:.3f}, Adam {a:.3f}, Adam "
               f"on standardized data {s:.3f} bits per dimension), a tie by our criterion: the gain of \\our{{}} on raw "
               f"pixels comes from the units that the dequantized background creates.")
    else:
        cmp = (f"In logit space \\our{{}} is {-gain:.1f}\\% worse than the better baseline: without the units "
               f"spread of the dequantized background, its frame has no advantage on these data.")
else:
    cmp = 'The logit-space runs are not finished.'
tab = r"""\begin{table}[h]
\centering
\caption{\textbf{Raw pixels against logit space} on MNIST: test bits per dimension of the original pixels after
$2000$ epochs.}
\label{tab:logit}
\small
\colortables
\setlength{\tabcolsep}{9pt}
\begin{tabular}{@{}>{\bandL}lc>{\bandR}c@{}}
\toprule
\rowcolor{headbg} Optimizer & raw pixels & logit space\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('out/logit_text.tex', 'w').write(intro + '\n' + cmp + '\n\n' + tab)
print(cmp)
