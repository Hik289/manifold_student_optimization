"""Appendix cost table: wall-clock time per epoch of the final MNIST runs (shared GPUs, evaluation included) and a CPU
measurement of one training step in isolation (results/cost.json from cost_bench.py).
Writes out/cost_table.tex.  Run from analysis/:  python3 make_cost_table.py
"""
import json, os
from style import NAME

RAW = 'results/raw/final/main/mnist'
METHODS = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'oem', 'em', 'ours', 'ours_tau', 'ours_lf']
bench = json.load(open('results/cost.json')) if os.path.exists('results/cost.json') else {}
rows = []
for i, m in enumerate(METHODS):
    p = f'{RAW}/{m}.json'
    if not os.path.exists(p):
        p = f'results/raw/final/ablation/mnist/{m}.json'
    gpu = '--'
    if os.path.exists(p):
        r = json.load(open(p))
        h = [x for x in r['hist'] if x.get('time') is not None]
        if h:
            ep = h[-1]['ep']
            gpu = f"{h[-1]['time'] / ep:.1f}"
    b = bench.get(m)
    step = f"{b['step_ms']:.0f}" if b else '--'
    opt = f"{b['opt_ms']:.1f}" if b and b.get('opt_ms') is not None else '--'
    name = NAME.get(m, m) if m != 'ours_tau' else r'\our{}, partial units $\tau$'
    bg = 'oursbg' if m == 'ours' else ('oursvarbg' if m.startswith('ours') else ('zebrabg' if i % 2 else 'otherbg'))
    rows.append(f'\\rowcolor{{{bg}}} {name} & {gpu} & {step} & {opt}\\\\')
tex = r"""\begin{table}[h]
\centering
\caption{\textbf{Cost} on MNIST: seconds per epoch of the final runs on a shared GPU, and milliseconds per training
step and per optimizer update on four CPU threads. --: the method has no such step.}
\label{tab:cost}
\small
\colortables
\setlength{\tabcolsep}{9pt}
\begin{tabular}{@{}>{\bandL}lcc>{\bandR}c@{}}
\toprule
\rowcolor{headbg} Optimizer & GPU s/epoch & CPU ms/step & CPU ms/update\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('out/cost_table.tex', 'w').write(tex)
print('\n'.join(rows))
