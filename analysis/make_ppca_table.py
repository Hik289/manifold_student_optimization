"""Appendix table and macros: the PPCA start (results/raw/v2_ppca/main), protocol of Table 2 otherwise.

Rows: the gradient methods and StudentizedAdam, the reduction of StudentizedAdam against the best of them, the EM-type
methods, and the number of live components (weight above 1e-3 at the end of training) of StudentizedAdam and EM.
Entries: test bits per dimension at the best validation epoch. Writes out/ppca_rows.tex and
out/ppca_macros.tex. Missing runs are shown as '--', so the script runs on partial results.
Run from analysis/:  python3 make_ppca_table.py
"""
import json, math, os
import runlog
import numpy as np

QQ = '\\textbf{??}'                                       # placeholder for runs that are not finished
from style import NAME, DATASETS

LOG2, LOG256 = math.log(2.0), math.log(256.0)
RAW = 'results/raw/v2_ppca/main'
PAR = 'results/raw/params/v2_ppca/main'
GRAD = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std']
EMT = ['oem', 'em']
KEY = {'mnist': 'Mnist', 'fmnist': 'Fmnist', 'kmnist': 'Kmnist', 'usps': 'Usps', 'cifar10g': 'CifarG',
       'svhng': 'SvhnG'}


def load(root, ds, m):
    p = f'{root}/{ds}/{m}.json'
    if not os.path.exists(p):
        return None
    run = runlog.read(p)                     # divergence: first non-finite evaluation or one above the floor bound
    return dict(bpd=runlog.bpd(run['best']['test']) if run['best'] else None, div=runlog.diverged(run))


def live(ds, m):
    p = f'{PAR}/{ds}/{m}.pt'
    if not os.path.exists(p):
        return None
    from ptload import load as ptl
    P = ptl(p)
    a = np.asarray(P['a'], np.float64)
    if not np.all(np.isfinite(a)):
        return None
    pi = np.exp(a - a.max())
    pi /= pi.sum()
    return int((pi > 1e-3).sum())


def fmt(v, bold=False):
    if v is None:
        return '--'
    if v['bpd'] is None:
        return '\\textit{diverged}'
    s = f"{v['bpd']:.3f}"
    s = f'\\textbf{{{s}}}' if bold else s
    return s + ('$^{\\ddagger}$' if v['div'] else '')


def main():
    R = {(ds, m): load(RAW, ds, m) for ds, _ in DATASETS for m in GRAD + ['ours'] + EMT}
    K = {(ds, m): load('results/raw/final/main', ds, m) for ds, _ in DATASETS for m in ['ours', 'em']}
    rows, mac = [], []
    best_grad = {}
    for ds, _ in DATASETS:
        vals = [R[ds, m]['bpd'] for m in GRAD + ['ours'] if R[ds, m] and R[ds, m]['bpd'] is not None]
        best_grad[ds] = min(vals) if vals else None
    for i, m in enumerate(GRAD + ['ours']):
        bg = 'oursbg' if m == 'ours' else ('otherbg' if i % 2 == 0 else 'zebrabg')
        cells = [fmt(R[ds, m], R[ds, m] is not None and R[ds, m]['bpd'] is not None and best_grad[ds] is not None
                     and abs(R[ds, m]['bpd'] - best_grad[ds]) < 5e-4) for ds, _ in DATASETS]
        rows.append(f'\\rowcolor{{{bg}}} {NAME[m]} & ' + ' & '.join(cells) + '\\\\')
    red = []
    for ds, _ in DATASETS:
        o = R[ds, 'ours']
        b = [R[ds, m]['bpd'] for m in GRAD if R[ds, m] and R[ds, m]['bpd'] is not None]
        if o and o['bpd'] is not None and b:
            g = 100 * (min(b) - o['bpd']) / min(b)
            red.append(f'\\gainval{{{g:+.1f}\\%}}' if g > 0 else f'{{\\color{{gray}}$-${-g:.1f}\\%}}')
            mac.append(f'\\newcommand{{\\PpcaGainGrad{KEY[ds]}}}{{{g:.1f}}}')
        else:
            red.append('--')
            mac.append(f'\\newcommand{{\\PpcaGainGrad{KEY[ds]}}}{{\\textbf{{??}}}}')
    rows.append('\\rowcolor{oursbg} \\emph{Gain over the best baseline} & ' + ' & '.join(red) + '\\\\')
    rows.append('\\midrule')
    for i, m in enumerate(EMT):
        bg = 'otherbg' if i % 2 == 0 else 'zebrabg'
        rows.append(f'\\rowcolor{{{bg}}} {NAME[m]} & ' + ' & '.join(fmt(R[ds, m]) for ds, _ in DATASETS) + '\\\\')
    for m in ['ours', 'em']:   # live components: macros only (not a table row)
        cells = []
        for ds, _ in DATASETS:
            n = live(ds, m)
            cells.append('--' if n is None else str(n))
            tag = 'Ours' if m == 'ours' else 'Em'
            txt = QQ if n is None else str(n)
            mac.append(f'\\newcommand{{\\PpcaLive{tag}{KEY[ds]}}}{{{txt}}}')
    for ds, _ in DATASETS:
        for m, tag in [('ours', 'Ours'), ('em', 'Em')]:
            v, k = R[ds, m], K[ds, m]
            ok = v and v['bpd'] is not None
            txt = f"{v['bpd']:.3f}" if ok else QQ
            mac.append(f'\\newcommand{{\\Ppca{tag}{KEY[ds]}}}{{{txt}}}')
            if ok and k and k['bpd'] is not None:
                ch = 100 * (k['bpd'] - v['bpd']) / k['bpd']
                mac.append(f'\\newcommand{{\\PpcaChange{tag}{KEY[ds]}}}{{{ch:.1f}}}')
            else:
                mac.append(f'\\newcommand{{\\PpcaChange{tag}{KEY[ds]}}}{{\\textbf{{??}}}}')
        o, e = R[ds, 'ours'], R[ds, 'em']
        if o and e and o['bpd'] is not None and e['bpd'] is not None:
            ve = 100 * (e['bpd'] - o['bpd']) / e['bpd']
            mac.append(f'\\newcommand{{\\PpcaVsEm{KEY[ds]}}}{{{ve:.1f}}}')
        else:
            mac.append(f'\\newcommand{{\\PpcaVsEm{KEY[ds]}}}{{\\textbf{{??}}}}')
    # summary macros for the appendix sentence (\PpcaAppText in results_text.tex)
    b = lambda ds, m: R[ds, m]['bpd'] if R[ds, m] and R[ds, m]['bpd'] is not None else None
    four = ['mnist', 'fmnist', 'kmnist', 'usps']
    gains = [100 * (min(b(ds, m) for m in GRAD if b(ds, m) is not None) - b(ds, 'ours')) / min(
        b(ds, m) for m in GRAD if b(ds, m) is not None) for ds in four]
    mac.append(f'\\newcommand{{\\PpcaGainGradMin}}{{{min(gains):.1f}}}')
    mac.append(f'\\newcommand{{\\PpcaGainGradMax}}{{{max(gains):.1f}}}')
    gap = lambda ds: 100 * (b(ds, 'ours') - b(ds, 'em')) / b(ds, 'em')       # > 0: EM better
    mac.append(f"\\newcommand{{\\PpcaEmGapNatural}}{{{max(gap('cifar10g'), gap('svhng')):.1f}}}")
    mac.append(f"\\newcommand{{\\PpcaEmGapMax}}{{{max(gap(ds) for ds in ['fmnist', 'kmnist', 'cifar10g', 'svhng']):.1f}}}")
    tie = max(abs(100 * (b(ds, 'ours') - b(ds, 'rmsprop')) / b(ds, 'rmsprop')) for ds in ['cifar10g', 'svhng'])
    mac.append(f'\\newcommand{{\\PpcaRmspropTieNatural}}{{{tie:.1f}}}')
    k = K['mnist', 'ours']
    mac.append(f"\\newcommand{{\\PpcaLossOursMnist}}{{{100 * (b('mnist', 'ours') - k['bpd']) / k['bpd']:.1f}}}")
    # live components (weight above 1e-3) at the end of the main runs (shared start), from the saved parameters
    for ds, key in [('cifar10g', 'CifarG'), ('svhng', 'SvhnG')]:
        for m, tag in [('ours', 'Ours'), ('em', 'Em')]:
            p = f'results/raw/params/main/{ds}/{m}.pt'          # fitted parameters (not shipped with the repository)
            n = None
            if os.path.exists(p):
                from ptload import load as ptl
                a = np.asarray(ptl(p)['a'], np.float64)
                pi = np.exp(a - a.max())
                pi /= pi.sum()
                n = int((pi > 1e-3).sum())
            mac.append(f'\\newcommand{{\\MainLive{tag}{key}}}{{{QQ if n is None else n}}}')
    open('out/ppca_rows.tex', 'w').write('\n'.join(rows) + '\n')
    open('out/ppca_macros.tex', 'w').write('\n'.join(mac) + '\n')
    for ds, name in DATASETS:
        cells = []
        for m in GRAD + ['ours'] + EMT:
            v = R[ds, m]
            cells.append(f"{m}={v['bpd']:.3f}" if v and v['bpd'] else f'{m}=--')
        print(f'{name:9s}', ' '.join(cells))


if __name__ == '__main__':
    main()
