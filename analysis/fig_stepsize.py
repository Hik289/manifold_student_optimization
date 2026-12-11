"""Figure: step-size sensitivity on MNIST (C=20, k=32, 2000 epochs, same protocol as Table 2): test bits per
dimension at the best validation epoch for every step size of a five-point grid around the step size of Table 2
(marked by a ring). EM and online EM have no step size and are drawn as horizontal references. A run that diverged
(runlog: a non-finite evaluation or one above the likelihood bound of the floor) is drawn as a cross above the top
edge, and a finished run above the axes as a triangle on it. Missing runs are skipped, so the script runs on partial
results.
Run from analysis/:  python3 fig_stepsize.py
"""
import glob, json, math, os
import runlog
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import style

style.setup()
LOG2, LOG256 = math.log(2.0), math.log(256.0)
SHOW = ['lion', 'rmsprop', 'adam', 'adam_std', 'ours']      # SGD is off the scale at every step size
RAW = 'results/raw'
YLIM = (3.45, 4.78)
TEXT_NAME = {'adam_std': 'Adam on standardized data', 'sgdm': 'SGD with Nesterov momentum'}   # names inside a sentence



def tex_lr(x):
    """A step size as a power of ten, e.g. 3e-4 -> 3\\cdot10^{-4}, 1e-2 -> 10^{-2}."""
    e = int(math.floor(math.log10(x) + 1e-9))
    m = round(x / 10 ** e, 6)
    return (f'10^{{{e}}}' if abs(m - 1) < 1e-6 else f'{m:g}\\cdot10^{{{e}}}')

def bpd(v):
    return (v + LOG256) / LOG2 if v is not None and math.isfinite(v) else None


def point(path):
    run = runlog.read(path)                  # divergence: first non-finite evaluation or one above the floor bound
    return run['args']['lr'], runlog.bpd(run['best']['test']) if run['best'] else None, run['status']


def grid():
    out, chosen = {}, {}
    for m in SHOW:
        pts = []
        for f in glob.glob(f'{RAW}/v2_kmeans/lr/mnist/{m}_*.json'):
            if os.path.basename(f)[len(m) + 1:-5].replace('.', '').replace('e-', '').isdigit():
                pts.append(point(f))
        main = f'{RAW}/final/main/mnist/{m}.json'
        if os.path.exists(main):
            lr, v, s = point(main)
            pts.append((lr, v, s))
            chosen[m] = (lr, v)
        out[m] = sorted(pts)
    return out, chosen


def reference(m):
    p = f'{RAW}/final/main/mnist/{m}.json'
    return point(p)[1] if os.path.exists(p) else None


if __name__ == '__main__':
    G, CH = grid()
    fig, ax = plt.subplots(figsize=(style.COL, 1.78))
    # top-edge markers (above the axes or diverged) that share a step size are spread apart in log x
    edge = {}
    for m in SHOW:
        for lr, v, st in G.get(m, []):
            if v is None or st.startswith('diverged') or v >= YLIM[1]:
                edge.setdefault(round(math.log10(lr), 2), []).append(m)
    def ex(m, lr):
        ms_ = edge.get(round(math.log10(lr), 2), [m])
        k = ms_.index(m) if m in ms_ else 0
        return lr * 10 ** (0.075 * (k - (len(ms_) - 1) / 2))
    for m in SHOW:
        pts = G.get(m, [])
        fin = [(lr, v) for lr, v, st in pts if v is not None and not st.startswith('diverged')]
        div = [lr for lr, v, st in pts if v is None or st.startswith('diverged')]
        lw, z, ms = (1.8, 5, 3.0) if m == 'ours' else (1.0, 3, 2.3)
        if fin:                                   # finished runs; the line leaves the axes for runs above them
            x, y = zip(*fin)
            ax.plot(x, y, color=style.COLOR[m], lw=lw, zorder=z, label=style.MPL_NAME[m], marker='o', ms=ms,
                    markevery=[i for i, v in enumerate(y) if v < YLIM[1]])
        TOP = YLIM[1] - 0.04
        for lr, v in fin:                         # finished above the axes: triangle at the top edge
            if v >= YLIM[1]:
                ax.plot([ex(m, lr)], [TOP], marker='^', color=style.COLOR[m], ms=3.2, zorder=z + 1, clip_on=False)
        for lr in div:                            # diverged: cross at the top edge, as in Figure 4(d)
            ax.plot([ex(m, lr)], [TOP], marker='x', color=style.COLOR[m], ms=3.4, mew=1.0, zorder=z + 1, clip_on=False)
        if m in CH and CH[m][1] is not None and CH[m][1] < YLIM[1]:
            ax.plot([CH[m][0]], [CH[m][1]], marker='o', ms=ms + 3.0, mfc='none', mec=style.COLOR[m], mew=0.8,
                    zorder=z)
    for m, ls in [('em', (0, (4, 2))), ('oem', (0, (1.2, 1.4)))]:
        v = reference(m)
        if v is not None and YLIM[0] < v < YLIM[1]:
            ax.axhline(v, color=style.COLOR[m], lw=0.9, ls=ls, zorder=2)
            ax.text(1.0, v, ' ' + style.MPL_NAME[m].replace(' (full batch)', ''), transform=ax.get_yaxis_transform(),
                    va='center', ha='left', fontsize=6.2, color=style.COLOR[m], clip_on=False)
    ax.set_xscale('log')
    ax.set_ylim(*YLIM)
    ax.set_xlim(2e-5, 1.6e-1)
    ax.set_xlabel('step size')
    ax.set_ylabel('test bits / dim.')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.2, handlelength=1.4,
              columnspacing=0.8, borderaxespad=0.2)
    os.makedirs('out', exist_ok=True)
    fig.savefig('out/fig_stepsize.pdf')
    fig.savefig('out/fig_stepsize.png', dpi=220)
    for m in SHOW:
        print(m, [(lr, None if v is None else round(v, 3), s[:8]) for lr, v, s in G.get(m, [])])
    # appendix table: test bits per dimension at eta/10, eta/3, eta, 3 eta, 10 eta (eta: step size of Table 2)
    rows, best_other, ours_min, ours_max = [], [], None, None
    for i, m in enumerate(SHOW):
        if m not in CH:
            continue
        eta = CH[m][0]
        cells = []
        for f in (0.1, 1 / 3, 1.0, 3.0, 10.0):
            hit = [(lr, v, st) for lr, v, st in G.get(m, []) if abs(math.log(lr / (eta * f))) < 0.15]
            if not hit:
                cells.append('--')
                continue
            lr, v, st = hit[0]
            c = '\\textit{diverged}' if v is None else f'{v:.3f}'
            if v is not None and st.startswith('diverged'):
                c += '$^{\\ddagger}$'
            cells.append(c)
            if v is not None:
                if m == 'ours':
                    ours_min = v if ours_min is None else min(ours_min, v)
                    ours_max = v if ours_max is None else max(ours_max, v)
                elif not st.startswith('diverged'):
                    best_other.append((v, m))
        bg = 'oursbg' if m == 'ours' else ('otherbg' if i % 2 == 0 else 'zebrabg')
        lab = style.NAME[m]
        rows.append(f'\\rowcolor{{{bg}}} {lab} & ${tex_lr(eta)}$ & ' + ' & '.join(cells) + '\\\\')
    open('out/stepsize_rows.tex', 'w').write('\n'.join(rows) + '\n')
    QQ = '\\textbf{??}'
    full = all(len(G.get(m, [])) == 5 for m in SHOW)
    ours_eta = next((v for lr, v, st in G.get('ours', []) if abs(math.log(lr / CH['ours'][0])) < 0.15), None)
    bo = min(best_other) if best_other else None
    mac = [f'\\newcommand{{\\StepOursWorst}}{{{f"{ours_max:.3f}" if full and ours_max else QQ}}}',
           f'\\newcommand{{\\StepOursBest}}{{{f"{ours_min:.3f}" if full and ours_min else QQ}}}',
           f'\\newcommand{{\\StepOtherBest}}{{{f"{bo[0]:.3f}" if full and bo else QQ}}}',
           f'\\newcommand{{\\StepOtherBestName}}{{{TEXT_NAME.get(bo[1], style.NAME[bo[1]]) if full and bo else QQ}}}',
           f'\\newcommand{{\\StepGap}}{{{f"{100 * (bo[0] - ours_eta) / bo[0]:.1f}" if full and bo and ours_eta else QQ}}}']
    if bo and ours_eta:
        print(f'best baseline over the sweep: {bo[1]} {bo[0]:.3f}; ours at eta {ours_eta:.3f}; gap '
              f'{100 * (bo[0] - ours_eta) / bo[0]:.1f}%  (complete grid: {full})')
    open('out/stepsize_macros.tex', 'w').write('\n'.join(mac) + '\n')
