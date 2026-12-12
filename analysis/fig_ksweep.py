"""Appendix figure and macros: number of factors k on MNIST and KMNIST (C=20, 2000 epochs, protocol of Table 2).
Test bits per dimension at the best validation epoch against k for StudentizedAdam, Adam on standardized data,
RMSprop and EM; k = 32 is the run of Table 2 (results/raw/final/main), the others are results/raw/v2_kmeans/k<k>.
Writes out/fig_ksweep.{pdf,png} and out/k_macros.tex (lead of StudentizedAdam over the better of
the two gradient baselines, in percent, per data set and k). Missing runs are skipped.
Run from analysis/:  python3 fig_ksweep.py
"""
import json, math, os
import runlog
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import style

style.setup()
LOG2, LOG256 = math.log(2.0), math.log(256.0)
KS = [8, 16, 32, 64]
SETS = [('mnist', 'MNIST', 'Mnist'), ('kmnist', 'KMNIST', 'Kmnist')]
SHOW = ['rmsprop', 'adam_std', 'em', 'ours']
WORD = {8: 'Eight', 16: 'Sixteen', 32: 'ThirtyTwo', 64: 'SixtyFour'}


def val(ds, m, k):
    p = f'results/raw/final/main/{ds}/{m}.json' if k == 32 else f'results/raw/v2_kmeans/k{k}/{ds}/{m}.json'
    if not os.path.exists(p):
        return None
    run = runlog.read(p)                     # divergence: first non-finite evaluation or one above the floor bound
    return runlog.bpd(run['best']['test']) if run['best'] else None


def main():
    fig, axs = plt.subplots(1, 2, figsize=(style.FULL * 0.62, 1.7))
    mac = []
    for ax, (ds, name, key) in zip(axs, SETS):
        for m in SHOW:
            pts = [(k, val(ds, m, k)) for k in KS]
            pts = [(k, v) for k, v in pts if v is not None]
            if not pts:
                continue
            x, y = zip(*pts)
            lw, z, ms = (1.7, 5, 3.0) if m == 'ours' else (1.0, 3, 2.3)
            ls = (0, (4, 2)) if m == 'em' else '-'
            ax.plot(x, y, color=style.COLOR[m], lw=lw, ls=ls, zorder=z, marker='o', ms=ms, label=style.MPL_NAME[m])
        ax.set_xscale('log', base=2)
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) for k in KS])
        ax.minorticks_off()
        ax.set_xlabel('factors per component $k$')
        style.panel_label(ax, name)
        for k in KS:
            o = val(ds, 'ours', k)
            b = [v for v in (val(ds, 'rmsprop', k), val(ds, 'adam_std', k)) if v is not None]
            txt = f'{100 * (min(b) - o) / min(b):.1f}' if o is not None and b else '\\textbf{??}'
            txt = '0.0' if txt == '-0.0' else txt
            mac.append(f'\\newcommand{{\\KGain{key}{WORD[k]}}}{{{txt}}}')
    e, o = val('kmnist', 'em', 64), val('kmnist', 'ours', 64)
    mac.append(f'\\newcommand{{\\KEmLeadKmnistSixtyFour}}{{{100 * (o - e) / o:.1f}}}')
    axs[0].set_ylabel('test bits / dim.')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=len(l), bbox_to_anchor=(0.5, 1.12), fontsize=6.4, handlelength=1.6,
               columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    os.makedirs('out', exist_ok=True)
    fig.savefig('out/fig_ksweep.pdf')
    fig.savefig('out/fig_ksweep.png', dpi=220)
    open('out/k_macros.tex', 'w').write('\n'.join(mac) + '\n')
    for ds, name, _ in SETS:
        print(name, {m: [None if val(ds, m, k) is None else round(val(ds, m, k), 3) for k in KS] for m in SHOW})


if __name__ == '__main__':
    main()
