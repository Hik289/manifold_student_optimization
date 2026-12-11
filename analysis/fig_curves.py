"""Figure: validation bits per dimension during training for the runs of the results table (one panel per data
set), epochs on a log scale. Dots mark the selected (best validation) epoch. The y range is cut so that the best
methods are resolved.
Run from analysis/:  python3 fig_curves.py
"""
import json, math, os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import style

style.setup()
RAW = 'results/raw/final/main'
LOG2, LOG256 = math.log(2.0), math.log(256.0)
SHOW = ['sgdm', 'lion', 'rmsprop', 'adam', 'adam_std', 'oem', 'em', 'ours']


def curve(ds, m):
    p = f'{RAW}/{ds}/{m}.json'
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    ep = [h['ep'] for h in r['hist'] if h['val'] is not None]
    v = [(h['val'] + LOG256) / LOG2 for h in r['hist'] if h['val'] is not None]
    b = r['best']
    return np.array(ep), np.array(v), b.get('ep'), (b['val'] + LOG256) / LOG2 if b.get('val') is not None else None


fig, axs = plt.subplots(1, len(style.DATASETS), figsize=(style.FULL, 1.55))
for ax, (ds, name) in zip(axs, style.DATASETS):
    lo, hi = np.inf, None
    data = {m: curve(ds, m) for m in SHOW}
    best_base = min([c[3] for m, c in data.items() if c and c[3] is not None and m != 'ours'] or [np.nan])
    for m in SHOW:
        c = data[m]
        if c is None:
            continue
        ep, v, bep, bv = c
        lw, z = (1.7, 5) if m == 'ours' else (0.9, 3)
        ax.plot(ep, v, color=style.COLOR[m], lw=lw, zorder=z, label=style.MPL_NAME[m], alpha=1 if m == 'ours' else 0.92)
        if bep is not None:
            ax.plot([bep], [bv], 'o', color=style.COLOR[m], ms=2.6, zorder=z + 1)
        lo = min(lo, np.nanmin(v))
    # dashed: best validation value of the other gradient methods; triangle: first epoch at which ours reaches it
    grad = [data[m][3] for m in ['sgdm', 'lion', 'rmsprop', 'adam', 'adam_std'] if data[m] and data[m][3] is not None]
    if grad and data['ours'] is not None:
        target = min(grad)
        ax.axhline(target, color='#4a4a4a', lw=0.7, ls=(0, (3, 2)), zorder=2)
        ep_o, v_o = data['ours'][0], data['ours'][1]
        hit = np.nonzero(v_o <= target)[0]
        if len(hit):
            ax.plot([ep_o[hit[0]]], [target], marker='v', ms=4.6, color=style.COLOR['ours'], mec='white', mew=0.6,
                    zorder=7, clip_on=False)
    tops = [c[3] for m, c in data.items() if c and c[3] is not None and m != 'sgdm']
    if np.isfinite(lo) and tops and max(tops) > lo:
        span = max(tops) - lo
        ax.set_ylim(lo - 0.08 * span, max(tops) + 0.12 * span)
    ax.set_title(name, loc='left', fontweight='bold', pad=3)
    ax.set_xscale('log')
    ax.set_xlim(1, 2000)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(['1', '10', '$10^2$', '$10^3$'])
    ax.minorticks_off()
    ax.set_xlabel('epoch')
axs[0].set_ylabel('validation bits / dim')
from matplotlib.lines import Line2D
h = [Line2D([], [], color=style.COLOR[m], lw=1.7 if m == 'ours' else 0.9) for m in SHOW]
l = [style.MPL_NAME[m] for m in SHOW]
h.append(Line2D([], [], color='#4a4a4a', lw=0.7, ls=(0, (3, 2)), marker='v', ms=4.2, mfc=style.COLOR['ours'], mec='white'))
l.append('best other gradient method')
fig.legend(h, l, loc='upper center', ncol=len(l), bbox_to_anchor=(0.5, 1.1), fontsize=6.4, handlelength=1.6,
           columnspacing=1.0)
fig.tight_layout(w_pad=0.4)
fig.savefig('out/fig_curves.pdf')
fig.savefig('out/fig_curves.png', dpi=220)
print('saved')
