"""Appendix figure: all C = 20 components of the MNIST (or Fashion-MNIST) mixtures fitted by Adam and by StudentizedAdam.
Rows: component means and communalities h_i^2 for each method, and the unique standard deviations sigma_i of
StudentizedAdam on a log scale. All methods start from the same k-means initialization, so column c is component c of
both fits. Reads data/calibration_<ds>.npz (written by calibration.py).
Run from analysis/:  python3 fig_allcomp.py [mnist|fmnist]
"""
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import style

style.setup()
ds = sys.argv[1] if len(sys.argv) > 1 else 'mnist'
Z = np.load(f'results/calibration_{ds}.npz')
METHODS = [m for m in ['adam', 'ours'] if f'{m}__allmaps' in Z]
LABEL = {'adam': 'Adam', 'ours': 'StudentizedAdam'}
rows = []
for m in METHODS:
    rows.append((m, 'mean', Z[f'{m}__allmeans'], f'{LABEL[m]}: mean'))
    rows.append((m, 'h2', Z[f'{m}__allmaps'], f'{LABEL[m]}: $h_i^2$'))
if 'ours' in METHODS:
    rows.append(('ours', 'sig', Z['ours__allsig'], 'StudentizedAdam: $\\sigma_i$'))
C = rows[0][2].shape[0]
# dead components: mixture weight below 1e-3, as in tab:tail (tail_stats.py)
DEAD = {}
for m in METHODS:
    try:
        from ptload import load
        a = load(f'results/raw/params/main/{ds}/{m}.pt')['a'].astype(np.float64)
        pi = np.exp(a - a.max())
        DEAD[m] = pi / pi.sum() < 1e-3
    except Exception:
        pass
cell = (style.FULL - 1.05) / C
H = cell * len(rows) * 1.07 + 0.04
fig = plt.figure(figsize=(style.FULL, H))
gs = fig.add_gridspec(len(rows), C + 1, width_ratios=[1] * C + [0.55], left=0.15, right=0.995, top=1 - 0.02 / H,
                      bottom=0.02 / H, wspace=0.04, hspace=0.07)
ims = {}
for r, (m, kind, A, lab) in enumerate(rows):
    for c in range(C):
        ax = fig.add_subplot(gs[r, c])
        if kind == 'mean':
            im = ax.imshow(np.clip(A[c], 0, 1), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        elif kind == 'h2':
            im = ax.imshow(A[c], cmap='magma', vmin=0, vmax=1, interpolation='nearest')
        else:
            im = ax.imshow(A[c], cmap='viridis', norm=LogNorm(vmin=1e-3, vmax=0.5), interpolation='nearest')
        ims[kind] = im
        ax.set_xticks([]); ax.set_yticks([])
        dead = bool(DEAD.get(m, np.zeros(C, bool))[c])
        for sp in ax.spines.values():
            sp.set_linewidth(0.3); sp.set_color('#999999')
        if dead:
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec='#d62728', lw=1.2,
                                   clip_on=False, zorder=10))
        if c == 0:
            ax.set_ylabel(lab, rotation=0, ha='right', va='center', fontsize=6.6, labelpad=3)
    if kind in ('h2', 'sig') and (kind == 'sig' or m == METHODS[-1] or True):
        cax = fig.add_subplot(gs[r, C])
        pos = cax.get_position()
        cax.set_position([pos.x0 + pos.width * 0.25, pos.y0 + pos.height * 0.08, pos.width * 0.22, pos.height * 0.84])
        cb = fig.colorbar(ims[kind], cax=cax)
        cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
        cb.outline.set_linewidth(0.3)
        if kind == 'h2':
            cb.set_ticks([0, 1])
        else:
            cb.set_ticks([1e-3, 1e-1])
            cb.ax.minorticks_off()
fig.savefig(f'out/fig_allcomp_{ds}.pdf')
fig.savefig(f'out/fig_allcomp_{ds}.png', dpi=220)
print('saved')
