"""Figure: communality maps and model-to-data variance ratios of the fitted mixtures (MNIST by default).

(a) Communality h_i^2 of every pixel in the components closest to four class means, per method.
(b) Distribution over active (component, pixel) pairs of log10(model variance / within-component data variance),
weighted by component mass; 0 = calibrated.
Run from analysis/ after calibration.py:  python3 fig_calibration.py [mnist|fmnist]
"""
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import style

style.setup()
ds = sys.argv[1] if len(sys.argv) > 1 else 'mnist'
Z = np.load(f'results/calibration_{ds}.npz')
METHODS = [m for m in ['adam', 'rmsprop', 'adam_std', 'oem', 'em', 'ours'] if f'{m}__maps' in Z]
LABEL = {'adam': 'Adam', 'rmsprop': 'RMSprop', 'adam_std': 'Adam-std', 'oem': 'Online EM', 'em': 'EM',
         'ours': 'Ours', 'ours_lf': 'latent mix.'}
nrow = Z[f'{METHODS[0]}__maps'].shape[0]

fig = plt.figure(figsize=(style.FULL, 2.05))
# square image cells: the height of one row fixes the width of one image column
row_h = 2.05 * (0.9 - 0.17) / (nrow + 0.06 * (nrow - 1))
ncol = len(METHODS) + 1
left_w = ncol * row_h * 1.04
right_w = style.FULL - left_w - 0.42
gs = GridSpec(nrow, ncol + 2, figure=fig, width_ratios=[row_h] * ncol + [0.42, right_w],
              wspace=0.04, hspace=0.06, left=0.0, right=1.0, top=0.9, bottom=0.17)
cmap = 'magma'
for r in range(nrow):
    ax = fig.add_subplot(gs[r, 0])
    ax.imshow(np.clip(Z[f'ours__means'][r], 0, 1), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if r == 0:
        ax.set_title('mean', fontsize=7, pad=2)
    for j, m in enumerate(METHODS):
        ax = fig.add_subplot(gs[r, j + 1])
        im = ax.imshow(Z[f'{m}__maps'][r], cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(style.COLOR[m] if m == 'ours' else '#cccccc'); s.set_linewidth(1.4 if m == 'ours' else 0.4)
        if r == 0:
            ax.set_title(LABEL[m], fontsize=6.4, pad=2, color=style.COLOR[m] if m == 'ours' else 'black',
                         fontweight='bold' if m == 'ours' else 'normal')
fig.text(0.003, 0.955, '(a) Communality $h_i^2$ per pixel', fontweight='bold', fontsize=8.5, ha='left')
cax = fig.add_axes([0.06, 0.085, left_w / style.FULL - 0.08, 0.028])
cb = fig.colorbar(im, cax=cax, orientation='horizontal')
cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
cb.outline.set_linewidth(0.4)
cax.text(-0.02, 0.5, '$h_i^2$', transform=cax.transAxes, ha='right', va='center', fontsize=7)

ax = fig.add_subplot(gs[:, -1])
edges = np.linspace(-1, 5, 61)
ctr = 0.5 * (edges[1:] + edges[:-1])
# direct labels instead of a legend: (dx, dy) offsets of each label from the peak of its curve, and alignment
TAG = {'em': ('EM', -0.12, -0.35, 'right'), 'sgdm': ('SGD', -0.14, -0.05, 'right'),
       'ours': ('Ours', 0.16, 0.05, 'left'), 'rmsprop': ('RMSprop', 0.0, 0.2, 'center'),
       'adam_std': ('Adam-std', 0.12, 0.2, 'left'), 'adam': ('Adam', 0.0, 0.2, 'center'),
       'lion': ('Lion', 0.62, 0.0, 'left'), 'oem': ('Online EM', 0.1, 0.2, 'left'),
       'ours_lf': ('latent mix.', 0.1, 0.2, 'left')}
# per data set: label placed at an absolute (x, y) with an arrow to the curve at x_arrow
ARROW = {'fmnist': {'sgdm': (0.86, 1.42, 0.66)}}
LEFT = {'fmnist': {'adam_std'}}
for m in ['sgdm', 'lion', 'adam', 'rmsprop', 'adam_std', 'oem', 'em', 'ours_lf', 'ours']:
    if f'{m}__logratio_hist' not in Z:
        continue
    h = Z[f'{m}__logratio_hist'].astype(float)
    h = h / h.sum() / (edges[1] - edges[0])
    lw = 1.7 if m == 'ours' else 1.0
    ls = '--' if m == 'ours_lf' else '-'
    z = 4 if m == 'ours' else 2
    ax.fill_between(ctr, 0, h, color=style.COLOR[m], alpha=0.16 if m == 'ours' else 0.09, lw=0, zorder=z - 1)
    ax.plot(ctr, h, color=style.COLOR[m], lw=lw, ls=ls, zorder=z)
    i = int(h.argmax())
    name, dx, dy, ha = TAG[m]
    if m in ARROW.get(ds, {}):
        tx, ty, xa = ARROW[ds][m]
        ya = float(np.interp(xa, ctr, h))
        ax.annotate(name, xy=(xa, ya), xytext=(tx, ty), color=style.COLOR[m], fontsize=7.2, ha='left', va='center',
                    zorder=6, arrowprops=dict(arrowstyle='-', color=style.COLOR[m], lw=0.6, shrinkA=1, shrinkB=1))
        continue
    if m in LEFT.get(ds, set()):
        dx, ha = -0.1, 'right'
    ax.text(ctr[i] + dx, h[i] + dy, name, color=style.COLOR[m], fontsize=7.2, ha=ha, va='bottom' if dy > 0.1 else 'center',
            fontweight='bold' if m == 'ours' else 'normal', zorder=6)
ax.axvline(0, color='#555555', lw=0.7, ls=(0, (2, 2)), zorder=1)
ax.text(0.03, 1.0, 'calibrated', transform=ax.get_xaxis_transform(), rotation=0, ha='left', va='top', fontsize=6.5,
        color='#555555')
ax.set_xlim(-0.75, 5.0)
ax.set_xticks([0, 1, 2, 3, 4, 5]); ax.set_xticklabels(['1', '10', '$10^2$', '$10^3$', '$10^4$', '$10^5$'])
ax.set_xlabel('model variance / data variance of a pixel in a component')
ax.set_ylabel('density')
ax.set_title('(b) Variance of active pixels', loc='left', fontweight='bold', pad=3)
ax.set_ylim(0, 7.9)
fig.savefig(f'out/fig_calibration{"" if ds == "mnist" else "_" + ds}.pdf')
fig.savefig(f'out/fig_calibration{"" if ds == "mnist" else "_" + ds}.png', dpi=220)
print('saved')
