"""Appendix figure: the variants of StudentizedAdam on the planted factor models with fresh minibatches (excess test
NLL per dimension after T steps, best step size of each method from its grid), with the two unit-free baselines for
reference. (a) units ratio R of one factor analyzer; (b) two components whose background variables differ in scale
by rho; (c) equal communalities h^2 of all variables (R = 1). The baselines are in Figure 3 of the main text.
Run from analysis/:  python3 fig_planted.py
"""
import glob, json, os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import style

style.setup()
RAW = 'results/raw/planted'
SHOW = ['adam_std', 'ours_unique', 'ours_data', 'ours_row', 'ours_tau', 'ours_lf', 'ours']
DASH = {'adam_std': (0, (1, 1)), 'oem': (0, (1, 1)), 'ours_lf': '--'}


def sweep(scen):
    out = {}
    for f in glob.glob(f'{RAW}/{scen}_*.json'):
        r = json.load(open(f))
        v = r['args']['value']
        for m, d in r['methods'].items():
            b = d['best']
            out.setdefault(m, []).append((v, None if b is None else b['final']))
    return {m: sorted(x) for m, x in out.items()}


def xform(scen, v):
    return -np.log10(1 - v) if scen == 'communality' else np.log10(v)


fig, axs = plt.subplots(1, 3, figsize=(style.FULL, 1.85))
PANELS = [('units', '(a) Units ratio, one factor analyzer', 'units ratio $R=\\sigma_{\\max}/\\sigma_{\\min}$'),
          ('mixture', '(b) Two components, different units', 'scale ratio $\\rho$ of background variables'),
          ('communality', '(c) Equal communalities, $R=1$', 'communality $h^2$')]
for ax, (scen, title, xl) in zip(axs, PANELS):
    S = sweep(scen)
    for m in SHOW:
        if m not in S:
            continue
        xs = [xform(scen, v) for v, y in S[m] if y is not None]
        ys = [max(y, 1e-6) for v, y in S[m] if y is not None]
        lw, z = (1.7, 5) if m == 'ours' else (1.0, 3)
        ax.plot(xs, ys, color=style.COLOR[m], lw=lw, zorder=z, marker='o', ms=2.4 if m == 'ours' else 1.8,
                ls=DASH.get(m, '-'), label=style.MPL_NAME[m])
        dead = [xform(scen, v) for v, y in S[m] if y is None]
        if dead:
            ax.plot(dead, [ax.get_ylim()[1]] * len(dead), 'x', color=style.COLOR[m], ms=3, clip_on=False)
    ax.set_yscale('log')
    ally = [y for m in SHOW if m in S for v, y in S[m] if y is not None]
    if ally:
        ax.set_ylim(10 ** np.floor(np.log10(min(ally)) - 0.05), 10 ** np.ceil(np.log10(max(ally)) + 0.05))
    ax.set_title(title, loc='left', fontweight='bold', pad=3)
    ax.set_xlabel(xl)
    if scen == 'communality':
        tk = [0.5, 0.9, 0.99, 0.999]
        ax.set_xticks([xform(scen, v) for v in tk]); ax.set_xticklabels([f'{v:g}' for v in tk])
    else:
        tk = sorted({int(round(xform(scen, v))) for m in S for v, _ in S[m]})
        ax.set_xticks(tk); ax.set_xticklabels(['1' if t == 0 else '10' if t == 1 else f'$10^{{{t}}}$' for t in tk])
axs[0].set_ylabel('excess test NLL per dim.')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.16), fontsize=6.4, handlelength=1.8,
           columnspacing=1.0)
fig.tight_layout(w_pad=0.6)
fig.savefig('out/fig_planted.pdf')
fig.savefig('out/fig_planted.png', dpi=220)
print('saved')
