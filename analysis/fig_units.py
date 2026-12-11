"""Figure 4: units cost accuracy.
(a) planted factor analyzer, excess test NLL per dimension against the units ratio R;
(b) planted two-component mixture, against the ratio rho of the units of the background variables;
(c) planted factor analyzer with all communalities equal to h^2 (R = 1);
(d) MNIST with pixel i multiplied by 10^{u_i}, u_i ~ U[-r, r]: test bits per dimension of the original pixels at the
    best validation epoch, with the start, the floor and the likelihood mapped to the new units (equivariant start).
Missing points are skipped, so the script runs on partial results.
Run from analysis/:  python3 fig_units.py
"""
import glob, json, math, os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import style
import runlog

style.setup()
RAW = 'results/raw'
LOG2, LOG256 = math.log(2.0), math.log(256.0)
PLANTED = ['sgdm', 'lion', 'rmsprop', 'adam', 'adam_std', 'oem', 'ours_lf', 'ours']
REAL = ['lion', 'rmsprop', 'adam', 'adam_std', 'ours']


def sweep(scen):
    out = {}
    for f in glob.glob(f'{RAW}/planted/{scen}_*.json'):
        r = json.load(open(f))
        v = r['args']['value']
        for m, d in r['methods'].items():
            b = d['best']
            out.setdefault(m, []).append((v, None if b is None else b['final']))
    return {m: sorted(x) for m, x in out.items()}


def real_units():
    """Test bits per dimension of the original pixels at the best validation epoch (as in Table 2); r = 0 is the run
    of Table 2, r > 0 the runs with the equivariant start (runs/v2_kmeans/units_r*). Returns, per method, the finished
    runs as (r, bpd) and the diverged runs as r (runlog: first non-finite evaluation or one above the floor bound)."""
    out, div = {}, {}
    for m in REAL:
        pts, bad = [], []
        for r, p in [(0, f'{RAW}/final/main/mnist/{m}.json')] + [
                (r, f'{RAW}/v2_kmeans/units_r{r}/mnist/{m}.json') for r in (1, 2, 3)]:
            if not os.path.exists(p):
                continue
            run = runlog.read(p)
            if runlog.diverged(run):
                bad.append(r)
            elif run['best'] is not None:
                pts.append((r, runlog.bpd(run['best']['test'])))
        out[m], div[m] = pts, bad
    return out, div


def tick_pow(ax, vals):
    ax.set_xticks(vals)
    ax.set_xticklabels(['1' if t == 0 else '10' if t == 1 else f'$10^{{{t}}}$' for t in vals])


fig, axs = plt.subplots(1, 4, figsize=(style.FULL, 1.72))
PANELS = [(axs[0], 'units', '(a) Units ratio', 'units ratio $R$'),
          (axs[1], 'mixture', '(b) Two components', 'units ratio $\\rho$ between them'),
          (axs[2], 'communality', '(c) Strong factors', 'communality $h^2$')]


def xform(scen, v):
    return -math.log10(1 - v) if scen == 'communality' else math.log10(v)


for ax, scen, title, xl in PANELS:
    S = sweep(scen)
    xs_all = set()
    for m in PLANTED:
        pts = [(xform(scen, v), y) for v, y in S.get(m, []) if y is not None]
        if not pts:
            continue
        x, y = zip(*pts)
        xs_all |= set(x)
        lw, z = (1.7, 5) if m == 'ours' else ((1.2, 4) if m == 'ours_lf' else (0.9, 3))
        ax.plot(x, y, color=style.COLOR[m], lw=lw, zorder=z, marker='o', ms=2.4 if m == 'ours' else 1.6,
                ls='--' if m == 'ours_lf' else '-', label=style.MPL_NAME[m])
    ax.set_yscale('log')
    ax.set_title(title, loc='left', fontweight='bold', pad=3)
    ax.set_xlabel(xl)
    if scen == 'communality':
        tk = [0.5, 0.9, 0.99, 0.999]
        ax.set_xticks([xform(scen, v) for v in tk]); ax.set_xticklabels([f'{v:g}' for v in tk])
    elif xs_all:
        tk = sorted({int(round(t)) for t in xs_all})
        tk = tk[::2] if len(tk) > 4 else tk
        tick_pow(ax, tk)
axs[0].set_ylabel('excess test NLL / dim.')

ax = axs[3]
U, DIV = real_units()
YL = (3.3, 6.5)                                         # diverged runs are drawn as crosses on the top edge
JIT = {'lion': -0.11, 'rmsprop': 0.0, 'adam': 0.11}
for m in REAL:
    lw, z = (1.7, 5) if m == 'ours' else (1.0, 3)
    if U[m]:
        x, y = zip(*U[m])
        ax.plot(x, y, color=style.COLOR[m], lw=lw, zorder=z, marker='o', ms=2.6 if m == 'ours' else 2.0)
    for r in DIV[m]:
        ax.plot([r + JIT.get(m, 0.0)], [YL[1] - 0.12], marker='x', color=style.COLOR[m], ms=3.4, mew=1.0,
                zorder=z, clip_on=False)
if any(DIV.values()):
    ax.text(1.62, YL[1] - 0.12, 'diverged', ha='right', va='center', fontsize=6.2, color='0.35')
ax.set_ylim(*YL)
ax.set_xlim(-0.25, 3.3)
ax.set_xticks([0, 1, 2, 3])
ax.set_xticklabels(['$r=0$', '1', '2', '3'])
ax.set_xlabel('pixel units spread $10^{\\pm r}$')
ax.set_ylabel('test bits / dim.')
ax.set_title('(d) MNIST, rescaled', loc='left', fontweight='bold', pad=3)

h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=len(l), bbox_to_anchor=(0.5, 1.1), fontsize=6.4, handlelength=1.6,
           columnspacing=1.0)
fig.tight_layout(w_pad=0.5)
os.makedirs('out', exist_ok=True)
fig.savefig('out/fig_units.pdf')
fig.savefig('out/fig_units.png', dpi=220)
print('saved')
