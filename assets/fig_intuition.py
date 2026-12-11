"""README intuition figure: why StudentizedAdam measures every step in the units of its own mixture component.

(1) The unique standard deviations of one fitted MNIST component span a ratio R of about 226.
(2) Fixed units fail: one raw step of Adam is 10 sd of a background pixel and 0.04 sd of a stroke pixel, and
    standardizing the data fixes one ruler per pixel, too coarse where the pixel is background (component A) and
    too fine where it is stroke (component B).
(3) StudentizedAdam steps in the unique standard deviations of every component: the valleys are round in these
    coordinates and the optimizer commutes with every change of units.

Drawn in the house style of the paper's Figure 1 (figure_code/fig_method.py): palette, fonts, panels, matrix tiles
and formula boxes. Coordinates are in points of the printed figure (13.6 in x 5.2 in).
Run from any folder:  python3 path/to/assets/fig_intuition.py   (writes studentizedadam_intuition.png next to it)
"""
import os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial Narrow', 'Liberation Sans Narrow', 'Arial', 'Liberation Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'stix',
})
W, H = 13.6 * 72, 5.2 * 72          # points
DPI = 220

C = {   # border, title, panel fill, inner box fill, tile dark/mid/light (as in Figure 1)
    'blue':   dict(edge='#2c6fd6', title='#1d4fae', fill='#f1f6fe', box='#ffffff', d='#3f86e4', m='#7fb0ef', l='#c3dbf8'),
    'orange': dict(edge='#e2801e', title='#b65e09', fill='#fff6ec', box='#ffffff', d='#ee8a2a', m='#f6b26b', l='#fcdcb6'),
    'green':  dict(edge='#2c9e5c', title='#1d7a43', fill='#eff9f3', box='#ffffff', d='#33a866', m='#79cb9a', l='#c4ead3'),
    'purple': dict(edge='#8a4fd0', title='#6a2fb0', fill='#f7f1fd', box='#ffffff', d='#9b62dd', m='#bf9aea', l='#e3d3f7'),
    'gray':   dict(edge='#8f99a4', title='#3f4954', fill='#f5f6f8', box='#ffffff', d='#8c96a0', m='#b8c0c8', l='#dfe3e7'),
}
INK = '#1b1f24'
SUB = '#5b6570'
ADAM_C, OURS_C = '#c0392b', '#2c9e5c'
COMP = {'A': 'blue', 'B': 'orange'}            # colors of the two mixture components in panels 2 and 3

FS_TITLE, FS_SUB, FS_BODY, FS_SMALL, FS_MATH = 16.0, 12.0, 12.5, 11.0, 13.0

fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
R = fig.canvas.get_renderer()


# ================================================================== helpers (Figure 1, scaled to this width)
def rbox(x, y, w, h, edge, fill, lw=1.8, r=7.0, ls='-', z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=fill,
                                edgecolor=edge, lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=FS_BODY, color=INK, ha='center', va='center', weight='normal', z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def width_pt(t):
    bb = t.get_window_extent(renderer=R)
    return bb.width * 72 / fig.dpi


def text_width(s, size, weight='normal'):
    t = txt(-500, -500, s, size=size, weight=weight)
    wd = width_pt(t); t.remove()
    return wd


def fit_size(strings, maxw, start, weight='normal'):
    """Largest font size <= start at which every string is at most maxw points wide."""
    widest = max(text_width(s_, 10.0, weight) for s_ in strings)
    return min(start, 10.0 * maxw / widest)


def header_width(title, sub, scale=1.0):
    """Width of a panel header: badge, title, gap and parenthetical, plus the right margin."""
    return 31.5 + text_width(title, FS_TITLE * scale, 'bold') + 5.0 + text_width(sub, FS_SUB * scale) + 6.0


def panel(x, y, w, h, col, badge, title, sub, scale=1.0):
    """Rounded panel; one header line: step badge, bold colored title and a gray parenthetical."""
    c = C[col]
    rbox(x, y, w, h, c['edge'], c['fill'], lw=2.0, r=8)
    yb = y + h - 22.5                                   # baseline of the header line
    yc = yb + 0.358 * FS_TITLE                          # middle of the capitals of the title
    ax.add_patch(Circle((x + 16.5, yc), 9.6, facecolor=c['edge'], edgecolor='none', zorder=5))
    txt(x + 16.5, yc - 0.358 * 12.5, badge, size=12.5, color='white', weight='bold', va='baseline')
    t = txt(x + 31.5, yb, title, size=FS_TITLE * scale, color=c['title'], ha='left', va='baseline', weight='bold')
    txt(x + 31.5 + width_pt(t) + 5.0, yb, sub, size=FS_SUB * scale, color=SUB, ha='left', va='baseline')


def tile(x, y, w, h, rows, cols, col, label=None, shape=None, pat=0, lsize=FS_MATH, ldy=9.5, shades=None):
    """Matrix tile: a grid of shaded cells with an optional label above and a shape below."""
    c = C[col]
    shades = shades or [c['d'], c['m'], c['l']]
    dx, dy = w / cols, h / rows
    for i in range(rows):
        for j in range(cols):
            k = (2 * i + j + pat + (i * j) % 2) % len(shades)
            ax.add_patch(Rectangle((x + j * dx, y + h - (i + 1) * dy), dx, dy, facecolor=shades[k],
                                   edgecolor='white', lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=c['edge'], lw=1.3, zorder=4))
    if label:
        txt(x + w / 2, y + h + ldy, label, size=lsize)
    if shape:
        txt(x + w / 2, y - 8.5, shape, size=FS_SMALL, color=SUB)


def sigma_col(x, y, w, h, rows, label=None, shape=None):
    """Column of unique standard deviations: green cells whose shade follows a fixed pattern of sizes."""
    shades = ['#d7f0e0', '#33a866', '#e9f7ef', '#79cb9a', '#1d7a43', '#c4ead3']
    tile(x, y, w, h, rows, 1, 'green', label, shape, shades=shades)


def arrow(p, q, col=C['blue']['edge'], lw=2.4, ms=13, z=7, conn='arc3,rad=0', ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=col, lw=lw, zorder=z,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0, linestyle=ls))


def formula_box(x, y, w, h, col, rows, size):
    c = C[col]
    rbox(x, y, w, h, c['edge'], c['box'], lw=1.2, r=5, z=2)
    gap = h / (len(rows) + 0.3)
    top = y + h / 2 + gap * (len(rows) - 1) / 2
    for k, s in enumerate(rows):
        txt(x + w / 2, top - k * gap, s, size=size)


def mark(x, y, ok, r=8.0):
    """A white check (ok) or cross in a filled circle."""
    ax.add_patch(Circle((x, y), r, facecolor=OURS_C if ok else ADAM_C, edgecolor='none', zorder=8))
    kw = dict(color='white', lw=2.2, zorder=9, solid_capstyle='round', solid_joinstyle='round')
    if ok:
        ax.plot([x - 0.45 * r, x - 0.1 * r, x + 0.5 * r], [y + 0.0 * r, y - 0.38 * r, y + 0.42 * r], **kw)
    else:
        a = 0.38 * r
        ax.plot([x - a, x + a], [y - a, y + a], **kw)
        ax.plot([x - a, x + a], [y + a, y - a], **kw)


def bell(c0, y0, sd, height, col, span=3.0, lw=1.6, ghost=None):
    """Gaussian density centered at c0 on the baseline y0, 1 sd = sd points; ghost: dashed outline only."""
    c = C[col]
    xs = np.linspace(-span, span, 161)
    px, py = c0 + xs * sd, y0 + height * np.exp(-xs ** 2 / 2)
    if ghost:
        ax.plot(px, py, color=ghost, lw=1.3, ls=(0, (3, 2)), zorder=4)
        return
    ax.add_patch(Polygon(np.c_[np.r_[px, px[::-1]], np.r_[py, np.full_like(py, y0)]], closed=True,
                         facecolor=c['l'], edgecolor='none', alpha=0.75, zorder=3))
    ax.plot(px, py, color=c['edge'], lw=lw, zorder=4)


# ================================================================== layout
PT, PB = 369.0, 30.0                       # panel tops and bottoms
PH = PT - PB
PW = [336.0, 262.0, 325.0]                 # panel widths
GAP = 22.0                                 # room for the arrows between the panels
X0 = (W - sum(PW) - 2 * GAP) / 2
PX = [X0 + sum(PW[:k]) + GAP * k for k in range(3)]
FB = (PB + 8.0, 28.0)                      # formula boxes: bottom and height, the same in every panel
YC = PT - 44.0                             # first content row (image captions, first subheading, tile labels)
FORMULA = [r'$R=\max\,\sigma_i\,/\,\min\,\sigma_i\approx{R:.0f}$',
           r'Adam: $\Delta\mu_i\approx\eta\;\Rightarrow\;\Delta\mu_i/\sigma_i\approx\eta/\sigma_i\in[0.04,\,10]$ sd',
           r'$\omega_i=\Delta\mu_i/\sigma_{ci},\;\;\beta_i=\Delta\lambda_i/\sigma_{ci},\;\;\epsilon_i=\Delta\log\sigma_{ci}$']
FS_FORM = np.floor(10 * min(fit_size([f.replace('{R:.0f}', '226')], PW[k] - 34, FS_MATH)
                           for k, f in enumerate(FORMULA))) / 10
HEAD = [('blue', '1', 'Pixels live on different scales', '(one MNIST component)'),
        ('orange', '2', 'Fixed units fail', '(Adam, standardized data)'),
        ('green', '3', 'StudentizedAdam', '(steps in the units of each component)')]
HS = min(1.0, min(PW[k] / header_width(*HEAD[k][2:]) for k in range(3)))   # 1 with Arial Narrow
SUBHEAD = [r'Adam: one raw step $\eta$, in sd of each pixel', 'Standardized data: one ruler per pixel']
FS_HEAD = fit_size(SUBHEAD, PW[1] - 46, FS_BODY, weight='bold')

# ------------------------------------------------------------------ panel 1: the units of one MNIST component
x, w = PX[0], PW[0]
panel(x, PB, w, PH, *HEAD[0], scale=HS)
D = np.load(os.path.join(HERE, '..', 'analysis', 'results', 'sigma_map.npz'))
sig, mean = D['sigma'], D['mean']
R_units = sig.max() / sig.min()
S_IMG, IG = 142.0, 18.0
ix = x + (w - 2 * S_IMG - IG) / 2
iy = YC - 9.0 - S_IMG
norm = LogNorm(vmin=1e-3, vmax=0.3)
ax.imshow(np.clip(mean, 0, 1), cmap='gray', vmin=0, vmax=1, extent=(ix, ix + S_IMG, iy, iy + S_IMG), zorder=3,
          interpolation='nearest')
ax.imshow(sig, cmap='viridis', norm=norm, extent=(ix + S_IMG + IG, ix + 2 * S_IMG + IG, iy, iy + S_IMG), zorder=3,
          interpolation='nearest')
for xx in (ix, ix + S_IMG + IG):
    ax.add_patch(Rectangle((xx, iy), S_IMG, S_IMG, fill=False, edgecolor=C['blue']['edge'], lw=1.4, zorder=4))
txt(ix + S_IMG / 2, YC, r'mean $\mu$', size=FS_BODY, color=SUB)
txt(ix + 1.5 * S_IMG + IG, YC, r'unique std. dev. $\sigma_i$, log scale', size=FS_BODY, color=SUB)

# histogram of the 784 unique standard deviations on the log color scale (doubles as the colorbar)
hx0, hx1 = ix, ix + 2 * S_IMG + IG
lo, hi = np.log10(1e-3), np.log10(0.3)
def hxpos(v):
    return hx0 + (hx1 - hx0) * (np.log10(v) - lo) / (hi - lo)
CB_Y, CB_H, HMAX = PB + 74.0, 7.0, 32.0
edges = np.linspace(lo, hi, 26)
counts, _ = np.histogram(np.log10(sig.ravel()), bins=edges)
cmap = mpl.colormaps['viridis']
for k, n in enumerate(counts):
    if n == 0:
        continue
    xa, xb = hxpos(10 ** edges[k]), hxpos(10 ** edges[k + 1])
    ax.add_patch(Rectangle((xa, CB_Y + CB_H), xb - xa, HMAX * n / counts.max(),
                           facecolor=cmap(norm(10 ** ((edges[k] + edges[k + 1]) / 2))), edgecolor='white', lw=0.6,
                           zorder=3))
grad = np.linspace(0, 1, 256)[None, :]
ax.imshow(grad, cmap='viridis', extent=(hx0, hx1, CB_Y, CB_Y + CB_H), zorder=3, aspect='auto')
ax.add_patch(Rectangle((hx0, CB_Y), hx1 - hx0, CB_H, fill=False, edgecolor=SUB, lw=0.8, zorder=4))
for v, lab in ((1e-3, '$10^{-3}$'), (1e-2, '$10^{-2}$'), (1e-1, '$10^{-1}$')):
    xx = hxpos(v)
    ax.plot([xx, xx], [CB_Y, CB_Y - 3.0], color=SUB, lw=0.8, zorder=4)
    txt(xx, CB_Y - 4.5, lab, size=FS_SMALL, color=SUB, va='top')
bg, st = edges[:-1] < -2.5, edges[:-1] >= -1.0                     # background and stroke bins
top_bg = CB_Y + CB_H + HMAX * counts[bg].max() / counts.max()
top_st = CB_Y + CB_H + HMAX * counts[st].max() / counts.max()
txt(hxpos(10 ** edges[1]) + 2, top_bg + 4, r'background $\sigma_i\approx10^{-3}$', ha='left', va='baseline')
txt(hx1, top_st + 4, r'stroke $\sigma_i\approx0.25$', ha='right', va='baseline')
formula_box(x + 8, FB[0], w - 16, FB[1], 'blue', [FORMULA[0].format(R=R_units)], FS_FORM)

# ------------------------------------------------------------------ panel 2: fixed units fail
x, w = PX[1], PW[1]
panel(x, PB, w, PH, *HEAD[1], scale=HS)
# (a) one raw step of Adam, measured in the standard deviations of a background and a stroke pixel
txt(x + 12, YC, SUBHEAD[0], size=FS_HEAD, weight='bold', ha='left')
mark(x + w - 18, YC, False)
SD, BHT = 7.5, 22.0                        # 1 sd = 7.5 pt on the standardized axis of each pixel; bell height
c0 = x + 121.0
for y0, lab, sl, adam_sd in ((YC - 60.0, 'background pixel', r'$\sigma_i\approx10^{-3}$', 10.0),
                             (YC - 106.0, 'stroke pixel', r'$\sigma_i\approx0.25$', 0.04)):
    ax.plot([c0 - 3 * SD - 6, x + w - 14], [y0, y0], color=INK, lw=0.9, zorder=4)
    bell(c0, y0, SD, BHT, 'gray')
    ax.plot([c0, c0], [y0, y0 + BHT], color='#9aa6b2', lw=0.8, ls=(0, (2, 1.6)), zorder=4)
    txt(x + 12, y0 + 15.0, lab, ha='left')
    txt(x + 12, y0 + 1.0, sl, ha='left', color=SUB)
    ya = y0 + BHT + 7.0
    if adam_sd >= 1:
        bell(c0 + adam_sd * SD, y0, SD, BHT, 'gray', ghost=ADAM_C)       # where the step puts the mean
        arrow((c0, ya), (c0 + adam_sd * SD, ya), col=ADAM_C, lw=2.2, ms=12)
        txt(c0 + adam_sd * SD + 5, ya, f'{adam_sd:.0f} sd', color=ADAM_C, ha='left')
    else:
        ax.add_patch(Circle((c0 + adam_sd * SD, ya), 2.6, facecolor=ADAM_C, edgecolor='none', zorder=7))
        txt(c0 + 7, ya, f'{adam_sd:g} sd', color=ADAM_C, ha='left')
# (b) standardized data: one fixed ruler per pixel, shared by every component
yh = YC - 138.0
txt(x + 12, yh, SUBHEAD[1], size=FS_HEAD, weight='bold', ha='left')
mark(x + w - 18, yh, False)
yr = yh - 62.0                             # the ruler: one unit of the standardized pixel per tick
TICK = 11.0
cA, cB = x + 70.0, x + 70.0 + 10 * TICK
ax.plot([x + 14, x + w - 14], [yr, yr], color=INK, lw=0.9, zorder=4)
for k in range(-30, 31):
    xx = cA + k * TICK
    if x + 14 <= xx <= x + w - 14:
        ax.plot([xx, xx], [yr, yr - 4.5], color=INK, lw=0.9, zorder=4)
bell(cA, yr, 2.6, 34.0, COMP['A'])
bell(cB, yr, 19.0, 34.0, COMP['B'])
for cc, comp, role, verdict in ((cA, 'A', 'background', 'ruler too coarse'), (cB, 'B', 'stroke', 'ruler too fine')):
    txt(cc, yr - 16.0, f'{role} in {comp}', color=C[COMP[comp]]['title'])
    txt(cc, yr - 31.0, verdict, color=SUB)
formula_box(x + 8, FB[0], w - 16, FB[1], 'orange', [FORMULA[1]], FS_FORM)

# ------------------------------------------------------------------ panel 3: StudentizedAdam
x, w = PX[2], PW[2]
panel(x, PB, w, PH, *HEAD[2], scale=HS)
# the step of component c: unit-free Adam directions u, scaled by the unique standard deviations of c
TH = 42.0
ty = YC - 9.5 - TH
mid = ty + TH / 2
ys = ty - 8.5                              # shapes below the tiles
lhs = [r'$\Delta\mu_c\propto$', r'$\Delta\Lambda_c\propto$']
lw1, lw2 = [text_width(s_, FS_MATH) for s_ in lhs]
row_w = lw1 + 6 + 9 + 16 + 9 + 16 + 35 + 5 + 7 + 24 + lw2 + 6 + 9 + 3 + 28
gx = x + (w - row_w) / 2
txt(gx, mid, lhs[0], size=FS_MATH, ha='left'); gx += lw1 + 6
sigma_col(gx, ty, 9, TH, 6, r'$\sigma_c$', '$d$'); gx += 9
txt(gx + 8, mid, r'$\odot$', size=FS_MATH + 1); gx += 16
tile(gx, ty, 9, TH, 6, 1, 'purple', r'$u_\omega$', '$d$'); gx += 9
txt(gx + 8, mid, '$+$', size=FS_MATH + 1); gx += 16
tile(gx, ty, 35, TH, 6, 5, 'blue', r'$\Lambda_c$', r'$d\times k$', pat=1); gx += 35 + 5
tile(gx, mid - 10.5, 7, 21, 3, 1, 'purple', None, None, pat=2)
txt(gx + 3.5, ty + TH + 9.5, r'$u_\zeta$', size=FS_MATH)
txt(gx + 3.5, ys, '$k$', size=FS_SMALL, color=SUB); gx += 7
ax.plot([gx + 12, gx + 12], [ty - 4, ty + TH + 4], color=C['green']['l'], lw=1.2, zorder=3); gx += 24
txt(gx, mid, lhs[1], size=FS_MATH, ha='left'); gx += lw2 + 6
sigma_col(gx, ty, 9, TH, 6, r'$S_c$', '$d$'); gx += 9 + 3
tile(gx, ty, 28, TH, 6, 4, 'purple', r'$u_\beta$', r'$d\times k$', pat=1); gx += 28
# two round valleys: in the studentized coordinates of either component, equal steps go straight to the optimum
vy = YC - 113.0
for vx, comp, start in ((x + w / 2 - 70.0, 'A', (-38.0, 30.0)), (x + w / 2 + 70.0, 'B', (38.0, 30.0))):
    c = C[COMP[comp]]
    for rr, lw_, al in ((29.0, 2.0, 1.0), (19.5, 1.4, 0.75), (10.0, 1.4, 0.75)):
        ax.add_patch(Circle((vx, vy), rr, facecolor='none', edgecolor=c['edge'], lw=lw_, alpha=al, zorder=4))
    ax.plot(vx, vy, marker='*', ms=11, color=c['edge'], mec='white', mew=0.8, zorder=6)
    s0 = np.array([vx + start[0], vy + start[1]]); v = np.array([vx, vy]) - s0
    L = np.linalg.norm(v); u = v / L; stp = (L - 4.0) / 3
    pts = [s0 + u * stp * i for i in range(4)]
    for i in range(3):
        arrow(pts[i], pts[i + 1], col=OURS_C, lw=2.2, ms=11, z=8)
    ax.plot(*pts[0], 'o', ms=6.5, color='white', mec=OURS_C, mew=1.8, zorder=9)
    txt(vx, vy - 43.0, f'component {comp}', color=c['title'], weight='bold')
txt(x + w / 2, vy + 7.5, 'loss contours', color=SUB)
txt(x + w / 2, vy - 7.5, r'in units of $\sigma_c$', color=SUB)
for k, s_ in enumerate([r'Fisher information depends on $B=S^{-1}\Lambda$ only',
                        'EM is unit-step descent in the same coordinates',
                        r'commutes with every rescaling $x\mapsto Dx+c$']):
    yy = PB + 111.0 - k * 22.0
    mark(x + 20, yy, True)
    txt(x + 34, yy, s_, ha='left')
formula_box(x + 8, FB[0], w - 16, FB[1], 'green', [FORMULA[2]], FS_FORM)

# ------------------------------------------------------------------ arrows between the panels
for k in range(2):
    x0, x1 = PX[k] + PW[k], PX[k + 1]
    arrow((x0 + 2.0, iy + S_IMG / 2), (x1 - 2.0, iy + S_IMG / 2), col=C['blue']['edge'], lw=3.4, ms=17)

# ------------------------------------------------------------------ legend
LY = 14.0
items = [('tile', 'blue', r'parameters $\mu,\Lambda$'), ('tile', 'green', r'unique std. dev. $\sigma$'),
         ('tile', 'purple', r'unit-free Adam direction $u$'), ('arrow', ADAM_C, 'raw step (Adam)'),
         ('arrow', OURS_C, 'studentized step')]
texts, widths = [], []
for kind, col, lab in items:
    t = txt(0, LY, lab, size=FS_BODY, ha='left')
    texts.append(t); widths.append(width_pt(t))
KEY = {'tile': 13.0, 'arrow': 24.0}
total = sum(KEY[k] + 6 + wd for (k, _, _), wd in zip(items, widths)) + 26 * (len(items) - 1)
lx = (W - total) / 2
for (kind, col, lab), t, wd in zip(items, texts, widths):
    if kind == 'tile':
        tile(lx, LY - 6.5, 13.0, 13.0, 2, 2, col)
    else:
        arrow((lx, LY), (lx + KEY['arrow'], LY), col=col, lw=2.2, ms=11)
    t.set_position((lx + KEY[kind] + 6, LY)); lx += KEY[kind] + 6 + wd + 26

fig.savefig(os.path.join(HERE, 'studentizedadam_intuition.png'), dpi=DPI, facecolor='white')
print('saved', os.path.join(HERE, 'studentizedadam_intuition.png'))
