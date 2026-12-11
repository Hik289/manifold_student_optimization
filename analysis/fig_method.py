"""Figure 1: one StudentizedAdam iteration on a factor-analyzer component (vector PDF with live text).

Top row: the update of Algorithm 1 (the component, the frame gradient, moments in the uniqueness frame, the step
in units of the current uniquenesses). Bottom row: the units of one fitted MNIST component, what one step of Adam
and of StudentizedAdam means for a background and a stroke pixel, and the guarantees of Section 4.
Coordinates are in points of the printed figure (6.75 in wide).
Run from analysis/:  python3 fig_method.py
"""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon
from matplotlib.colors import LogNorm

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial Narrow', 'Liberation Sans Narrow', 'Arial', 'Liberation Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
})
W, H = 486.0, 214.0          # points (6.75 in x 2.97 in)

C = {   # border, title, panel fill, inner box fill, tile dark/mid/light
    'blue':   dict(edge='#2c6fd6', title='#1d4fae', fill='#f1f6fe', box='#ffffff', d='#3f86e4', m='#7fb0ef', l='#c3dbf8'),
    'orange': dict(edge='#e2801e', title='#b65e09', fill='#fff6ec', box='#ffffff', d='#ee8a2a', m='#f6b26b', l='#fcdcb6'),
    'green':  dict(edge='#2c9e5c', title='#1d7a43', fill='#eff9f3', box='#ffffff', d='#33a866', m='#79cb9a', l='#c4ead3'),
    'purple': dict(edge='#8a4fd0', title='#6a2fb0', fill='#f7f1fd', box='#ffffff', d='#9b62dd', m='#bf9aea', l='#e3d3f7'),
    'gray':   dict(edge='#8f99a4', title='#3f4954', fill='#f5f6f8', box='#ffffff', d='#8c96a0', m='#b8c0c8', l='#dfe3e7'),
}
INK = '#1b1f24'
SUB = '#5b6570'
ADAM_C, OURS_C = '#c0392b', '#2c9e5c'

fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
R = fig.canvas.get_renderer()


def rbox(x, y, w, h, edge, fill, lw=0.9, r=3.5, ls='-', z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=fill,
                                edgecolor=edge, lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=6.6, color=INK, ha='center', va='center', weight='normal', z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def width_pt(t):
    bb = t.get_window_extent(renderer=R)
    return bb.width * 72 / fig.dpi


def fit_size(strings, maxw, start):
    """Largest font size <= start at which every string is at most maxw points wide."""
    widest = 0.0
    for s_ in strings:
        t = txt(-500, -500, s_, size=10.0)
        widest = max(widest, width_pt(t)); t.remove()
    return min(start, 10.0 * maxw / widest)


def panel(x, y, w, h, col, title, badge=None, second=None):
    """Rounded panel with a bold colored title, an optional step badge and a gray second line."""
    c = C[col]
    rbox(x, y, w, h, c['edge'], c['fill'], lw=1.0, r=4)
    tx = x + 5
    if badge is not None:
        ax.add_patch(Circle((x + 9.2, y + h - 8.6), 4.7, facecolor=c['edge'], edgecolor='none', zorder=5))
        txt(x + 9.2, y + h - 8.7, badge, size=6.6, color='white', weight='bold')
        tx = x + 16.8
    txt(tx, y + h - 8.4, title, size=fit_size([title], w - (tx - x) - 4, 8.4), color=c['title'], ha='left',
        weight='bold')
    if second:
        txt(x + 5, y + h - 17.6, second, size=fit_size([second], w - 9, 6.1), color=SUB, ha='left')


def tile(x, y, w, h, rows, cols, col, label=None, shape=None, pat=0, lsize=6.9, ldy=4.8, shades=None):
    """Matrix tile: a grid of shaded cells with an optional label above and a shape below."""
    c = C[col]
    shades = shades or [c['d'], c['m'], c['l']]
    dx, dy = w / cols, h / rows
    for i in range(rows):
        for j in range(cols):
            k = (2 * i + j + pat + (i * j) % 2) % len(shades)
            ax.add_patch(Rectangle((x + j * dx, y + h - (i + 1) * dy), dx, dy, facecolor=shades[k],
                                   edgecolor='white', lw=0.45, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=c['edge'], lw=0.7, zorder=4))
    if label:
        txt(x + w / 2, y + h + ldy, label, size=lsize)
    if shape:
        txt(x + w / 2, y - 4.0, shape, size=5.8, color=SUB)


def sigma_col(x, y, w, h, rows, label=None, lsize=6.4, ldy=4.8):
    """Column of unique standard deviations: green cells whose shade follows a fixed pattern of sizes."""
    shades = ['#d7f0e0', '#33a866', '#e9f7ef', '#79cb9a', '#1d7a43', '#c4ead3']
    tile(x, y, w, h, rows, 1, 'green', label, None, lsize=lsize, ldy=ldy, shades=shades)


def arrow(p, q, col='#2c6fd6', lw=1.3, ms=7, z=7, conn='arc3,rad=0', ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=col, lw=lw, zorder=z,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0, linestyle=ls))


def formula_box(x, y, w, h, col, rows, size=6.7, gap=None):
    c = C[col]
    size = fit_size(rows, w - 5, size)
    rbox(x, y, w, h, c['edge'], c['box'], lw=0.6, r=2.5, z=2)
    n = len(rows)
    gap = gap or h / (n + 0.3)
    top = y + h / 2 + gap * (n - 1) / 2
    for k, s in enumerate(rows):
        txt(x + w / 2, top - k * gap, s, size=size)


# ================================================================== top row: the update
TY, TH = 106.0, 104.0
PW = [100.0, 126.0, 112.0, 116.0]          # card widths; gaps of 8 pt
PX = [6.0 + sum(PW[:k]) + 8.0 * k for k in range(4)]
TILE_Y = TY + 48.0            # bottom of the tiles in the top row
BOX = (TY + 4.0, 35.0)        # formula boxes: y and height
mid = TILE_Y + 12

# panel 0: the component
x, w = PX[0], PW[0]
panel(x, TY, w, TH, 'blue', 'Factor-analyzer component', second='mean, loadings, log unique std. dev.')
tile(x + 8, TILE_Y, 7, 24, 6, 1, 'blue', '$\\mu$', '$d$', lsize=6.6)
tile(x + 24, TILE_Y, 30, 24, 6, 5, 'blue', '$\\Lambda$', '$d\\times k$', pat=1, lsize=6.6)
sigma_col(x + 63, TILE_Y, 7, 24, 6, '$\\sigma\\!=\\!e^{e}$', lsize=6.4)
txt(x + 63 + 3.5, TILE_Y - 4.0, '$d$', size=5.8, color=SUB)
txt(x + 84, mid + 3.0, '$h_i^2$', size=6.6, color=C['green']['title'])
txt(x + 84, mid - 5.0, 'per pixel', size=5.4, color=SUB)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'blue', [
    '$x=\\mu+\\Lambda z+S\\varepsilon,\\;\\;S=\\mathrm{diag}(\\sigma)$',
    '$B=S^{-1}\\Lambda,\\;\\;M=B^{\\top}B$',
    '$h_i^2=\\Vert b_i\\Vert^2/(1+\\Vert b_i\\Vert^2)$'], size=6.5)

# panel 1: frame gradient
x, w = PX[1], PW[1]
panel(x, TY, w, TH, 'orange', 'Frame gradient', badge='1', second='Algorithm 1, line 4')
sigma_col(x + 6, TILE_Y, 6, 24, 6, '$\\sigma$', lsize=6.3)
txt(x + 16.0, mid, '$\\odot$', size=7.5)
tile(x + 20, TILE_Y, 6, 24, 6, 1, 'orange', '$g_\\mu$', None, lsize=6.3)
txt(x + 30.5, mid, '$=$', size=7.5)
tile(x + 35, TILE_Y, 6, 24, 6, 1, 'orange', '$\\hat g_\\omega$', None, pat=1, lsize=6.3)
ax.plot([x + 47.5, x + 47.5], [TILE_Y - 2, TILE_Y + 28], color='#e8c9a6', lw=0.6, zorder=3)
sigma_col(x + 53, TILE_Y, 6, 24, 6, '$S$', lsize=6.3)
tile(x + 61, TILE_Y, 24, 24, 6, 4, 'orange', '$g_\\Lambda$', None, pat=2, lsize=6.3)
txt(x + 89.5, mid, '$=$', size=7.5)
tile(x + 94, TILE_Y, 24, 24, 6, 4, 'orange', '$\\hat g_\\beta$', None, pat=1, lsize=6.3)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'orange', [
    '$\\hat g_\\omega=\\sigma\\odot g_\\mu,\\;\\;\\hat g_\\zeta=\\Lambda^{\\top}g_\\mu$',
    '$\\hat g_\\beta=S\\,g_\\Lambda,\\;\\;\\hat g_\\epsilon=g_e$',
    'gradients in units of $\\sigma_i$'], size=6.5)

# panel 2: moments in the uniqueness frame
x, w = PX[2], PW[2]
panel(x, TY, w, TH, 'blue', 'Studentized moments', badge='2', second='Algorithm 1, lines 5–6, every block $b$')
tile(x + 8, TILE_Y, 18, 24, 6, 3, 'blue', '$m_b$', None, lsize=6.3)
txt(x + 31.0, mid, '$+$', size=8)
tile(x + 36, TILE_Y, 18, 24, 6, 3, 'orange', '$\\hat g_b$', None, pat=1, lsize=6.3)
txt(x + 59.0, mid, '$\\to$', size=8)
tile(x + 64, TILE_Y, 18, 24, 6, 3, 'blue', '$m_b,v_b$', None, pat=2, lsize=6.3)
txt(x + 96.0, mid + 4.0, '$b=\\omega,\\zeta,$', size=5.8, color=SUB)
txt(x + 96.0, mid - 4.0, '$\\beta,\\epsilon$', size=5.8, color=SUB)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'blue', [
    '$m_b=\\beta_1m_b+(1-\\beta_1)\\,\\hat g_b$',
    '$v_b=\\beta_2v_b+(1-\\beta_2)\\,\\hat g_b^{\\,2}$',
    '$u_b=\\hat m_b\\,/\\,(\\sqrt{\\hat v_b}+ϵ_0)$'], size=6.5)

# panel 3: the step in units of the current uniquenesses
x, w = PX[3], PW[3]
panel(x, TY, w, TH, 'purple', 'Studentized step', badge='3', second='Algorithm 1, lines 7–9, in units of $\\sigma_i$')
sigma_col(x + 6, TILE_Y, 6, 24, 6, '$\\sigma$', lsize=6.3)
txt(x + 16.0, mid, '$\\odot$', size=7.5)
tile(x + 20, TILE_Y, 6, 24, 6, 1, 'purple', '$u_\\omega$', None, lsize=6.3)
txt(x + 30.0, mid, '$+$', size=7.5)
tile(x + 34, TILE_Y, 18, 24, 6, 3, 'blue', '$\\Lambda$', None, pat=1, lsize=6.3)
tile(x + 54, mid - 6, 5, 12, 3, 1, 'purple', None, None, pat=2)
txt(x + 56.5, mid + 10.5, '$u_\\zeta$', size=6.3)
ax.plot([x + 64.5, x + 64.5], [TILE_Y - 2, TILE_Y + 28], color='#d9c6ef', lw=0.6, zorder=3)
sigma_col(x + 70, TILE_Y, 6, 24, 6, '$S$', lsize=6.3)
tile(x + 78, TILE_Y, 24, 24, 6, 4, 'purple', '$u_\\beta$', None, pat=1, lsize=6.3)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'purple', [
    '$\\mu\\leftarrow\\mu-\\eta\\,(\\sigma\\odot u_\\omega+\\Lambda u_\\zeta)$',
    '$\\Lambda\\leftarrow\\Lambda-\\eta\\,S\\,u_\\beta$',
    '$e\\leftarrow e-\\eta\\,u_\\epsilon$'], size=6.5)

# arrows between the top panels
for k in range(3):
    x0 = PX[k] + PW[k]; x1 = PX[k + 1]
    arrow((x0 + 0.6, TILE_Y + 12), (x1 - 0.6, TILE_Y + 12), col='#2c6fd6', lw=1.6, ms=8)

# ================================================================== bottom row
BY, BH = 26.0, 72.0

# B1: the units of one fitted MNIST component
x, w = 6.0, 150.0
D = np.load('results/sigma_map.npz')
sig, mean = D['sigma'], D['mean']
R_units = sig.max() / sig.min()
panel(x, BY, w, BH, 'green', 'Units of one MNIST component',
      second=f'unique standard deviations span a ratio $R\\approx{R_units:.0f}$')
S_IMG = 38.0
ax.imshow(np.clip(mean, 0, 1), cmap='gray', extent=(x + 6, x + 6 + S_IMG, BY + 5, BY + 5 + S_IMG), zorder=3,
          interpolation='nearest', vmin=0, vmax=1)
norm = LogNorm(vmin=1e-3, vmax=0.3)
im = ax.imshow(sig, cmap='viridis', norm=norm, extent=(x + 50, x + 50 + S_IMG, BY + 5, BY + 5 + S_IMG), zorder=3,
               interpolation='nearest')
for xx in (x + 6, x + 50):
    ax.add_patch(Rectangle((xx, BY + 5), S_IMG, S_IMG, fill=False, edgecolor=C['green']['edge'], lw=0.7, zorder=4))
txt(x + 6 + S_IMG / 2, BY + 5 + S_IMG + 4.0, 'mean $\\mu$', size=5.9, color=SUB)
txt(x + 50 + S_IMG / 2, BY + 5 + S_IMG + 4.0, '$\\sigma_i$, log scale', size=5.9, color=SUB)
# colorbar
cbx, cbw = x + 94, 4.5
grad = np.linspace(0, 1, 64)[:, None]
ax.imshow(grad, cmap='viridis', extent=(cbx, cbx + cbw, BY + 5, BY + 5 + S_IMG), zorder=3, origin='lower', aspect='auto')
ax.add_patch(Rectangle((cbx, BY + 5), cbw, S_IMG, fill=False, edgecolor=SUB, lw=0.5, zorder=4))
for v, lab in ((1e-3, '$10^{-3}$'), (1e-2, '$10^{-2}$'), (1e-1, '$10^{-1}$')):
    yy = BY + 5 + S_IMG * (np.log10(v) - np.log10(1e-3)) / (np.log10(0.3) - np.log10(1e-3))
    ax.plot([cbx + cbw, cbx + cbw + 1.5], [yy, yy], color=SUB, lw=0.5, zorder=4)
    txt(cbx + cbw + 2.5, yy, lab, size=5.6, color=SUB, ha='left')
txt(x + 117, BY + 1.0 + S_IMG, 'stroke', size=5.6, color='#1d7a43', ha='left')
txt(x + 117, BY + 12.0, 'back-', size=5.6, color='#1d7a43', ha='left')
txt(x + 117, BY + 6.5, 'ground', size=5.6, color='#1d7a43', ha='left')

# B2: one step for a background and a stroke pixel
x, w = 162.0, 176.0
panel(x, BY, w, BH, 'blue', 'One step, in standard deviations')
lx = x + 5
for col_, lab_ in ((ADAM_C, 'Adam: $\\eta$ raw $=\\eta/\\sigma_i$ sd'), (OURS_C, 'StudentizedAdam: $\\eta$ sd')):
    arrow((lx, BY + 54.4), (lx + 8.5, BY + 54.4), col=col_, lw=1.0, ms=4.2)
    t = txt(lx + 10.5, BY + 54.4, lab_, size=5.9, color=col_, ha='left')
    lx += 10.5 + width_pt(t) + 9.0
GX0, SD = x + 50.0, 7.0          # standardized axis of each pixel: 1 sd = 7 pt; the density spans +-3 sd
rows = [(BY + 28.0, 'background pixel', '$\\sigma_i=10^{-3}$', 10.0), (BY + 3.5, 'stroke pixel', '$\\sigma_i=0.25$', 0.04)]
for y0, lab, sl, adam_sd in rows:
    xs = np.linspace(-3, 3, 121)
    ys = np.exp(-xs ** 2 / 2)
    px = GX0 + (xs + 3) * SD
    py = y0 + 11.0 * ys
    ax.add_patch(Polygon(np.c_[np.r_[px, px[::-1]], np.r_[py, np.full_like(py, y0)]], closed=True,
                         facecolor='#dfe9fb', edgecolor='none', zorder=3))
    ax.plot(px, py, color=C['blue']['edge'], lw=0.8, zorder=4)
    ax.plot([GX0 - 2, GX0 + 6 * SD + 74], [y0, y0], color=INK, lw=0.5, zorder=4)
    c0 = GX0 + 3 * SD
    ax.plot([c0, c0], [y0, y0 + 11.0], color='#9aa6b2', lw=0.4, ls=(0, (1.5, 1.2)), zorder=4)
    txt(x + 5, y0 + 9.0, lab, size=6.0, ha='left')
    txt(x + 5, y0 + 2.8, sl, size=6.0, ha='left', color=SUB)
    if adam_sd >= 1:
        la = adam_sd * SD
        arrow((c0, y0 + 13.6), (c0 + la, y0 + 13.6), col=ADAM_C, lw=1.0, ms=4.5)
        txt(c0 + la + 1.8, y0 + 13.6, f'{adam_sd:.0f} sd', size=5.8, color=ADAM_C, ha='left')
    else:
        ax.add_patch(Circle((c0 + 0.9, y0 + 13.6), 1.0, color=ADAM_C, zorder=7))
        txt(c0 + 3.8, y0 + 13.6, f'{adam_sd:g} sd', size=5.8, color=ADAM_C, ha='left')
    arrow((c0, y0 + 17.6), (c0 + 1.5 * SD, y0 + 17.6), col=OURS_C, lw=1.0, ms=4.5)

# B3: guarantees
x, w = 344.0, 136.0
panel(x, BY, w, BH, 'gray', 'What the analysis guarantees', second='proved in Section 4 and the appendix')
grows = [
    ('unit-free', 'information depends on $B$ only'),
    ('EM', 'unit-step studentized descent'),
    ('equivariant', 'commutes with $x\\mapsto Dx+c$'),
    ('step counts', 'raw $\\Omega(R)$, studentized $O(1)$'),
    ('rate', '$O(\\log T/\\sqrt{T})$, unit-free'),
]
rbox(x + 4, BY + 5.0, w - 8, 42.0, C['gray']['edge'], '#ffffff', lw=0.6, r=2.5, z=2)
gs = fit_size([r_[1] for r_ in grows], w - 47.0 - 8, 6.4)
for k, (a, b) in enumerate(grows):
    yy = BY + 41.2 - k * 8.15
    ax.add_patch(Circle((x + 9.0, yy), 1.5, color='#2c9e5c', zorder=5))
    txt(x + 12.5, yy, a, size=5.9, color=SUB, ha='left')
    txt(x + 47.0, yy, b, size=gs, ha='left')

# ================================================================== leaders: each bottom card explains a top step
for xc, col in ((PX[0] + PW[0] / 2, 'green'), (PX[1] + PW[1] / 2 + 30, 'blue'), (PX[3] + PW[3] / 2 + 10, 'gray')):
    arrow((xc, BY + BH + 0.2), (xc, TY - 0.2), col=C[col]['edge'], lw=1.1, ms=5.2)

# ================================================================== next-iteration loop
LOOP = C['purple']['edge']
lyb = 17.0
xr, xl = W - 2.0, 2.0
ax.plot([PX[3] + PW[3], xr, xr, xl, xl], [TY + 70, TY + 70, lyb, lyb, TY + 70], color=LOOP, lw=1.1,
        zorder=1, solid_joinstyle='round')
arrow((xl, TY + 70), (PX[0] + 0.2, TY + 70), col=LOOP, lw=1.1, ms=5)
lab = txt(W / 2, lyb, 'next iteration:  $\\theta_t\\leftarrow\\theta_{t+1}$, moments kept in studentized coordinates',
          size=6.3, color=LOOP, z=9)
lw_ = width_pt(lab)
rbox(W / 2 - lw_ / 2 - 4, lyb - 4.3, lw_ + 8, 8.6, LOOP, '#ffffff', lw=0.6, r=2.0, z=8)

# ================================================================== legend
items = [('blue', 'parameters and moments'), ('orange', 'gradient'), ('green', 'unique std. dev. $\\sigma$'),
         ('purple', 'step'), ('gray', 'guarantees')]
texts, widths = [], []
for col, labtxt in items:
    t = txt(0, 0, labtxt, size=6.4, ha='left')
    texts.append(t); widths.append(width_pt(t))
arrow_w = 15 + 3 + width_pt(txt(-100, -100, 'computation', size=6.4, ha='left'))
total = sum(8 + 3 + wd for wd in widths) + arrow_w + 14 * len(items)
lx = (W - total) / 2
ly = 6.0
for (col, labtxt), t, wd in zip(items, texts, widths):
    tile(lx, ly - 3.6, 7.2, 7.2, 2, 2, col)
    t.set_position((lx + 10.0, ly)); lx += 10.0 + wd + 14
ax.add_patch(FancyArrowPatch((lx, ly), (lx + 15, ly), arrowstyle='-|>', mutation_scale=6, color='#2c6fd6', lw=1.2,
                             shrinkA=0, shrinkB=0))
txt(lx + 18, ly, 'computation', size=6.4, ha='left')

fig.savefig('out/fig_method.pdf')
fig.savefig('out/fig_method.png', dpi=300)
print('saved')
