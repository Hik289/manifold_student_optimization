"""Shared plotting style for all data figures (Times/STIX, exact print widths)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)

NAME = {
    'ours': r'\our{} (ours)',
    'adam': 'Adam',
    'rmsprop': 'RMSprop',
    'sgdm': 'SGD (Nesterov)',
    'lion': 'Lion',
    'adam_std': 'Adam, standardized data',
    'oem': 'Online EM',
    'em': 'EM (full batch)',
    'ours_unique': r'no factor directions ($\zeta=0$)',
    'ours_data': r'data units instead of $\sigma$',
    'ours_row': 'rotation-invariant second moments',
    'ours_tau': r'partial units $\tau$',
    'ours_lf': 'with latent mixing',
}
MPL_NAME = {k: v.replace(r'\our{}', 'StudentizedAdam') for k, v in NAME.items()}
MPL_NAME['ours_lf'] = 'StudentizedAdam, latent mixing'
# categorical colors: validated palette (fixed order, adjacent pairs pass the CVD and normal-vision checks);
# SGD is a neutral gray, the variants of ours are shades of its green
COLOR = {
    'sgdm': '#9a9a9a', 'lion': '#f2a600', 'rmsprop': '#00b894', 'adam': '#f47230', 'adam_std': '#257de0',
    'oem': '#ee7fac', 'em': '#6a4ce2', 'ours': '#008a17',
    'ours_unique': '#7cc68d', 'ours_data': '#84b9f3', 'ours_lf': '#0b4d18', 'ours_row': '#3aa35f', 'ours_tau': '#2d7d46',
}
ORDER = ['sgdm', 'lion', 'rmsprop', 'adam', 'adam_std', 'oem', 'em', 'ours_unique', 'ours_data', 'ours_row', 'ours_tau',
         'ours_lf', 'ours']
BASELINES = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'em', 'oem']
DATASETS = [('mnist', 'MNIST'), ('fmnist', 'Fashion'), ('kmnist', 'KMNIST'), ('usps', 'USPS'),
            ('cifar10g', 'CIFAR-10'), ('svhng', 'SVHN')]


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01, 'pdf.fonttype': 42,
        'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': 0.45,
        'axes.edgecolor': '#4a4a4a', 'xtick.color': '#4a4a4a', 'ytick.color': '#4a4a4a', 'axes.labelcolor': '#222222',
    })


def panel_label(ax, s):
    ax.set_title(s, loc='left', fontweight='bold', pad=3)


def fit_and_save(fig, stem, width, height, relayout=None, tol=5e-4, iters=14, dpi=200):
    """Resize the canvas until the tight bounding box of the drawing is width x height inches (the size at
    which the paper includes the figure), so that it is placed at scale one and its fonts print at their
    nominal size; then save out/<stem>.pdf and .png."""
    pad = mpl.rcParams['savefig.pad_inches']
    w, h = fig.get_size_inches()
    for _ in range(iters):
        fig.set_size_inches(w, h)
        if relayout is not None:
            relayout(fig)
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        bw, bh = bb.width + 2 * pad, bb.height + 2 * pad
        if abs(bw - width) < tol and abs(bh - height) < tol:
            break
        w += width - bw
        h += height - bh
    fig.savefig(f'out/{stem}.pdf')
    fig.savefig(f'out/{stem}.png', dpi=dpi)
    return bw, bh
