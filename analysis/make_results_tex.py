"""Results table rows and number macros for the paper, from the raw JSONs in results/raw/final.

Every entry is the test negative log-likelihood in bits per dimension (bpd) at the epoch with the best validation
likelihood, one run per method and data set. Writes
  out/results_table_rows.tex   rows of Table 2 (methods x data sets)
  out/results_table_cols.tex   column heads
  out/results_macros.tex       numbers quoted in the text
Run from analysis/:  python3 make_results_tex.py
"""
import json, math, os
import runlog
from style import NAME, BASELINES, DATASETS

RAW = 'results/raw/final'
OUT = 'out'
LOG2, LOG256 = math.log(2.0), math.log(256.0)
GROUPS = [('otherbg', ['adam', 'rmsprop', 'lion', 'sgdm']), ('zebrabg', ['adam_std', 'oem', 'em']), ('oursbg', ['ours'])]


def bpd(nats):
    return (nats + LOG256) / LOG2


def load(tag, ds, m):
    p = f'{RAW}/{tag}/{ds}/{m}.json'
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    run = runlog.read(p)                     # divergence: first non-finite evaluation or one above the floor bound
    b = run['best']
    if b is None:
        return dict(bpd=None, status=run['status'], ep=None, val=None, done=True, r=r)
    return dict(bpd=bpd(b['test']), val=bpd(b['val']), train=bpd(b['train']), status=run['status'], ep=b['ep'],
                last=r['hist'][-1]['ep'] if r['hist'] else 0, r=r)


def collect(tag='main', methods=None):
    methods = methods or [m for _, g in GROUPS for m in g]
    return {(ds, m): load(tag, ds, m) for ds, _ in DATASETS for m in methods}


def cell(v, best):
    if v is None:
        return '--'
    if v['bpd'] is None:
        return '\\textit{diverged}'
    s = f"{v['bpd']:.3f}"
    if best is not None and abs(v['bpd'] - best) < 5e-4:
        s = f'\\textbf{{{s}}}'
    if v['status'].startswith('diverged'):
        s += '$^{\\ddagger}$'
    return s


GRAD = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std']     # gradient-based optimizers
EMT = ['em', 'oem']                                         # EM-type methods (closed-form M-steps)


def gains(res, base_methods=BASELINES):
    """Relative reduction of test bpd of ours against the best of base_methods, per data set."""
    out = {}
    for ds, _ in DATASETS:
        o = res.get((ds, 'ours'))
        base = [res[(ds, m)]['bpd'] for m in base_methods if res.get((ds, m)) and res[(ds, m)]['bpd'] is not None]
        if o is None or o['bpd'] is None or not base:
            out[ds] = None
            continue
        b = min(base)
        best_m = [m for m in base_methods if res.get((ds, m)) and res[(ds, m)]['bpd'] == b][0]
        out[ds] = dict(gain=100 * (b - o['bpd']) / b, base=b, base_m=best_m, ours=o['bpd'])
    return out


def time_to_target(ds):
    """Epoch at which ours first reaches the best validation bpd of the best other gradient method, and the epoch at
    which that method attained it (evaluations at epochs 1, 5, 20, 40, ...)."""
    best = None
    for m in GRAD:
        v = load('main', ds, m)
        if v is None or v['val'] is None:
            continue
        h = [(x['ep'], bpd(x['val'])) for x in v['r']['hist'] if x.get('val') is not None and math.isfinite(x['val'])]
        b = min(h, key=lambda t: t[1])
        if best is None or b[1] < best[1]:
            best = (m, b[1], b[0])
    o = load('main', ds, 'ours')
    if best is None or o is None:
        return None
    h = [(x['ep'], bpd(x['val'])) for x in o['r']['hist'] if x.get('val') is not None and math.isfinite(x['val'])]
    reach = [e for e, v in h if v <= best[1] + 1e-12]
    return dict(base=best[0], target=best[1], base_ep=best[2], ours_ep=reach[0] if reach else None)


ABL = [('ours', r'\our{}'), ('ours_unique', r'without directions $\zeta$'),
       ('ours_data', r'fixed data units'), ('ours_row', r'rotation-inv.\ moments'),
       ('ours_tau', r'partial units $\tau$')]
ABL_SETS = [('mnist', 'final/ablation'), ('fmnist', 'final/ablation'), ('kmnist', 'v2_kmeans/ablation'),
            ('cifar10g', 'v2_kmeans/ablation')]   # MNIST/Fashion: first round; KMNIST/CIFAR-10: second round


def ablation_rows():
    """Rows of the ablation table (MNIST, Fashion-MNIST, KMNIST, CIFAR-10 gray): first row the test bpd of ours (run of
    Table 2), then the relative change of every variant against it (positive: worse); more than 3% worse in red.
    Returns macros \\AblData<Set> (change of the data-units variant, percent)."""
    rows, mac = [], []
    ref = {ds: load('main', ds, 'ours') for ds, _ in ABL_SETS}
    key = {'mnist': 'Mnist', 'fmnist': 'Fmnist', 'kmnist': 'Kmnist', 'cifar10g': 'CifarG'}
    others = []
    for i, (m, name) in enumerate(ABL):
        cells = []
        for ds, tag in ABL_SETS:
            if m == 'ours':
                cells.append(f"{ref[ds]['bpd']:.3f}")
                continue
            p = f'results/raw/{tag}/{ds}/{m}.json'
            run = runlog.read(p) if os.path.exists(p) else None
            if run is None:
                cells.append('--')
                continue
            if run['best'] is None:
                cells.append('\\textit{diverged}')
                continue
            v = runlog.bpd(run['best']['test'])
            ch = 100 * (v - ref[ds]['bpd']) / ref[ds]['bpd']
            c = f'+{ch:.1f}\\%' if ch >= 0.05 else ('0.0\\%' if ch > -0.05 else f'$-${-ch:.1f}\\%')
            c = f'\\failval{{{c}}}' if ch > 3 else c
            if runlog.div_epoch(run) is not None:
                c += '$^{\\ddagger}$'
            cells.append(c)
            if m == 'ours_data':
                mac.append(f'\\newcommand{{\\AblData{key[ds]}}}{{{ch:.1f}}}')
            else:
                others.append(abs(ch))
        bg = 'oursbg' if m == 'ours' else ('otherbg' if i % 2 == 1 else 'zebrabg')
        rows.append(f"\\rowcolor{{{bg}}} {name} & " + ' & '.join(cells) + '\\\\')
        if m == 'ours':
            rows.append('\\midrule')
    mac.append(f'\\newcommand{{\\AblOtherMax}}{{{max(others):.1f}}}')
    open(f'{OUT}/ablation_rows.tex', 'w').write('\n'.join(rows) + '\n')
    return mac


def units_rows():
    """Rows of the appendix units table (MNIST, pixel i multiplied by 10^{u_i}, u_i ~ U[-r, r]): training bits per
    dimension at the end of training and test bits per dimension at the best validation epoch. r = 0 is the run of
    Table 2; r > 0 are the runs with the equivariant start (results/raw/v2_kmeans/units_r*). Returns number macros:
    \\UnitsRise<M> (test, r=0 -> 3, percent) and \\UnitsSpread<M> (test, max-min over r, percent)."""
    rows, mac = [], []
    paths = lambda m: [f'{RAW}/main/mnist/{m}.json'] + [f'results/raw/v2_kmeans/units_r{r}/mnist/{m}.json' for r in (1, 2, 3)]
    RW = ['Zero', 'One', 'Two', 'Three']
    for i, (m, key) in enumerate([('adam', 'Adam'), ('rmsprop', 'Rmsprop'), ('lion', 'Lion'), ('adam_std', 'AdamStd'),
                                  ('ours', 'Ours')]):
        tr, te, dv = [], [], []
        for p in paths(m):
            run = runlog.read(p) if os.path.exists(p) else None
            if run is None or run['best'] is None:
                tr.append(None); te.append(None); dv.append(None)
                continue
            d = runlog.div_epoch(run)
            # finished runs: training loss at the end; diverged runs: both entries at the best validation epoch before
            tr.append(runlog.bpd((run['final'] if d is None else run['best'])['train']))
            te.append(runlog.bpd(run['best']['test']))
            dv.append(d)
        f = lambda v, d: '--' if v is None else f'{v:.3f}' + ('$^{\\ddagger}$' if d is not None else '')
        bg = 'oursbg' if m == 'ours' else ('otherbg' if i % 2 == 0 else 'zebrabg')
        rows.append(f"\\rowcolor{{{bg}}} {NAME[m]} & " + ' & '.join(f(v, d) for v, d in zip(tr, dv)) + ' & ' +
                    ' & '.join(f(v, d) for v, d in zip(te, dv)) + '\\\\')
        done = all(v is not None for v in te)
        clean = done and all(d is None for d in dv)
        # largest change of the test entry over r (only meaningful when no run diverged)
        mac.append(f"\\newcommand{{\\UnitsAbs{key}}}{{{max(te) - min(te):.3f}}}" if clean else
                   f"\\newcommand{{\\UnitsAbs{key}}}{{\\textbf{{??}}}}")
        for j in (1, 2, 3):
            ok = te[0] is not None and te[j] is not None
            mac.append(f"\\newcommand{{\\UnitsRise{key}{RW[j]}}}{{{100 * (te[j] - te[0]) / te[0]:.0f}}}" if ok else
                       f"\\newcommand{{\\UnitsRise{key}{RW[j]}}}{{\\textbf{{??}}}}")
            mac.append(f"\\newcommand{{\\UnitsDiv{key}{RW[j]}}}{{{dv[j] if dv[j] is not None else '--'}}}")
    open(f'{OUT}/units_rows.tex', 'w').write('\n'.join(rows) + '\n')
    return mac


def fmt_R(r):
    return f'{r:.0f}' if r >= 20 else f'{r:.1f}'


def main():
    amac = ablation_rows()
    umac = units_rows()
    res = collect()
    g = gains(res)
    gg, ge = gains(res, GRAD), gains(res, EMT)
    ur = json.load(open('results/units_ratio.json')) if os.path.exists('results/units_ratio.json') else {}
    rows = []
    # header row with the units ratio of the reference (EM) fit
    if ur:
        rows.append('\\rowcolor{groupbg} \\textit{Units ratio $R$ of a component} & ' +
                    ' & '.join(fmt_R(ur[ds]['em']['R']) for ds, _ in DATASETS) + '\\\\')
        rows.append('\\midrule')
    # block 1: adaptive gradient optimizers, best in bold (among them)
    best_g = {ds: min([res[(ds, m)]['bpd'] for m in GRAD + ['ours'] if res.get((ds, m)) and res[(ds, m)]['bpd'] is not None]
                      or [None]) for ds, _ in DATASETS}
    for i, m in enumerate(GRAD):
        bg = 'otherbg' if i % 2 == 0 else 'zebrabg'
        rows.append(f"\\rowcolor{{{bg}}} {NAME[m]} & " + ' & '.join(cell(res[(ds, m)], best_g[ds]) for ds, _ in DATASETS) + '\\\\')
    rows.append('\\rowcolor{oursbg} ' + NAME['ours'] + ' & ' +
                ' & '.join(cell(res[(ds, 'ours')], best_g[ds]) for ds, _ in DATASETS) + '\\\\')
    gc = []
    for ds, _ in DATASETS:
        if gg[ds] is None:
            gc.append('--')
        elif gg[ds]['gain'] > 0:
            gc.append(f"\\gainval{{{gg[ds]['gain']:+.1f}\\%}}")
        else:
            gc.append(f"{{\\color{{gray}}{gg[ds]['gain']:+.1f}\\%}}")
    rows.append('\\rowcolor{oursbg} \\emph{Gain over the best baseline} & ' + ' & '.join(gc) + '\\\\')
    tt = {ds: time_to_target(ds) for ds, _ in DATASETS}   # epochs to the best baseline value, quoted in the text
    # block 2: EM-type methods, for reference
    rows.append('\\midrule')
    rows.append('\\rowcolor{groupbg}\\multicolumn{7}{@{}>{\\bandLR}l@{}}{\\textit{\\,EM-type methods (closed-form M-steps), for reference}}\\\\')
    for i, m in enumerate(['oem', 'em']):
        bg = 'otherbg' if i % 2 == 0 else 'zebrabg'
        rows.append(f"\\rowcolor{{{bg}}} {NAME[m]} & " + ' & '.join(cell(res[(ds, m)], None) for ds, _ in DATASETS) + '\\\\')
    open(f'{OUT}/results_table_rows.tex', 'w').write('\n'.join(rows) + '\n')
    open(f'{OUT}/results_table_cols.tex', 'w').write(' & '.join(n for _, n in DATASETS) + '\n')
    words = ['zero', 'one', 'two', 'three', 'four', 'five', 'six']
    mac = list(umac) + amac
    for name, gd in (('', g), ('Grad', gg), ('EM', ge)):
        dv = [v['gain'] for v in gd.values() if v is not None]
        if dv:
            mac.append(f"\\newcommand{{\\Gain{name}Min}}{{{min(dv):.1f}}}")
            mac.append(f"\\newcommand{{\\Gain{name}Max}}{{{max(dv):.1f}}}")
            mac.append(f"\\newcommand{{\\NumBigGain{name}}}{{{words[sum(x > 3 for x in dv)]}}}")
            mac.append(f"\\newcommand{{\\NumPosGain{name}}}{{{words[sum(x > 0 for x in dv)]}}}")
            mac.append(f"\\newcommand{{\\NumNegGain{name}}}{{{words[sum(x <= 0 for x in dv)]}}}")
            mac.append(f"\\newcommand{{\\NumData{name}}}{{{words[len(dv)]}}}")
    sp = [(tt[ds]['base_ep'] / tt[ds]['ours_ep'], tt[ds]['ours_ep'], tt[ds]['base_ep']) for ds, _ in DATASETS
          if tt.get(ds) and tt[ds]['ours_ep']]
    if sp:
        mac.append(f"\\newcommand{{\\SpeedMin}}{{{min(x[0] for x in sp):.0f}}}")
        mac.append(f"\\newcommand{{\\SpeedMax}}{{{max(x[0] for x in sp):.0f}}}")
        mac.append(f"\\newcommand{{\\OursEpMin}}{{{min(x[1] for x in sp)}}}")
        mac.append(f"\\newcommand{{\\OursEpMax}}{{{max(x[1] for x in sp)}}}")
        mac.append(f"\\newcommand{{\\BaseEpMin}}{{{min(x[2] for x in sp)}}}")
        mac.append(f"\\newcommand{{\\BaseEpMax}}{{{max(x[2] for x in sp)}}}")
    # full-batch EM against ours, and stability of online EM
    gem = gains(res, ['em'])
    lead = [-v['gain'] for v in gem.values() if v is not None and v['gain'] < 0]
    mac.append(f"\\newcommand{{\\NumEmBetter}}{{{words[len(lead)]}}}")
    if lead:
        mac.append(f"\\newcommand{{\\EmLeadMin}}{{{min(lead):.1f}}}")
        mac.append(f"\\newcommand{{\\EmLeadMax}}{{{max(lead):.1f}}}")
    if gem.get('mnist'):
        mac.append(f"\\newcommand{{\\GainEmMnist}}{{{gem['mnist']['gain']:.0f}}}")
    goem = gains(res, ['oem'])
    mac.append(f"\\newcommand{{\\NumOursBeatsOem}}{{{words[sum(1 for v in goem.values() if v and v['gain'] > 0)]}}}")
    mac.append(f"\\newcommand{{\\NumOemDiverged}}{{{words[sum(1 for ds, _ in DATASETS if res.get((ds, 'oem')) and res[(ds, 'oem')]['status'].startswith('diverged'))]}}}")
    if ur:
        nat = [ur[ds][m]['live'] for ds in ('cifar10g', 'svhng') for m in ('adam', 'rmsprop', 'lion', 'adam_std', 'ours')
               if ur[ds].get(m) and ur[ds][m]['live'] is not None]
        w11 = words + ['seven', 'eight', 'nine', 'ten']
        mac.append(f"\\newcommand{{\\LiveNatMin}}{{{w11[min(nat)]}}}")
        mac.append(f"\\newcommand{{\\LiveNatMax}}{{{w11[max(nat)]}}}")
    for ds, _ in DATASETS:
        key = ''.join(ch for ch in ds.title() if ch.isalpha())
        for m in [m for _, grp in GROUPS for m in grp]:
            v = res.get((ds, m))
            if v and v['bpd'] is not None:
                mac.append(f"\\newcommand{{\\R{key}{m.replace('_', '').title()}}}{{{v['bpd']:.3f}}}")
        if g[ds]:
            mac.append(f"\\newcommand{{\\Gain{key}}}{{{g[ds]['gain']:.1f}}}")
        if gg[ds]:
            mac.append(f"\\newcommand{{\\GainGrad{key}}}{{{gg[ds]['gain']:.1f}}}")
        if ge[ds]:
            mac.append(f"\\newcommand{{\\GainEM{key}}}{{{ge[ds]['gain']:.1f}}}")
        if ur:
            mac.append(f"\\newcommand{{\\Units{key}}}{{{fmt_R(ur[ds]['em']['R'])}}}")
            for m in ('ours', 'em', 'adam', 'adam_std'):
                if ur[ds].get(m) and ur[ds][m]['live'] is not None:
                    mac.append(f"\\newcommand{{\\Live{key}{m.replace('_', '').title()}}}{{{ur[ds][m]['live']}}}")
    # MNIST quantities quoted in the introduction and in Section 5.2
    o = res.get(('mnist', 'ours'))
    if o and o['bpd'] is not None:
        red = lambda m: None if not res.get(('mnist', m)) or res[('mnist', m)]['bpd'] is None else \
            100 * (res[('mnist', m)]['bpd'] - o['bpd']) / res[('mnist', m)]['bpd']
        raw = [x for x in (red('adam'), red('rmsprop'), red('lion')) if x is not None]
        if raw:
            mac.append(f"\\newcommand{{\\RawGainLo}}{{{min(raw):.0f}}}")
            mac.append(f"\\newcommand{{\\RawGainHi}}{{{max(raw):.0f}}}")
        st = res.get(('mnist', 'adam_std'))
        if st and st['bpd'] is not None:
            mac.append(f"\\newcommand{{\\GapStd}}{{{st['bpd'] - o['bpd']:.2f}}}")
            if os.path.exists('results/calibration_mnist.json'):
                c = json.load(open('results/calibration_mnist.json')).get('adam_std', {}).get('ratio_act_med')
                if c:
                    k, d = 32, 784
                    mac.append(f"\\newcommand{{\\InflCostStd}}{{{k / (2 * d) * math.log(c) / math.log(2):.2f}}}")
    open(f'{OUT}/results_macros.tex', 'w').write('\n'.join(mac) + '\n')
    # console summary
    for ds, name in DATASETS:
        line = [f'{name:9s}']
        for m in [m for _, gg in GROUPS for m in gg]:
            v = res.get((ds, m))
            line.append('   --   ' if v is None else (' div    ' if v['bpd'] is None else
                        f"{v['bpd']:.3f}{'*' if v['status'] != 'ok' else ' '}{'' if v['last'] >= 2000 else '~'}"))
        if gg[ds]:
            line.append(f"grad {gg[ds]['gain']:+.2f}% vs {gg[ds]['base_m']}")
        if ge[ds]:
            line.append(f"EM {ge[ds]['gain']:+.2f}% vs {ge[ds]['base_m']}")
        print(' '.join(line))


if __name__ == '__main__':
    main()
