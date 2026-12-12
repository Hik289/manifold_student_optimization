"""Plain-text summary of the logged runs.

Image runs: every training log results/raw/<group>/<family>/<data>/<method>.json is read with runlog.read, and each
family becomes one Markdown table of the test bits per dimension at the best validation epoch, with the methods as
rows and the data sets as columns; a dagger marks a run that diverged, whose entry is the best validation epoch
before that. Planted runs: every results/raw/planted/<scenario>_<value>.json becomes one row per method of the excess
test negative log-likelihood per dimension at the best step size.
Run from analysis/:  python3 summarize.py   (writes out/summary.md and prints it)
"""
import glob, json, os
from runlog import read, bpd

DATA = ['mnist', 'fmnist', 'kmnist', 'usps', 'cifar10g', 'svhng']
ORDER = ['adam', 'rmsprop', 'lion', 'sgdm', 'adam_std', 'oem', 'em',
         'ours', 'ours_lf', 'ours_tau', 'ours_row', 'ours_unique', 'ours_data']


def rank(name, order):
    return (order.index(name), name) if name in order else (len(order), name)


def image_table(fam_dir):
    cols = sorted((d for d in os.listdir(fam_dir) if os.path.isdir(os.path.join(fam_dir, d))), key=lambda d: rank(d, DATA))
    cells = {}
    for ds in cols:
        for path in glob.glob(os.path.join(fam_dir, ds, '*.json')):
            m = os.path.basename(path)[:-5]
            r = read(path)
            v = bpd(r['best']['test']) if r['best'] else None
            cells.setdefault(m, {})[ds] = '-' if v is None else f"{v:.3f}{'' if r['status'] == 'ok' else ' †'}"
    lines = ['| method | ' + ' | '.join(cols) + ' |', '| :-- |' + ' --: |' * len(cols)]
    for m in sorted(cells, key=lambda m: rank(m, ORDER)):
        lines.append(f'| {m} | ' + ' | '.join(cells[m].get(ds, '') for ds in cols) + ' |')
    return lines


def planted_tables(planted_dir):
    runs = {}
    for path in glob.glob(os.path.join(planted_dir, '*.json')):
        r = json.load(open(path))
        a = r['args']
        for m, d in r['methods'].items():
            if d.get('best') is not None:
                runs.setdefault(a['scenario'], {}).setdefault(m, {})[a['value']] = d['best']['final']
    out = []
    for scen in sorted(runs):
        vals = sorted({v for dv in runs[scen].values() for v in dv})
        out += ['', f'### planted: {scen}', '',
                '| method | ' + ' | '.join(f'{v:g}' for v in vals) + ' |', '| :-- |' + ' --: |' * len(vals)]
        for m in sorted(runs[scen], key=lambda m: rank(m, ORDER)):
            out.append(f'| {m} | ' + ' | '.join(f'{runs[scen][m][v]:.2e}' if v in runs[scen][m] else '' for v in vals) + ' |')
    return out


def main():
    root = 'results/raw'
    out = ['# Test bits per dimension at the best validation epoch', '']
    for group in sorted(os.listdir(root)):
        gdir = os.path.join(root, group)
        if group in ('planted', 'params') or not os.path.isdir(gdir):
            continue
        for fam in sorted(os.listdir(gdir)):
            fdir = os.path.join(gdir, fam)
            if os.path.isdir(fdir) and glob.glob(os.path.join(fdir, '*', '*.json')):
                out += [f'## {group}/{fam}', ''] + image_table(fdir) + ['']
    if os.path.isdir(os.path.join(root, 'planted')):
        out += ['# Planted factor models: excess test NLL per dimension'] + planted_tables(os.path.join(root, 'planted'))
    os.makedirs('out', exist_ok=True)
    text = '\n'.join(out) + '\n'
    open('out/summary.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
