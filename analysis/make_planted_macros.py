"""Numbers quoted in the text about the planted problems: for every sweep and method, the ratio of the excess loss at
the largest and at the smallest value of the sweep variable (rounded), and the values themselves.
Writes out/planted_macros.tex.  Run from analysis/:  python3 make_planted_macros.py
"""
import glob, json, os

RAW = 'results/raw/planted'
KEY = {'units': 'Units', 'mixture': 'Mix', 'communality': 'Comm'}
NICE = {'adam': 'Adam', 'rmsprop': 'RMSprop', 'sgdm': 'SGD', 'lion': 'Lion',
        'adam_std': 'Adam on standardized data', 'oem': 'online EM'}


def name(m):
    return ''.join(w.title() for w in m.split('_'))


def fmt_ratio(x):
    if x >= 100:
        return f"{x:,.0f}".replace(',', '{,}')
    if x >= 10:
        return f"{x:.0f}"
    return f"{x:.1f}"


def sci(x):
    e = int(f'{x:e}'.split('e')[1])
    m = x / 10 ** e
    return f'{m:.1f}\\cdot10^{{{e}}}'


mac = []
for scen, key in KEY.items():
    vals = {}
    for f in glob.glob(f'{RAW}/{scen}_*.json'):
        r = json.load(open(f))
        v = r['args']['value']
        for m, d in r['methods'].items():
            if d['best'] is not None:
                vals.setdefault(m, {})[v] = d['best']['final']
    for m, dv in vals.items():
        lo, hi = min(dv), max(dv)
        mac.append(f"\\newcommand{{\\Plant{key}{name(m)}}}{{{fmt_ratio(dv[hi] / dv[lo])}}}")
        mac.append(f"\\newcommand{{\\Plant{key}{name(m)}Lo}}{{{sci(dv[lo])}}}")
        mac.append(f"\\newcommand{{\\Plant{key}{name(m)}Hi}}{{{sci(dv[hi])}}}")
    # at the hardest value of the sweep: best baseline, and its excess over that of ours and of latent mixing
    BASE = ['adam', 'rmsprop', 'sgdm', 'lion', 'adam_std', 'oem']
    if 'ours' in vals and vals['ours']:
        hi = max(vals['ours'])
        best = min((m for m in BASE if hi in vals.get(m, {})), key=lambda m: vals[m][hi])
        mac.append(f"\\newcommand{{\\Plant{key}BestBase}}{{{NICE[best]}}}")
        mac.append(f"\\newcommand{{\\Plant{key}OursGain}}{{{fmt_ratio(vals[best][hi] / vals['ours'][hi])}}}")
        if hi in vals.get('ours_lf', {}):
            mac.append(f"\\newcommand{{\\Plant{key}LfGain}}{{{fmt_ratio(vals['ours'][hi] / vals['ours_lf'][hi])}}}")
    if 'ours_unique' in vals and 'ours' in vals:
        common = sorted(set(vals['ours_unique']) & set(vals['ours']))
        r = [vals['ours_unique'][v] / vals['ours'][v] for v in common]
        mac.append(f"\\newcommand{{\\Plant{key}Zeta}}{{{fmt_ratio(sum(r) / len(r))}}}")
open('out/planted_macros.tex', 'w').write('\n'.join(mac) + '\n')
print('\n'.join(mac))
