"""Condition numbers of the mean block for the components of the final StudentizedAdam MNIST mixture: raw coordinates
(the Fisher information of the mean is Sigma^{-1}, so kappa = kappa(Sigma)) against the uniqueness frame
(kappa(G_omega omega) = 1 + s_1, Theorem 2.1). Writes out/conditioning_macros.tex (quoted in Section 4.1).
Run from analysis/:  python3 conditioning.py
"""
import math
import numpy as np
import torch


def sci(x):
    e = math.floor(math.log10(x))
    m = x / 10 ** e
    return f'{m:.1f}\\cdot10^{{{e}}}' if round(m, 1) != 1.0 else f'10^{{{e}}}'


P = {k: v.double() for k, v in torch.load('results/raw/params/main/mnist/ours.pt').items()}
w = torch.softmax(P['a'], 0)
raw, frame = [], []
for c in range(P['L'].shape[0]):
    if w[c] < 1e-3:
        continue
    sig = torch.exp(P['e'][c]); L = P['L'][c]
    ev = torch.linalg.eigvalsh(L @ L.T + torch.diag(sig ** 2))
    raw.append((ev[-1] / ev[0]).item())
    B = L / sig[:, None]
    frame.append(1 + torch.linalg.eigvalsh(B.T @ B)[-1].item())
kr, kf = float(np.median(raw)), float(np.median(frame))
mac = [f'\\newcommand{{\\KappaRaw}}{{{sci(kr)}}}', f'\\newcommand{{\\KappaFrame}}{{{kf:,.0f}}}'.replace(',', '{,}'),
       f'\\newcommand{{\\KappaGain}}{{{sci(kr / kf)}}}']
open('out/conditioning_macros.tex', 'w').write('\n'.join(mac) + '\n')
print('\n'.join(mac))
