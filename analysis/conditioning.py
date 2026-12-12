"""Condition numbers of the mean block for the live components of the final StudentizedAdam MNIST mixture: raw
coordinates (the Fisher information of the mean is Sigma^{-1}, so kappa = kappa(Sigma)) against studentized coordinates
(kappa(G_omega omega) = 1 + s_1). Writes out/conditioning.json with the medians over the live components.
Run from analysis/:  python3 conditioning.py
"""
import json, os
import numpy as np
import torch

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
out = {'kappa_raw_median': kr, 'kappa_studentized_median': kf, 'ratio': kr / kf, 'live_components': len(raw)}
os.makedirs('out', exist_ok=True)
json.dump(out, open('out/conditioning.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
