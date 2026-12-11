"""Unique standard deviations and mean of one component of the final MNIST mixture of StudentizedAdam, for the
bottom-left panel of Figure 1 (fig_method.py). The component is the one whose mean is closest to the mean test image
of digit 0. Also prints the units ratios quoted in the text. Writes data/sigma_map.npz.
Run from analysis/ (needs torch and torchvision):  python3 make_sigma_map.py
"""
import os, sys
import numpy as np
import torch, torchvision

DATA = os.environ.get('STUDENTIZEDADAM_DATA', '../data')
P = {k: v.double() for k, v in torch.load('results/raw/params/main/mnist/ours.pt').items()}
D = torchvision.datasets.MNIST(DATA, train=False, download=False)
ref = (D.data[D.targets == 0].reshape(-1, 784).double().mean(0) + 0.5) / 256
c = int(((P['mu'] - ref) ** 2).sum(1).argmin())
sig = torch.exp(P['e'])
R_c = (sig.max(1).values / sig.min(1).values)
print(f'component {c}: sigma in [{sig[c].min():.2e}, {sig[c].max():.3f}], R = {R_c[c]:.0f}; '
      f'median R over components {R_c.median():.0f}; stroke sigma q90 {sig[c].quantile(0.9):.3f}')
np.savez('results/sigma_map.npz', sigma=sig[c].reshape(28, 28).numpy(), mean=P['mu'][c].reshape(28, 28).numpy())
