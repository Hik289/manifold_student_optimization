"""Download the six image data sets of the experiments with torchvision into $STUDENTIZEDADAM_DATA (default ./data).

    python scripts/download_data.py                      # all six
    python scripts/download_data.py mnist fmnist         # some of them
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from studentizedadam import data as D  # noqa: E402

names = sys.argv[1:] or ['mnist', 'fmnist', 'kmnist', 'usps', 'cifar10g', 'svhng']
for n in names:
    for train in (True, False):
        X = D._tv(n, train)
        print(f'{n:9s} {"train" if train else "test ":5s} {tuple(X.shape)}', flush=True)
print('data in', D.ROOT)
