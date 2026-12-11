"""Image data sets as uint8 matrices, dequantized on the fly: x = (pixel + u) / 256 with u ~ U(0, 1).

The data are downloaded by torchvision into $STUDENTIZEDADAM_DATA (default: ./data).
"""
import os
import numpy as np
import torch
import torchvision

ROOT = os.environ.get('STUDENTIZEDADAM_DATA', os.path.join(os.getcwd(), 'data'))


def _tv(name, train):
    T = torchvision.datasets
    if name == 'mnist':
        ds = T.MNIST(os.path.join(ROOT, 'mnist'), train=train, download=True); X = ds.data.numpy()
    elif name == 'fmnist':
        ds = T.FashionMNIST(os.path.join(ROOT, 'fmnist'), train=train, download=True); X = ds.data.numpy()
    elif name == 'kmnist':
        ds = T.KMNIST(os.path.join(ROOT, 'kmnist'), train=train, download=True); X = ds.data.numpy()
    elif name == 'emnist':
        ds = T.EMNIST(os.path.join(ROOT, 'emnist'), split='letters', train=train, download=True); X = ds.data.numpy()
    elif name == 'usps':
        ds = T.USPS(os.path.join(ROOT, 'usps'), train=train, download=True); X = np.asarray(ds.data)
    elif name in ('cifar10', 'cifar10g'):
        ds = T.CIFAR10(os.path.join(ROOT, 'cifar10'), train=train, download=True); X = ds.data      # N,32,32,3
        if name == 'cifar10g':
            X = np.round(X.astype(np.float64) @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
        else:
            X = X.transpose(0, 3, 1, 2)
    elif name in ('svhn', 'svhng'):
        ds = T.SVHN(os.path.join(ROOT, 'svhn'), split='train' if train else 'test', download=True); X = ds.data  # N,3,32,32
        if name == 'svhng':
            X = np.round(X.transpose(0, 2, 3, 1).astype(np.float64) @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
    else:
        raise ValueError(name)
    X = np.ascontiguousarray(X).reshape(X.shape[0], -1).astype(np.uint8)
    return torch.from_numpy(X)


def load(name, n_val=5000):
    """Returns uint8 tensors (train, val, test). The validation set is the last min(n_val, 10%) training images
    (5000 images for every data set except USPS, which has 7291 training images and uses the last 729)."""
    Xtr = _tv(name, True)
    Xte = _tv(name, False)
    n_val = min(n_val, len(Xtr) // 10)
    if n_val > 0:
        return Xtr[:-n_val], Xtr[-n_val:], Xte
    return Xtr, Xtr[:0], Xte


def dequantize(U8, gen=None):
    x = U8.float()
    return (x + torch.rand(x.shape, generator=gen, device=x.device)) / 256.0
