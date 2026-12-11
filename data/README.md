# Data

`python scripts/download_data.py` downloads MNIST, Fashion-MNIST, KMNIST, USPS, CIFAR-10 and SVHN with torchvision into
this folder (or into `$STUDENTIZEDADAM_DATA`). CIFAR-10 and SVHN are converted to gray levels with the weights
0.299, 0.587 and 0.114. Pixels are kept as `uint8` and dequantized on the fly, `x = (pixel + u) / 256` with
`u ~ U(0, 1)`. The validation set is the last 5000 training images (the last 729 for USPS).

```text
data/
├── mnist/  fmnist/  kmnist/  usps/  cifar10/  svhn/
```
