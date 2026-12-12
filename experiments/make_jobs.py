"""Write the job lists of the final 2000-epoch runs of the experiments (experiments/jobs/*.txt).

One line per run: <out.json> <python module> <arguments>. Every run fits a mixture of factor analyzers with C=20
components and k=32 factors to dequantized pixels in [0,1], with unique standard deviations floored at the
dequantization noise 1/(256 sqrt 12) for every method. Step sizes: best validation likelihood after 100 epochs on
MNIST (experiments/jobs/pilots/), reused for every data set (lr_final.json). Every run starts from the same k-means
start (computed in the original pixel units and carried to the units of the run), except the family 'ppca', which
starts every component from the probabilistic PCA of its k-means cluster.

    python experiments/make_jobs.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LR = json.load(open(os.path.join(HERE, 'lr_final.json')))
FIX = '--space raw --C 20 --k 32 --epochs 2000 --eval_every 20 --bs 256 --sig_min 0.0011277'
MAIN = ['ours', 'adam_std', 'oem', 'em', 'adam', 'rmsprop', 'lion', 'sgdm', 'ours_lf']
DATA = ['mnist', 'fmnist', 'kmnist', 'usps', 'cifar10g', 'svhng']
ABL = ['ours_unique', 'ours_data', 'ours_row', 'ours_tau']


def job(tag, ds, m, extra='', space=None, lr=None, name=None, k=32):
    # the logit runs use no floor: in logit space the dequantization noise has no single standard deviation
    fix = FIX if space is None else FIX.replace('--space raw', f'--space {space}').replace(' --sig_min 0.0011277', '')
    fix = fix.replace('--k 32', f'--k {k}')
    lr = LR[m] if lr is None else lr
    return (f"runs/final/{tag}/{ds}/{name or m}.json studentizedadam.train_mfa --data {ds} --method {m} --lr {lr:g} "
            f"{fix}{extra}")


LR_GRID = {'ours': [1e-3, 3e-3, 3e-2, 1e-1], 'adam': [3e-4, 1e-3, 1e-2, 3e-2], 'rmsprop': [3e-5, 1e-4, 1e-3, 3e-3],
           'adam_std': [1e-3, 3e-3, 3e-2, 1e-1], 'lion': [1e-4, 3e-4, 3e-3, 1e-2]}     # eta/10 ... 10 eta


families = {
    'main': [job('main', ds, m) for ds in DATA for m in MAIN],                       # main comparison
    'ablation': [job('ablation', ds, m) for ds in ('mnist', 'fmnist', 'kmnist', 'cifar10g') for m in ABL],
    # heterogeneous units: pixel j rescaled by 10^U(-r, r) (log-Jacobian added back to the likelihood)
    'units': [job(f'units_r{r}', 'mnist', m, f' --scale_range {r}') for r in (1, 2, 3)
              for m in ('ours', 'adam_std', 'adam', 'rmsprop', 'lion')],
    # step-size sweep on MNIST around the step size of the main runs
    'lr': [job('lr', 'mnist', m, lr=lr, name=f'{m}_{lr:g}') for m, lrs in LR_GRID.items() for lr in lrs],
    # number of factors per component (k = 32 is the main run)
    'k': [job(f'k{k}', ds, m, k=k) for ds in ('mnist', 'kmnist') for k in (8, 16, 64)
          for m in ('ours', 'adam_std', 'rmsprop', 'em')],
    # per-cluster probabilistic PCA start
    'ppca': [job('ppca', ds, m, ' --init ppca') for ds in DATA for m in MAIN],
    # logit space of the MAF protocol, where the units of the pixels are nearly equal
    'logit': [job('logit', 'mnist', m, space='logit') for m in ('ours', 'adam', 'adam_std')],
}
os.makedirs(os.path.join(HERE, 'jobs'), exist_ok=True)
for name, lines in families.items():
    with open(os.path.join(HERE, 'jobs', f'{name}.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'jobs/{name}.txt: {len(lines)} runs')
