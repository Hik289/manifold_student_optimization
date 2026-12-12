<div align="center">
  <h1>StudentizedAdam: Unit-Free Adaptive Optimization of Factor Models</h1>
  <p>
    <a href="#-installation"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
    <a href="#-installation"><img alt="PyTorch 2.1+" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
    <a href="https://github.com/Hik289/manifold_student_optimization/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Hik289/manifold_student_optimization/actions/workflows/ci.yml/badge.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="#-reproducing-the-experiments"><img alt="Runs: 2000 epochs" src="https://img.shields.io/badge/Runs-2000%20epochs-6f42c1.svg"></a>
  </p>
  <p>Official code for <b>StudentizedAdam</b>, an Adam-type optimizer for factor analyzers and mixtures of factor analyzers<br>that measures every step in the unique standard deviations of the model itself.</p>
  <p>
    <a href="#-method"><img alt="Method" src="https://img.shields.io/badge/Method-1d8a4a?style=for-the-badge"></a>
    <a href="#-theory-at-a-glance"><img alt="Theory" src="https://img.shields.io/badge/Theory-e0861a?style=for-the-badge"></a>
    <a href="#-results"><img alt="Results" src="https://img.shields.io/badge/Results-2f6fd0?style=for-the-badge"></a>
    <a href="#-quick-start"><img alt="Quick start" src="https://img.shields.io/badge/Quick%20start-7d4cc6?style=for-the-badge"></a>
    <a href="#-reproducing-the-experiments"><img alt="Reproduce" src="https://img.shields.io/badge/Reproduce-3d4450?style=for-the-badge"></a>
    <a href="#-citation"><img alt="Citation" src="https://img.shields.io/badge/Citation-8a8f98?style=for-the-badge"></a>
  </p>
</div>

> Factor analysis does not depend on the units of the variables, but Adam does: its step moves every parameter by
> about the same raw amount, which is ten standard deviations of a nearly constant background pixel and a few
> hundredths of one of a stroke pixel. **StudentizedAdam** runs Adam in **studentized coordinates**: as a studentized
> residual is divided by an estimated standard deviation, every change of a mean or a loading is divided by the
> model's current unique standard deviation of its variable, separately in every mixture component. The Fisher
> information then depends on the standardized loadings only, EM and online EM become unit-step and stochastic gradient
> descent, and the optimizer commutes with every change of units of the data.

<p align="center">
  <img src="assets/studentizedadam_overview.png" width="100%" alt="Four panels. (a) A factor model with two factors and five variables; under every variable a bell of its own width, its unique standard deviation. (b) Adam moves the means of a narrow, a medium and a wide variable by the same raw step: several standard deviations of the narrow one and a fraction of the wide one. (c) StudentizedAdam moves every mean by eta times the unique standard deviation of its variable. (d) After the units of one variable are stretched, StudentizedAdam reaches the minimum in the same four steps, while the steps of Adam stop far short.">
</p>
<p align="center"><i><b>Figure 1. StudentizedAdam at a glance.</b> (a) A factor model gives every variable $`x_i`$ a unit, its unique standard deviation $`\sigma_i`$. (b) Adam moves every mean by about $`\eta`$: several $`\sigma_i`$ for one variable, a fraction for another. (c) StudentizedAdam moves it by about $`\eta\,\sigma_i`$. (d) After a change of units $`x\mapsto Dx+c`$, StudentizedAdam takes the same steps, while Adam slows down.</i></p>

## 📌 At a Glance

| | |
| :-- | :-- |
| **Problem** | Fit a Gaussian factor analyzer $`x=\mu+\Lambda z+\Psi^{1/2}\varepsilon`$, or a mixture of them, by minibatch optimization when the unique standard deviations $`\sigma_i=\Psi_{ii}^{1/2}`$ of the variables span orders of magnitude, as for the background and stroke pixels of an image. |
| **Method** | `StudentizedAdam`: Adam in studentized coordinates $`\mathrm d\mu=S\omega+\Lambda\zeta,\ \mathrm d\Lambda=S\beta,\ \mathrm de=\epsilon`$ ($`S=\mathrm{diag}(\sigma)`$) of every component; $`O(dk)`$ extra operations per component, no matrix inversion beyond the likelihood. |
| **Key quantity** | The standardized loadings $`B=S^{-1}\Lambda`$. They fix the communalities $`h_i^2=\lVert b_i\rVert^2/(1+\lVert b_i\rVert^2)`$, the signal-to-noise ratios $`s_j`$ of the factors and the whole Fisher information in studentized coordinates. |
| **Evidence** | Single runs of 2000 epochs of a 20-component, 32-factor mixture on 6 image data sets: StudentizedAdam is the best gradient-based optimizer on every one. It reaches the best validation likelihood of any other within 5–40 epochs instead of 800–2000, ends 0.4–5.1% lower in test bits per dimension, and stays calibrated where Adam-type optimizers inflate the factor variances by orders of magnitude. |
| **What is included** | The installable package, the training code of every run with its job list, the logged results of all runs, a script that summarizes them, and tests that check the theory numerically. |
| **Fast check** | `python -m pytest tests -q` (18 tests, a few seconds) and `python examples/quickstart.py` (CPU, about 10 s). |
| **Full reproduction** | `bash scripts/reproduce.sh <family>`, then `bash analysis/run_all.sh`. |

## 🧩 Method

<p align="center">
  <img src="assets/studentizedadam_intuition.png" width="100%" alt="Three panels joined by arrows. (1) Pixels live on different scales: the mean and the log-scale unique standard deviations of one MNIST component; background pixels have sigma about 1e-3, stroke pixels about 0.25, a units ratio of about 226. (2) Fixed units fail: one raw step of Adam is 10 standard deviations of a background pixel and 0.04 of a stroke pixel, and standardized data uses one ruler per pixel, too coarse where the pixel is background and too fine where it is stroke. (3) StudentizedAdam: the step of every component is measured in its own unique standard deviations, so the loss contours of all components are round; the Fisher information depends on B only, EM is unit-step descent in the same coordinates, and the optimizer commutes with every rescaling of the data.">
</p>
<p align="center"><i><b>Figure 2. Why studentize.</b> (1) Within one MNIST component the unique standard deviations span a ratio of about 226. (2) One raw step of Adam is 10 standard deviations of a background pixel and 0.04 of a stroke pixel, and standardizing the data cannot fit a pixel that is background in one component and stroke in another. (3) StudentizedAdam measures every step in the unique standard deviations of its own component.</i></p>

**The model.** A factor analyzer with $`k<d`$ factors has mean $`\mu`$, loadings $`\Lambda\in\mathbb R^{d\times k}`$
and log unique standard deviations $`e`$, with $`S=\mathrm{diag}(e^{e})`$ and covariance $`\Sigma=\Lambda\Lambda^\top+S^2`$.
A change of units $`x\mapsto Dx+c`$ maps $`(\mu,\Lambda,e)`$ to $`(D\mu+c,\,D\Lambda,\,e+\log\delta)`$ and changes nothing
else: the communalities, the standardized loadings $`B=S^{-1}\Lambda`$ and the likelihood (up to $`\log\det D`$) stay put.

**Studentized coordinates.** Every displacement of a component is measured in its own unique standard deviations,

```math
\mathrm d\mu=S\,\omega+\Lambda\,\zeta,\qquad \mathrm d\Lambda=S\,\beta,\qquad \mathrm de=\epsilon,
```

so $`\omega_i`$ and $`\beta_i`$ count unique standard deviations of variable $`i`$, $`\zeta`$ moves the mean along the
factors (the latent mean of parameter expansion), and $`\epsilon`$ is a relative change of every $`\sigma_i`$. In these
coordinates the Fisher information is a function of $`B`$ alone,

```math
G(B)\bigl[(\omega,\beta,\epsilon)\bigr]=\omega^\top\widetilde\Sigma^{-1}\omega
+\tfrac12\,\mathrm{tr}\bigl(\widetilde\Sigma^{-1}\Xi\,\widetilde\Sigma^{-1}\Xi\bigr),\qquad
\widetilde\Sigma=BB^\top+I,\quad \Xi=\beta B^\top+B\beta^\top+2\,\mathrm{diag}(\epsilon),
```

and the complete-data information of EM is the constant $`\mathrm{diag}(I,I,2I)`$.

**One update.** For a minibatch gradient $`(g_\mu,g_\Lambda,g_e)`$ of the negative log-likelihood, StudentizedAdam pulls
the gradient back to studentized coordinates, keeps Adam's moments there, and maps the step back with the frame of the
current iterate:

```math
\begin{aligned}
\hat g_\omega&=\sigma\odot g_\mu,\quad \hat g_\zeta=\Lambda^\top g_\mu,\quad \hat g_\beta=S\,g_\Lambda,\quad \hat g_\epsilon=g_e &&\text{frame gradient}\\
u_b&=\hat m_b\big/\bigl(\sqrt{\hat v_b}+\epsilon_0\bigr),\qquad b\in\{\omega,\zeta,\beta,\epsilon\} &&\text{Adam moments of every block}\\
\mu&\leftarrow\mu-\eta\,(\sigma\odot u_\omega+\Lambda u_\zeta),\quad \Lambda\leftarrow\Lambda-\eta\,S\,u_\beta,\quad e\leftarrow e-\eta\,u_\epsilon &&\text{step in unique standard deviations}
\end{aligned}
```

A mixture runs this for every component with the responsibility-weighted gradients and runs Adam on the mixture
logits. Every entry of a step moves by at most about $`\eta`$ unique standard deviations, and $`\sigma_i`$ changes by a
factor within $`e^{\pm c\eta}`$, so every iterate is a valid model for every step size.

| | Adam | Adam on standardized data | EM / online EM | **StudentizedAdam** |
| :-- | :-: | :-: | :-: | :-: |
| Step measured in | raw units | one fixed unit per variable | unique s.d. of each component | **unique s.d. of each component** |
| Commutes with $`x\mapsto Dx+c`$ | ❌ | ✅ | ✅ | ✅ |
| Units adapt per mixture component and during training | ❌ | ❌ | ✅ | ✅ |
| Adaptive moments on minibatches | ✅ | ✅ | ❌ | ✅ |
| Extra cost per step | — | — | E-step and $`k\times k`$ solves | $`O(dk)`$ per component |

## 📐 Theory at a Glance

[`tests/test_geometry.py`](tests/test_geometry.py) checks the information identities numerically. Here $`R`$ is the units
ratio $`\max_i\sigma_i/\min_i\sigma_i`$, $`s_j`$ the signal-to-noise ratios of the factors and $`\rho_j^2=s_j/(1+s_j)`$.

| Result | Statement (informal) | What it means for the optimizer |
| :-- | :-- | :-- |
| **Unit-free information** | in studentized coordinates the Fisher information depends on $`B`$ only; the loading block has the eigenvalues $`0,\ \frac{s_j}{1+s_j},\ \frac{2s_j}{(1+s_j)^2},\ \frac{s_j+s_l}{(1+s_j)(1+s_l)}`$, all at most one | step sizes mean the same thing for every variable, data set and unit system |
| **Raw coordinates** | the raw mean block has condition number at least $`R^2(1-h^2_{\max})`$; in the frame it is $`1+s_1`$ | Adam faces the square of the units ratio, StudentizedAdam does not |
| **EM is a frame method** | $`G=G_{\mathrm c}-G_{\mathrm{mis}}`$ with $`G_{\mathrm c}=\mathrm{diag}(I,I,2I)`$; near a solution an EM step is a unit gradient step in the frame | StudentizedAdam adds adaptive moments to the coordinates EM already uses |
| **Parameter expansion** | along the latent directions $`\zeta,\Gamma`$ the information ratios are $`\rho_j^2,\rho_j^4\to1`$, against $`\frac1{1+s_j},\frac{2s_j}{(1+s_j)^2}\to0`$ in the plain frame | why the mean also moves along the factors |
| **Equivariance** | the iterates commute with $`x\mapsto Dx+c`$, permutations and sign flips of the variables | no unit system of the data is preferred |
| **Units cost steps** | raw sign descent needs $`\Omega(R)`$ steps on a planted problem; the frame needs $`(U+3\Delta+2)/\eta`$, independent of $`R`$ | the gap grows linearly with the units ratio |
| **Mixtures** | any fixed rescaling of the data leaves a units spread at least $`R_{\mathrm{mix}}`$ between components; the frames leave $`1`$ | standardizing the data cannot replace studentized coordinates |
| **Convergence** | $`\frac1T\sum_t\mathbb E\lVert\hat g(\theta_t)\rVert^2=O(\ln(1+G_\infty^2/\epsilon)/\sqrt T)`$ with unit-free constants | the usual nonconvex rate of Adam, in units the model defines |
| **Statistics** | $`\sqrt n\,w^\star(\hat\theta_n)\Rightarrow\mathcal N(0,G(B^\star)^+)`$; closed-form standard errors of $`e_i`$ and $`h_i^2`$ | the coordinates of the optimizer are those of the standard errors |

## 📊 Results

Every run lasts 2000 epochs with minibatches of 256: a mixture of $`C=20`$ factor analyzers with $`k=32`$ factors fitted to
dequantized pixels in $`[0,1]`$, one run per setting, the same $`k`$-means initialization and data order for every method,
and the test likelihood reported at the epoch of best validation likelihood. Step sizes were chosen on MNIST validation
data after 100 epochs and reused for every data set.

<p align="center"><b>Table 1.</b> Test negative log-likelihood in bits per dimension (lower is better). First row: median units ratio of a fitted component. Gain: reduction against the best of the five other gradient methods. Bold: best gradient method. † diverged later; the entry is the best validation checkpoint before that.</p>

| Optimizer | MNIST | Fashion-MNIST | KMNIST | USPS | CIFAR-10 (gray) | SVHN (gray) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| *Units ratio $`R`$ of a component* | 247 | 211 | 299 | 93 | 3.7 | 5.5 |
| Adam | 4.143 | 5.069 | 6.209 | 5.200 | 6.727 | 5.431 |
| RMSprop | 4.064 | 4.851 | 6.042 | 4.974 | 6.693 | 5.409 |
| Lion | 4.147 | 5.000 | 6.177 | 5.136 | 6.716 | 5.610 |
| SGD (Nesterov) | 5.656 | 7.391 | 7.906 | 7.425 | 7.292 | 6.678 |
| Adam, standardized data | 3.708 | 4.932 | 6.153 | 5.052 | 6.691 | 5.423 |
| **StudentizedAdam (ours)** | **3.521** | **4.696** | **5.953** | **4.853** | **6.667** | **5.349** |
| *Gain over the best baseline* | *+5.1%* | *+3.2%* | *+1.5%* | *+2.4%* | *+0.4%* | *+1.1%* |
| *EM-type methods, for reference* | | | | | | |
| Online EM | 3.714 | 4.704 † | 5.989 | 4.827 | 6.686 † | 5.464 † |
| EM (full batch) | 3.995 | 4.662 | 5.943 | 4.831 | 6.572 | 5.272 |

**What the table shows.** StudentizedAdam is the best of the six adaptive gradient methods on every data set, and it
gets there first: it reaches the best validation likelihood that any other gradient method attains in 2000 epochs
within the first 5 to 40 epochs (Figure 3). Its final lead is largest on MNIST and Fashion-MNIST, where the unique
standard deviations of one component span two orders of magnitude (units ratio $`R\approx10^2`$), and smallest on
the natural images ($`R\approx5`$), as the theory predicts. Full-batch EM, itself a studentized method, remains a
strong reference: it fits better than StudentizedAdam on five data sets, by 0.2–1.5%, but it
needs a full pass over the data per step and overfits MNIST, and online EM diverges on three of the six data sets.

<p align="center">
  <img src="assets/results/validation_curves.png" width="100%" alt="Validation bits per dimension during training for every optimizer on six data sets">
</p>
<p align="center"><i><b>Figure 3.</b> Validation bits per dimension during training (epochs on a log scale). Dots: epochs of best validation likelihood; dashed: best value of the other gradient methods; triangles: first epoch at which StudentizedAdam reaches it.</i></p>

<p align="center">
  <img src="assets/results/units_and_strong_factors.png" width="100%" alt="Excess loss against the units ratio, the units ratio between two components and the communality on planted problems, and the test bits per dimension on MNIST with rescaled pixels">
</p>
<p align="center"><i><b>Figure 4.</b> (a–c) Planted factor models: the excess loss of raw optimizers grows by three orders of magnitude with the units ratio, standardizing the data fails when two components live in different units, and strong factors slow every method without latent mixing. (d) MNIST with pixel $`i`$ multiplied by $`10^{u_i}`$, $`u_i\sim\mathrm U[-r,r]`$, from the same start in the new units: the test bits per dimension of StudentizedAdam move by at most 0.002 up to $`r=3`$, those of Adam rise by 45% at $`r=2`$, and Adam, RMSprop and Lion all diverge at $`r=3`$ (crosses).</i></p>


<p align="center">
  <img src="assets/results/communality_and_variance.png" width="100%" alt="Communality of every pixel in four MNIST components for every optimizer, and the distribution of model variance over data variance of the active pixels">
</p>
<p align="center"><i><b>Figure 5.</b> (a) Communality of every pixel in the components closest to four class means of MNIST. Adam, RMSprop and Adam on standardized data explain almost every pixel, background included, by the factors; EM and StudentizedAdam follow the image content. (b) Model variance over within-component data variance of the active pixels: 1 is calibrated.</i></p>

<p align="center">
  <img src="assets/results/step_sizes.png" width="60%" alt="Test bits per dimension on MNIST after 2000 epochs for step sizes from a tenth to ten times the selected step size of every gradient method">
</p>
<p align="center"><i><b>Figure 6.</b> Step sizes on MNIST: test bits per dimension after 2000 epochs from η/10 to 10η around the selected step size η of every gradient method (rings). Triangles: above the axis; crosses: diverged. Over the whole sweep the best baseline, Adam on standardized data at 3.706, stays 5.0% above StudentizedAdam at its selected step size (3.521).</i></p>

<p align="center"><b>Table 2.</b> Ablations: test bits per dimension of StudentizedAdam (first row) and change of each variant against it (positive: worse).</p>

| Variant | MNIST | Fashion-MNIST | KMNIST | CIFAR-10 (gray) |
| :-- | :-: | :-: | :-: | :-: |
| **StudentizedAdam** | **3.521** | **4.696** | **5.953** | **6.667** |
| without the factor directions $`\zeta`$ of the mean | +0.4% | −0.1% | 0.0% | 0.0% |
| fixed data units instead of $`\sigma`$ | **+5.6%** | **+5.1%** | **+3.4%** | +0.4% |
| rotation-invariant second moments | 0.0% | +0.2% | +0.2% | 0.0% |
| partial units $`\tau`$ | +0.3% | +0.1% | −0.1% | 0.0% |

Measuring the steps in fixed units of the data instead of the current unique standard deviations loses most of the gain
wherever the units ratio is large; the other design choices change the likelihood by at most 0.4%.

<p align="center">
  <img src="assets/results/number_of_factors.png" width="62%" alt="Test bits per dimension against the number of factors per component on MNIST and KMNIST">
</p>
<p align="center"><i><b>Figure 7.</b> Number of factors per component on MNIST and KMNIST (2000 epochs each). StudentizedAdam is the best gradient method at every k, and its lead grows with k (MNIST: from 0.3% at k=8 to 5.6% at k=64).</i></p>

## 💻 Installation

StudentizedAdam needs Python 3.10 or newer and PyTorch 2.1 or newer.

```bash
git clone https://github.com/Hik289/manifold_student_optimization.git
cd manifold_student_optimization

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The experiments and the analysis scripts need a few more packages:

```bash
python -m pip install -e ".[experiments]"
```

## 🚀 Quick Start

`StudentizedAdam` updates a mixture of factor analyzers given as an `MFA` module (or as a dict of the tensors `a`, `mu`,
`L`, `e`), like any optimizer: `zero_grad`, `backward`, `step`.

```python
import torch
from studentizedadam import MFA, StudentizedAdam

X = torch.rand(10000, 784)                         # your data, one row per observation
model = MFA(d=784, n_components=20, n_factors=32).init_kmeans(X)
opt = StudentizedAdam(model, lr=1e-2)              # a step moves each variable by about lr unique standard deviations

for step in range(1000):
    xb = X[torch.randint(len(X), (256,))]
    loss = -model.log_prob(xb).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

print(model.communalities().shape)                 # (20, 784): share of every variable explained by the factors
```

A small CPU demo fits a planted mixture whose unique standard deviations span three orders of magnitude:

```bash
python examples/quickstart.py
```

```text
test NLL per dimension  planted model  -1.8013
                        Adam           -1.6016
                        StudentizedAdam -1.7980
```

<details>
<summary><b>What is in the package</b> (click to expand)</summary>
<br>

| Name | What it is |
| :-- | :-- |
| `StudentizedAdam(params, lr, betas, eps, units, mean_frame, load_v, z_v, load_factor)` | the optimizer; the defaults are StudentizedAdam as described above, the options give its variants and ablations |
| `make_optimizer(name, P, lr)` | every optimizer of the experiments by name (`ours`, `adam`, `rmsprop`, `lion`, `sgdm`, `adam_std`, `ours_tau`, `ours_lf`, ...; see `OPTIMIZERS`) |
| `MFA(d, n_components, n_factors)` | a mixture of factor analyzers as a module, with `log_prob`, `communalities`, `unique_std` and `init_kmeans` |
| `mfa_loglik`, `comp_logpdf`, `responsibilities` | log-densities through the Woodbury identity, $`O(dk^2)`$ per component and observation |
| `partial_std`, `communalities` | partial (anti-image) standard deviations $`\tau_i`$ and communalities $`h_i^2`$ |
| `estep_stats`, `mstep`, `OnlineEM` | full-batch EM and online EM (Cappé and Moulines) for mixtures of factor analyzers |
| `studentizedadam.train_mfa` | the training script of every image experiment |
| `studentizedadam.planted_sgd` | the planted factor models |

</details>

## 🧪 Reproducing the Experiments

**Data.** All six data sets are downloaded by torchvision; CIFAR-10 and SVHN are converted to gray levels:

```bash
python scripts/download_data.py                    # writes data/ (or $STUDENTIZEDADAM_DATA)
```

**Runs.** Every run is one line of a job list in `experiments/jobs/`. `scripts/reproduce.sh` runs one family,
several jobs at a time per GPU, and writes one JSON record (arguments and curves) and the fitted parameters per run to
`runs/`:

```bash
bash scripts/reproduce.sh main     --gpus 0,1 --per-gpu 4   # Table 1: 6 data sets x 9 optimizers
bash scripts/reproduce.sh ablation --gpus 0,1               # ablations on MNIST, Fashion-MNIST, KMNIST, CIFAR-10
bash scripts/reproduce.sh units    --gpus 0,1               # MNIST with pixels rescaled by 10^U(-r, r)
bash scripts/reproduce.sh lr       --gpus 0,1               # step sizes eta/10 ... 10 eta around the selected ones
bash scripts/reproduce.sh k        --gpus 0,1               # k in {8, 16, 64} factors per component
bash scripts/reproduce.sh ppca     --gpus 0,1               # start from per-component PPCA fits
bash scripts/reproduce.sh logit    --gpus 0                 # MNIST in logit space
bash scripts/reproduce.sh planted  --gpus cpu --per-gpu 8   # planted factor models (CPU, float64)
bash scripts/reproduce.sh pilots   --gpus 0,1               # step-size selection, 100 epochs
```

One run of the main table takes about an hour on a shared GPU (2000 epochs of MNIST); online EM takes about eight.

**Summaries.** The logged results of all runs are in `analysis/results/raw/`: `final/` holds the main comparison,
the MNIST and Fashion-MNIST ablations and the logit runs, `v2_kmeans/` the units sweep, the step sizes, the number of
factors and the KMNIST and CIFAR-10 ablations, `v2_ppca/` the PPCA start, `planted/` the planted models and
`pilot1/`, `pilot2/` the step-size pilots (`final/units_r*` is an earlier units sweep). `analysis/run_all.sh` writes
one table of test bits per dimension per family to `analysis/out/summary.md`, and, given the fitted parameters, the
calibration, per-image and conditioning summaries. Copy your own `runs/` into `analysis/results/raw/` to summarize
new runs.

```bash
bash analysis/run_all.sh
```

| Family | Job list | Runs | Hardware | Result |
| :-- | :-- | --: | :-- | :-- |
| Main comparison | `main.txt` | 54 | GPU | Table 1, validation curves |
| Ablations | `ablation.txt` | 16 | GPU | ablation table |
| Heterogeneous units | `units.txt` | 15 | GPU | rescaled MNIST |
| Step sizes | `lr.txt` | 20 | GPU | step-size sweep |
| Number of factors | `k.txt` | 24 | GPU | $`k\in\{8,16,64\}`$ |
| PPCA start | `ppca.txt` | 54 | GPU | initialization from per-component PPCA |
| Logit space | `logit.txt` | 3 | GPU | logit-space comparison |
| Planted models | `planted.txt` | 19 | CPU | units ratio, two components, strong factors |
| Step-size pilots | `pilots/pilot_k8.txt`, `pilots/pilot_k32.txt` | 113 | GPU | step sizes, pilot tables |

## ✅ Tests

```bash
python -m pytest tests -q
```

The tests check the Woodbury log-density, the partial standard deviations and Guttman's ordering against dense linear
algebra; that the Fisher information in studentized coordinates does not change under a change of units, equals its
closed form in $`B`$, and that its loading block has its closed-form spectrum; that StudentizedAdam and its variants
commute exactly with $`x\mapsto Dx+c`$ while Adam does not; that a first step moves every coordinate by at most
$`\eta`$ standard deviations; and that EM increases the likelihood.

## 📁 Repository Structure

```text
.
├── src/studentizedadam/        # the package
│   ├── optim.py                #   StudentizedAdam, Lion and every optimizer of the experiments by name
│   ├── mfa.py                  #   Woodbury log-density, partial standard deviations, communalities, MFA module
│   ├── em.py                   #   full-batch EM and online EM
│   ├── data.py                 #   the six image data sets, dequantized on the fly
│   ├── train_mfa.py            #   training script of the image experiments
│   └── planted_sgd.py          #   planted factor models with fresh minibatches
├── experiments/                # job lists of every run, the job queue and the selected step sizes
│   ├── jobs/                   #   main, ablation, units, logit, planted, pilots/
│   ├── make_jobs.py
│   ├── runner.py
│   └── lr_final.json
├── analysis/                   # summaries of the logged results
│   ├── results/                #   logged results of every run
│   ├── summarize.py            #   one table of test bits per dimension per family
│   └── run_all.sh
├── scripts/                    # download_data.py, reproduce.sh
├── examples/quickstart.py
├── tests/
├── assets/                     # README figures
├── data/README.md              # expected layout of the data sets
├── pyproject.toml
└── requirements.txt
```

## 🔁 Reproducibility Notes

- **Protocol.** Every image run lasts 2000 epochs; all methods start from the same $`k`$-means initialization and see the
  minibatches in the same order. The unique standard deviations of every method are floored at the dequantization noise
  $`1/(256\sqrt{12})`$. Step sizes are chosen on validation data, and the test likelihood is read at the best validation
  epoch.
- **Single runs.** Every setting is run once, and a gap of more than 3% counts as an effect;
  differences of a few tenths of a percent may lie within the variation between runs.
- **Records.** Each run writes its arguments and its full training history to one JSON file; the files in
  `analysis/results/` are the records of the runs reported above.
- **Determinism.** The job lists fix every argument of every run. CPU runs repeat exactly; GPU runs can differ in the
  last digits because of nondeterministic kernels.
- **Not tracked.** Data sets, fitted parameters (`*.pt`) and logs are not part of the repository.

## 📝 Citation

If you use this code, please cite the repository (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{studentizedadam,
  title   = {StudentizedAdam: Unit-Free Adaptive Optimization of Factor Models},
  author  = {{The StudentizedAdam authors}},
  url     = {https://github.com/Hik289/manifold_student_optimization},
  version = {1.0.0},
  year    = {2026}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
