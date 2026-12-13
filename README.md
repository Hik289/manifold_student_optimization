<div align="center">

<h1>AdaUnit: Unit-Free Adaptive<br>Optimization of Factor Models</h1>

<p>
  <a href="#-installation"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="#-installation"><img alt="PyTorch 2.1+" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/Hik289/manifold_student_optimization/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/Hik289/manifold_student_optimization/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
</p>

<p>Official PyTorch implementation of <b>AdaUnit</b>, an adaptive optimizer that runs Adam in the units of the model.</p>

<p>
  <a href="#-at-a-glance"><b>At a Glance</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-theory"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-experiments"><b>Reproduce</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/adaunit_overview.png" width="100%" alt="One iteration of AdaUnit on a factor-analyzer component. Top center: the frame gradient carries the gradient into the local units of the model, Adam steps there, and the frame map carries the step back; beside it, the Fisher information of the mean in raw coordinates and, free of the unique standard deviations, in frame coordinates. Boxes: the uniqueness frame B = S^-1 Lambda, the gradient pullback, the frame map and block split, the latent mean gradient, Adam in the uniqueness frame for all four blocks, the Adam direction and update of the loadings, and the updates of the mean and of the log scales with their floor.">
</p>

<div align="center">

<sub><b>Figure 1. One iteration of AdaUnit.</b> Adam steps in the local units of the model and the frame map <i>J<sub>t</sub></i> carries the step back (top center); in these units the Fisher information of the mean, (<i>I</i>&nbsp;+&nbsp;<i>B<sub>t</sub>B<sub>t</sub></i><sup>⊤</sup>)<sup>−1</sup>, contains no <i>σ<sub>i</sub></i>. Boxes: the update on the matrices of one component.</sub>

</div>

> Factor analysis does not depend on the units of the variables, but Adam does. Adam moves every parameter by about
> the same raw amount, which on MNIST is ten standard deviations of a background pixel but only 0.04 of a stroke
> pixel. **AdaUnit** measures every step in the current unique standard deviation of its variable, separately in every
> mixture component, keeps Adam's moments in these coordinates and maps the step back. It costs about the same as
> Adam, is not affected by any rescaling of the data, and moves in the same coordinates as EM.

## 📌 At a Glance

| Topic | Summary |
| :-- | :-- |
| **Problem** | Fit a factor analyzer $`x=\mu+\Lambda z+S\varepsilon`$ with $`S=\mathrm{diag}(\sigma)`$, or a mixture of them, by minibatch gradients when the unique standard deviations $`\sigma_i`$ span orders of magnitude, as for the background and stroke pixels of an image. |
| **Method** | Adam in the frame coordinates $`\mathrm d\mu=S\omega+\Lambda\zeta`$, $`\mathrm d\Lambda=S\beta`$, $`\mathrm de=\epsilon`$ of every component, for $`O(dk)`$ extra operations per component. |
| **Key quantity** | The standardized loadings $`B=S^{-1}\Lambda`$. They fix the communalities $`h_i^2=\lVert b_i\rVert^2/(1+\lVert b_i\rVert^2)`$, the signal-to-noise ratios $`s_j`$ of the factors and the whole Fisher information in frame coordinates. |
| **Results** | On six image data sets, AdaUnit is the best gradient method for a mixture of 20 factor analyzers with 32 factors, by up to 5.1% in test bits per dimension, and it reaches the best value of any other gradient method within 5 to 40 epochs instead of 800 to 2000. |
| **Included** | The installable package, the training code and the job list of every run, the logged results of all runs, a script that summarizes them, and tests that check the theory numerically. |
| **Fast check** | `python -m pytest tests -q` (18 tests, a few seconds) and `python examples/quickstart.py` (under a minute on a CPU). |
| **Full reproduction** | `bash scripts/reproduce.sh <family>`, then `bash analysis/run_all.sh`. |

## 🧩 Method

<p align="center">
  <img src="assets/adaunit_intuition.png" width="100%" alt="Three panels joined by arrows. (1) Pixels live on different scales: the mean and the log-scale unique standard deviations of one MNIST component; background pixels have sigma about 1e-3, stroke pixels about 0.25, a units ratio of about 226. (2) Fixed units fail: one raw step of Adam is 10 standard deviations of a background pixel and 0.04 of a stroke pixel, and standardized data use one ruler per pixel, too coarse where the pixel is background and too fine where it is stroke. (3) AdaUnit: the step of every component is measured in its own unique standard deviations, so the loss contours of all components are round; the Fisher information depends on B only, EM is unit-step descent in the same coordinates, and the optimizer commutes with every rescaling of the data.">
</p>

<div align="center">

<sub><b>Figure 2. Why units matter.</b> (1) Within one MNIST component the unique standard deviations span a ratio of about 226. (2) One raw step of Adam is 10 standard deviations of a background pixel and 0.04 of a stroke pixel, and standardized data cannot suit a pixel that is background in one component and stroke in another. (3) AdaUnit measures every step in the unique standard deviations of its own component.</sub>

</div>

**The model.** A factor analyzer with $`k\lt d`$ factors has a mean $`\mu`$, loadings $`\Lambda\in\mathbb R^{d\times k}`$
and log unique standard deviations $`e`$, with $`\sigma=\exp(e)`$, $`S=\mathrm{diag}(\sigma)`$ and covariance
$`\Sigma=\Lambda\Lambda^\top+S^2`$. A change of units $`x\mapsto Dx+c`$ with a positive diagonal $`D=\mathrm{diag}(\delta)`$
maps $`(\mu,\Lambda,e)`$ to $`(D\mu+c,\,D\Lambda,\,e+\log\delta)`$ and leaves the communalities, the standardized
loadings $`B=S^{-1}\Lambda`$ and the likelihood (up to $`\log\det D`$) unchanged.

**Frame coordinates.** AdaUnit measures every displacement of a component in the unique standard deviations of that
component,

```math
\mathrm d\mu=S\,\omega+\Lambda\,\zeta,\qquad \mathrm d\Lambda=S\,\beta,\qquad \mathrm de=\epsilon .
```

Here $`\omega_i`$ and $`\beta_i`$ count unique standard deviations of variable $`i`$, $`\zeta`$ moves the mean along
the factors, and $`\epsilon`$ is a relative change of every $`\sigma_i`$. In these coordinates, with $`\zeta=0`$, the
Fisher information depends on $`B`$ alone,

```math
G(B)\bigl[(\omega,\beta,\epsilon)\bigr]=\omega^\top\widetilde\Sigma^{-1}\omega
+\tfrac12\,\mathrm{tr}\bigl(\widetilde\Sigma^{-1}\Xi\,\widetilde\Sigma^{-1}\Xi\bigr),\qquad
\widetilde\Sigma=BB^\top+I,\quad \Xi=\beta B^\top+B\beta^\top+2\,\mathrm{diag}(\epsilon),
```

and the complete-data information of EM is the constant $`\mathrm{diag}(I,I,2I)`$.

**One update.** Given a minibatch gradient $`(g_\mu,g_\Lambda,g_e)`$ of the negative log-likelihood, AdaUnit carries
the gradient into frame coordinates, keeps Adam's moments there, and maps the step back with the frame of the current
iterate:

```math
\begin{aligned}
&\hat g_\omega=\sigma\odot g_\mu,\quad \hat g_\zeta=\Lambda^\top g_\mu,\quad \hat g_\beta=S\,g_\Lambda,\quad \hat g_\epsilon=g_e &&\text{frame gradient}\\
&u_b=\hat m_b\big/\bigl(\sqrt{\hat v_b}+\epsilon_0\bigr),\qquad b\in\{\omega,\zeta,\beta,\epsilon\} &&\text{Adam in every block}\\
&\mu\leftarrow\mu-\eta\,(S u_\omega+\Lambda u_\zeta),\quad \Lambda\leftarrow\Lambda-\eta\,S u_\beta,\quad e\leftarrow\max(e-\eta\,u_\epsilon,\,\underline e) &&\text{step in the units of the model}
\end{aligned}
```

A mixture does this for every component with the responsibility-weighted gradients and runs Adam on the mixture
logits. A step moves the loadings and the unique part of the mean of variable $`i`$ by at most $`\eta\chi_\infty`$ of
its unique standard deviations, where $`\chi_\infty`$ depends only on Adam's $`\beta_1`$ and $`\beta_2`$, and it
changes $`\sigma_i`$ by at most a factor $`e^{\eta\chi_\infty}`$. Every iterate is a valid model, whatever the step
size.

| | Adam | Adam on standardized data | EM / online EM | **AdaUnit** |
| :-- | :-: | :-: | :-: | :-: |
| Step measured in | raw units | one fixed unit per variable | unique s.d. of each component | **unique s.d. of each component** |
| Equivariant to $`x\mapsto Dx+c`$ | $`\color{#e5534b}\times`$ | $`\color{#2da44e}\checkmark`$ | $`\color{#2da44e}\checkmark`$ | $`\color{#2da44e}\checkmark`$ |
| Units follow each component during training | $`\color{#e5534b}\times`$ | $`\color{#e5534b}\times`$ | $`\color{#2da44e}\checkmark`$ | $`\color{#2da44e}\checkmark`$ |
| Adaptive moments on minibatches | $`\color{#2da44e}\checkmark`$ | $`\color{#2da44e}\checkmark`$ | $`\color{#e5534b}\times`$ | $`\color{#2da44e}\checkmark`$ |
| Extra cost per step | – | – | E-step and $`k\times k`$ solves | $`O(dk)`$ per component |

## 📐 Theory

The paper proves the results below. [`tests/test_geometry.py`](tests/test_geometry.py) checks the information
identities numerically.

| Result | Statement |
| :-- | :-- |
| **Unit-free information** | $`G=G(B)`$; the spectrum of the loading block $`G_{\beta\beta}`$ lies in $`[0,1]`$ and is known in closed form |
| **Raw conditioning** | $`\kappa(F_{\mu\mu})\ge R^2(1-h^2_{\max})`$, versus $`\kappa(G_{\omega\omega})=1+s_1`$ in frame coordinates |
| **Steps and equivariance** | $`\lVert u\rVert_\infty\le\chi_\infty`$, and $`\theta'_t=\phi_{D,c}(\theta_t)`$ for every $`t`$ |
| **EM** | $`G=G_{\mathrm c}-G_{\mathrm{mis}}`$ with $`G_{\mathrm c}=\mathrm{diag}(I,I,2I)`$; EM moves every row by $`\tilde\lambda_i^+=\tilde\lambda_i-\sigma_i\hat C^{-1}\hat g_i`$ |
| **Parameter expansion** | fractions $`\rho_j^2,\rho_j^4`$ of the complete information along $`\zeta,\Gamma`$, versus $`\frac{1}{1+s_j},\frac{2s_j}{(1+s_j)^2}`$ along $`\omega,\beta`$ |
| **Units cost steps** | $`T_{\mathrm{raw}}\ge R\,\frac{\Delta-\varpi(\varepsilon)}{2\varpi(\varepsilon)}`$, versus $`T_{\mathrm{frame}}\le\frac{U+3\Delta+2}{\eta}`$ whatever $`R`$ |
| **Mixtures** | $`\min_D R(D)=R_{\mathrm{mix}}`$, and $`\kappa(X_A)\ge R_{\mathrm{mix}}^2`$ for every shared frame $`A`$, versus $`1`$ for AdaUnit |
| **Floor** | $`\inf f_n=-\infty`$ for $`C\ge2`$ components, versus a minimizer for every floor $`\underline\sigma\gt0`$ |
| **Convergence** | $`\mathbb E\lVert\hat g(\bar\theta)\rVert^2=O(\log T/\sqrt T)`$, and $`f(\theta_t)-f_\star\le(1-\eta\lambda_r)^t\,(f(\theta_0)-f_\star)`$ near a nondegenerate minimum |
| **Raw rate** | $`\varrho(\mathcal M^{\mathrm{raw}}_\eta)\ge1-\frac{2(1+s_1)}{R^2+1+s_1}`$ for every step size $`\eta`$ |
| **Stationary points** | $`\mathbb E[\gamma_c(x)(x_i-\mu_{c,i})^2]=\bar\gamma_c\Sigma_{c,ii}`$ |
| **Statistics** | $`\sqrt n\,(\hat h_i^2-h_i^2)\Rightarrow\mathcal N\bigl(0,\,2(1-h_i^2)^2(2h_i^2-1+q_i)\bigr)`$ |

**Notation.** $`R=\max_i\sigma_i/\min_i\sigma_i`$ is the units ratio of a component and $`R_{\mathrm{mix}}`$ the
largest ratio of the unique standard deviations of one variable across components; $`s_j`$ is the signal-to-noise ratio
of factor $`j`$ and $`\rho_j^2=s_j/(1+s_j)`$. $`F`$ is the information in raw coordinates, $`\kappa`$ a condition number,
$`\hat g`$ the frame gradient, $`\phi_{D,c}`$ the change of units $`x\mapsto Dx+c`$ and $`\gamma_c`$ the
responsibility of component $`c`$. $`T_{\mathrm{raw}}`$ and $`T_{\mathrm{frame}}`$ count the steps of raw and frame sign
descent from a start $`\Delta`$ standard deviations and $`U`$ log units away, and $`q_i\ge1`$ is the unit-free price of
estimating the factors.

## 📊 Results

**Protocol.** Every method fits a mixture of $`C=20`$ factor analyzers with $`k=32`$ factors to dequantized pixels in
$`[0,1]`$, from the same $`k`$-means initialization, with minibatches of 256 for 2000 epochs and the floor
$`\underline\sigma=1/(256\sqrt{12})`$, the standard deviation of the dequantization noise. CIFAR-10 and SVHN are used
in gray levels. The step size of every method was tuned once on MNIST validation data and reused for every data set,
and every setting is run once. We report the test negative log-likelihood in bits per dimension at the epoch of best
validation likelihood.

<div align="center">

<sub><b>Table 1. Test negative log-likelihood</b> in bits per dimension (lower is better). First row: units ratio <i>R</i> of the median component of the EM fit. Gain: reduction against the best other gradient method. Bold: best gradient method. ‡: best epoch of a run that diverged later.</sub>

</div>

| Optimizer | MNIST | Fashion-MNIST | KMNIST | USPS | CIFAR-10 | SVHN |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| *Units ratio $`R`$ of a component* | *247* | *211* | *299* | *93* | *3.7* | *5.5* |
| Adam | 4.143 | 5.069 | 6.209 | 5.200 | 6.727 | 5.431 |
| RMSprop | 4.064 | 4.851 | 6.042 | 4.974 | 6.693 | 5.409 |
| Lion | 4.147 | 5.000 | 6.177 | 5.136 | 6.716 | 5.610 |
| SGD (Nesterov) | 5.656 | 7.391 | 7.906 | 7.425 | 7.292 | 6.678 |
| Adam, standardized data | 3.708 | 4.932 | 6.153 | 5.052 | 6.691 | 5.423 |
| **AdaUnit (ours)** | **3.521** | **4.696** | **5.953** | **4.853** | **6.667** | **5.349** |
| *Gain over the best baseline* | *+5.1%* | *+3.2%* | *+1.5%* | *+2.4%* | *+0.4%* | *+1.1%* |
| *EM-type methods, for reference* | | | | | | |
| Online EM | 3.714 | 4.704‡ | 5.989 | 4.827 | 6.686‡ | 5.464‡ |
| EM (full batch) | 3.995 | 4.662 | 5.943 | 4.831 | 6.572 | 5.272 |

**AdaUnit is the best gradient method on every data set, and the fastest.** It has the lowest test loss of the six
gradient methods on all six data sets, by up to 5.1%, and it reaches the best value of any other gradient method
within 5 to 40 epochs instead of 800 to 2000 (Figure 3).

**EM overfits rare pixels.** Full-batch EM moves in the same coordinates as AdaUnit and is within 1.5% of it on five
data sets, but it needs a pass over all the data per step, and on MNIST AdaUnit is 12% lower. EM gives a tiny
standard deviation to the pixels that are blank in almost every training image, so the worst test image costs 498
bits per dimension under EM and 18 under AdaUnit. Online EM diverges on three of the six data sets.

<p align="center">
  <img src="assets/results/validation_curves.png" width="100%" alt="Validation bits per dimension during training for every optimizer on six data sets">
</p>

<div align="center">

<sub><b>Figure 3. Validation bits per dimension during training</b> (lower is better; epochs on a log scale). Dashed: best value of the other gradient methods; triangle: the first epoch at which AdaUnit reaches it; dots: epoch of best validation likelihood.</sub>

</div>

**Fixed units inflate the factors.** Adam, RMSprop and Adam on standardized data explain almost every MNIST pixel by
the factors (Figure 4). The median communality of a nearly constant pixel is 1.00 under Adam and 0.06 under AdaUnit,
and the median ratio of model to data variance of a varying pixel, which is one at a stationary point, is 5,264 under
Adam and 2.2 under AdaUnit.

<p align="center">
  <img src="assets/results/communality_and_variance.png" width="100%" alt="Communality of every pixel in four MNIST components for every optimizer, and the distribution of model variance over data variance of the active pixels">
</p>

<div align="center">

<sub><b>Figure 4. What the optimizers fit on MNIST.</b> (a) Communality of every pixel in the components closest to four class means; Adam, RMSprop and Adam on standardized data explain almost every pixel by the factors, background included. (b) Ratio of model to data variance of the active pixels; 1 is calibrated.</sub>

</div>

**Unequal units hurt Adam but not AdaUnit.** On planted models, the excess loss of Adam grows by a factor of 978 from
$`R=1`$ to $`R=10^6`$, and that of Adam on standardized data by a factor of 3,252 over the same range of
$`R_{\mathrm{mix}}`$, while that of AdaUnit does not grow (Figure 5a, b). On MNIST with pixels rescaled by up to
$`10^{\pm r}`$, the test loss of Adam rises by 45% at $`r=2`$, and Adam, RMSprop and Lion all diverge at $`r=3`$,
while that of AdaUnit does not change (Figure 5d).

<p align="center">
  <img src="assets/results/units_and_strong_factors.png" width="100%" alt="Excess loss against the units ratio, the units ratio between two components and the communality on planted problems, and the test bits per dimension on MNIST with rescaled pixels">
</p>

<div align="center">

<sub><b>Figure 5. Units.</b> (a–c) Planted factor models: excess loss against the units ratio <i>R</i> of one component, the units ratio <i>R</i><sub>mix</sub> between two components and the communality <i>h</i><sup>2</sup>; strong factors slow every method without latent mixing. (d) MNIST with every pixel multiplied by its own random factor 10<sup><i>u</i></sup>, <i>u</i>&nbsp;~&nbsp;U[−<i>r</i>,&nbsp;<i>r</i>], from the same start in the new units; squares: diverged.</sub>

</div>

**The gain comes from the units.** Measuring the steps in fixed units of the data instead of the current unique
standard deviations raises the loss by 5.6% on MNIST and 5.1% on Fashion-MNIST, more than the whole gain, while the
other design choices change it by 0.4% or less (Table 2).

<div align="center">

<sub><b>Table 2. Ablations.</b> Test bits per dimension of AdaUnit (first row) and the change of each variant against it (positive: worse).</sub>

</div>

| Variant | MNIST | Fashion-MNIST | KMNIST | CIFAR-10 |
| :-- | :-: | :-: | :-: | :-: |
| **AdaUnit** | **3.521** | **4.696** | **5.953** | **6.667** |
| without the factor directions $`\zeta`$ of the mean | +0.4% | −0.1% | 0.0% | 0.0% |
| fixed data units instead of $`\sigma`$ | **+5.6%** | **+5.1%** | **+3.4%** | +0.4% |
| rotation-invariant second moments | 0.0% | +0.2% | +0.2% | 0.0% |
| partial units $`\tau`$ | +0.3% | +0.1% | −0.1% | 0.0% |

<details>
<summary><b>More results: step sizes and the number of factors</b></summary>
<br>

<p align="center">
  <img src="assets/results/step_sizes.png" width="60%" alt="Test bits per dimension on MNIST after 2000 epochs for step sizes from a tenth to ten times the selected step size of every gradient method">
</p>

<div align="center">

<sub><b>Figure 6. Step sizes on MNIST.</b> Test bits per dimension after 2000 epochs from <i>η</i>/10 to 10<i>η</i> around the selected step size <i>η</i> of every gradient method (rings). Triangles: above the plotted range; open square: diverged; EM and online EM have no step size (lines). Over the whole sweep the best baseline, Adam on standardized data at 3.706, stays 5.0% above AdaUnit at its selected step size (3.521).</sub>

</div>

<p align="center">
  <img src="assets/results/number_of_factors.png" width="62%" alt="Test bits per dimension against the number of factors per component on MNIST and KMNIST">
</p>

<div align="center">

<sub><b>Figure 7. Number of factors per component</b> on MNIST and KMNIST (2000 epochs each). AdaUnit is the best gradient method at every <i>k</i> but ties on KMNIST with eight factors, and its lead grows with <i>k</i>: on MNIST from 0.3% at <i>k</i>&nbsp;=&nbsp;8 to 5.6% at <i>k</i>&nbsp;=&nbsp;64.</sub>

</div>

</details>

## 💻 Installation

AdaUnit needs Python 3.10 or newer and PyTorch 2.1 or newer.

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

`AdaUnit` takes a mixture of factor analyzers as an `MFA` module (or as a dict of the tensors `a`, `mu`, `L`, `e`) and
is used like any PyTorch optimizer: `zero_grad`, `backward`, `step`.

```python
import torch
from adaunit import MFA, AdaUnit

X = torch.rand(10000, 784)               # your data, one row per observation
model = MFA(d=784, n_components=20, n_factors=32).init_kmeans(X)
opt = AdaUnit(model, lr=1e-2)            # a step moves a variable by about lr unique s.d.

for step in range(1000):
    xb = X[torch.randint(len(X), (256,))]
    loss = -model.log_prob(xb).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

print(model.communalities().shape)       # (20, 784): communality of every variable
```

A small CPU demo fits a planted mixture whose unique standard deviations span three orders of magnitude, with Adam
and with AdaUnit from the same start:

```bash
python examples/quickstart.py
```

```text
test NLL per dimension  planted model  -1.8013
                        Adam           -1.6016
                        AdaUnit        -1.7980
fitted unique standard deviations span 1.0e-03 ... 1.0e+00
```

<details>
<summary><b>What is in the package</b></summary>
<br>

| Name | What it is |
| :-- | :-- |
| `AdaUnit(params, lr, betas, eps, units, mean_frame, load_v, z_v, load_factor)` | the optimizer; the defaults give AdaUnit as described above, and the options give its variants and ablations |
| `make_optimizer(name, P, lr)` | every optimizer of the experiments by name (`ours`, `adam`, `rmsprop`, `lion`, `sgdm`, `adam_std`, `ours_tau`, `ours_lf`, ...; see `OPTIMIZERS`) |
| `MFA(d, n_components, n_factors)` | a mixture of factor analyzers as a module, with `log_prob`, `communalities`, `unique_std` and `init_kmeans` |
| `mfa_loglik`, `comp_logpdf`, `responsibilities` | log-densities through the Woodbury identity, $`O(dk^2)`$ per component and observation |
| `partial_std`, `communalities` | partial (anti-image) standard deviations $`\tau_i`$ and communalities $`h_i^2`$ |
| `estep_stats`, `mstep`, `OnlineEM` | full-batch EM and online EM (Cappé and Moulines) for mixtures of factor analyzers |
| `adaunit.train_mfa` | the training script of every image experiment |
| `adaunit.planted_sgd` | the planted factor models |

</details>

## 🧪 Reproducing the Experiments

**Data.** torchvision downloads all six data sets; CIFAR-10 and SVHN are converted to gray levels.

```bash
python scripts/download_data.py                    # writes data/ (or $ADAUNIT_DATA)
```

**Runs.** Every run is one line of a job list in `experiments/jobs/`. `scripts/reproduce.sh` runs one family,
several jobs at a time per GPU, and writes one JSON record (arguments and curves) and the fitted parameters of every
run to `runs/`.

```bash
bash scripts/reproduce.sh main     --gpus 0,1 --per-gpu 4   # Table 1, Figure 3
bash scripts/reproduce.sh ablation --gpus 0,1               # Table 2
bash scripts/reproduce.sh units    --gpus 0,1               # Figure 5d: rescaled pixels
bash scripts/reproduce.sh lr       --gpus 0,1               # Figure 6: step sizes
bash scripts/reproduce.sh k        --gpus 0,1               # Figure 7: number of factors
bash scripts/reproduce.sh ppca     --gpus 0,1               # start from PPCA fits
bash scripts/reproduce.sh logit    --gpus 0                 # MNIST in logit space
bash scripts/reproduce.sh planted  --gpus cpu --per-gpu 8   # Figure 5a-c: planted models
bash scripts/reproduce.sh pilots   --gpus 0,1               # step-size pilots, 100 epochs
```

One run of the main table takes about an hour on a shared GPU (2000 epochs of MNIST); online EM takes about eight.

**Summaries.** The logged results of all runs are in `analysis/results/raw/`:

- `final/`: the main comparison, the MNIST and Fashion-MNIST ablations and the logit runs (`final/units_r*` is an
  earlier units sweep);
- `v2_kmeans/`: the rescaled pixels, the step sizes, the number of factors and the KMNIST and CIFAR-10 ablations;
- `v2_ppca/`: the PPCA start;
- `planted/`: the planted models;
- `pilot1/`, `pilot2/`: the step-size pilots.

`analysis/run_all.sh` writes one table of test bits per dimension per family to `analysis/out/summary.md` and, given
the fitted parameters, the calibration, per-image and conditioning summaries. To summarize new runs, copy your
`runs/` into `analysis/results/raw/`.

```bash
bash analysis/run_all.sh
```

| Family | Job list | Runs | Hardware | Result |
| :-- | :-- | --: | :-- | :-- |
| Main comparison | `main.txt` | 54 | GPU | Table 1, Figure 3 |
| Ablations | `ablation.txt` | 16 | GPU | Table 2 |
| Rescaled pixels | `units.txt` | 15 | GPU | Figure 5d |
| Step sizes | `lr.txt` | 20 | GPU | Figure 6 |
| Number of factors | `k.txt` | 24 | GPU | Figure 7 |
| PPCA start | `ppca.txt` | 54 | GPU | initialization from per-component PPCA |
| Logit space | `logit.txt` | 3 | GPU | MNIST in logit space |
| Planted models | `planted.txt` | 21 | CPU | Figure 5a–c |
| Step-size pilots | `pilots/*.txt` | 119 | GPU | selected step sizes |

## ✅ Tests

```bash
python -m pytest tests -q
```

The 18 tests check that

- the Woodbury log-density, the partial standard deviations and Guttman's ordering agree with dense linear algebra;
- the Fisher information in frame coordinates does not change under a change of units, equals its closed form in
  $`B`$ and has the closed-form spectrum in its loading block;
- AdaUnit and its variants commute exactly with $`x\mapsto Dx+c`$, while Adam does not;
- a first step moves every coordinate by at most $`\eta`$ standard deviations;
- EM increases the likelihood.

## 📁 Repository Structure

```text
.
├── src/adaunit/            # the package
│   ├── optim.py            #   AdaUnit, Lion and every optimizer of the experiments by name
│   ├── mfa.py              #   log-densities, communalities, the MFA module
│   ├── em.py               #   full-batch EM and online EM
│   ├── data.py             #   the six image data sets, dequantized on the fly
│   ├── train_mfa.py        #   training script of the image experiments
│   ├── planted.py          #   planted factor models
│   └── planted_sgd.py      #   planted models and mixtures with fresh minibatches
├── experiments/            # job lists, the job queue and the selected step sizes
│   ├── jobs/               #   main, ablation, units, lr, k, ppca, logit, planted, pilots/
│   ├── make_jobs.py
│   ├── runner.py
│   └── lr_final.json
├── analysis/               # summaries of the logged results
│   ├── results/            #   logged results of every run
│   ├── summarize.py        #   one table of test bits per dimension per family
│   └── run_all.sh
├── scripts/                # download_data.py, reproduce.sh
├── examples/quickstart.py
├── tests/
├── assets/                 # README figures
├── data/README.md          # expected layout of the data sets
├── pyproject.toml
└── requirements.txt
```

## 🔁 Reproducibility Notes

- **Protocol.** Every image run lasts 2000 epochs. All methods start from the same $`k`$-means initialization and see
  the minibatches in the same order, and the unique standard deviations of every method are floored at the
  dequantization noise $`1/(256\sqrt{12})`$. Step sizes are chosen on validation data, and the test likelihood is read
  at the best validation epoch.
- **Single runs.** Every setting is run once, and a gap of more than 3% counts as an effect; differences of a few
  tenths of a percent may lie within the variation between runs.
- **Records.** Every run writes its arguments and its full training history to one JSON file; the files in
  `analysis/results/` are the records of the runs reported above.
- **Determinism.** The job lists fix every argument of every run. CPU runs repeat exactly; GPU runs can differ in the
  last digits because of nondeterministic kernels.
- **Not tracked.** Data sets, fitted parameters (`*.pt`) and logs are not part of the repository.

## 📝 Citation

If you use this code, please cite the repository (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{adaunit,
  title   = {AdaUnit: Unit-Free Adaptive Optimization of Factor Models},
  author  = {{The AdaUnit authors}},
  url     = {https://github.com/Hik289/manifold_student_optimization},
  version = {1.0.0},
  year    = {2026}
}
```

## 📜 License

This repository is released under the MIT License. See [`LICENSE`](LICENSE).
