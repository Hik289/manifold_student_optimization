"""Optimizers for Gaussian factor models and mixtures of factor analyzers.

StudentizedAdam runs Adam in the studentized coordinates (the uniqueness frame) of every component:

    d mu = sigma * omega + Lambda zeta,    d Lambda = diag(sigma) beta,    d e = epsilon,

so a change of a mean or a loading is measured in the current unique standard deviation sigma_i = exp(e_i) of its
variable (or in the partial standard deviation tau_i for the variant units='tau'), the mean also moves along the
factor directions, and the log unique standard deviations e and the mixture logits are coordinates that need no
units. The frame gradients are

    g_omega = sigma * g_mu,   g_zeta = Lambda^T g_mu,   g_beta = diag(sigma) g_Lambda,   g_epsilon = g_e,

Adam's moments are kept for every block, and the step is mapped back with the frame of the current iterate.
"""
import torch

from .mfa import partial_std


class _Moments:
    """Adam moments for several named blocks, with bias correction factors passed in by the caller."""

    def __init__(self, b1, b2, eps):
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m, self.v = {}, {}

    def direction(self, key, g, bc, vdims=None):
        """Adam direction for gradient g; bc = (1 - b1^t, 1 - b2^t); vdims: dimensions averaged in the second moment."""
        b1, b2 = self.b1, self.b2
        if key not in self.m:
            self.m[key] = torch.zeros_like(g)
            vs = list(g.shape)
            if vdims is not None:
                for dd in vdims:
                    vs[dd] = 1
            self.v[key] = torch.zeros(vs, device=g.device, dtype=g.dtype)
        m, v = self.m[key], self.v[key]
        m.mul_(b1).add_(g, alpha=1 - b1)
        g2 = g * g if vdims is None else (g * g).mean(dim=vdims, keepdim=True)
        v.mul_(b2).add_(g2, alpha=1 - b2)
        mh = m / bc[0]
        vh = v / bc[1]
        return mh / (vh.sqrt() + self.eps)


class StudentizedAdam:
    """Adam in the studentized coordinates of a mixture of factor analyzers.

    Args:
        params: an :class:`~studentizedadam.MFA` module or a dict with tensors ``a`` (C,), ``mu`` (C,d),
            ``L`` (C,d,k) and ``e`` (C,d) (log unique standard deviations) that require gradients.
        lr: step size; every entry of a step moves by at most about ``lr`` unique standard deviations.
        betas, eps: Adam's moment rates and damping.
        units: ``'sigma'`` (unique standard deviations, the method of the paper), ``'tau'`` (partial standard
            deviations) or ``'data'`` (fixed units ``data_units``, which equals Adam on standardized data).
        mean_frame: ``'gen'`` moves the mean along the unique and the factor directions, ``'unique'`` only along
            the unique directions.
        load_v, z_v: ``'entry'`` for entrywise second moments, ``'row'``/``'scalar'`` for rotation-invariant ones.
        load_factor: also move the loadings along their own factor directions (latent mixing, d Lambda += Lambda Gamma).
        data_units: (d,) tensor of fixed units, used when ``units='data'``.
    """

    def __init__(self, params, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, units='sigma', mean_frame='gen',
                 load_v='entry', z_v='entry', load_factor=False, data_units=None):
        P = params.param_dict() if hasattr(params, 'param_dict') else params
        self.P, self.lr = P, lr
        self.units, self.mean_frame = units, mean_frame
        self.load_v, self.z_v, self.load_factor = load_v, z_v, load_factor
        self.data_units = data_units
        self.mom = _Moments(betas[0], betas[1], eps)
        dev = P['mu'].device                                     # b1^t, b2^t kept on the device (CUDA-graph safe)
        self.p1 = torch.ones((), device=dev, dtype=P['mu'].dtype)
        self.p2 = torch.ones((), device=dev, dtype=P['mu'].dtype)

    def zero_grad(self):
        for p in self.P.values():
            p.grad = None

    def state_dict(self):
        return dict(m=self.mom.m, v=self.mom.v, p1=self.p1, p2=self.p2)

    @torch.no_grad()
    def step(self):
        self.p1.mul_(self.mom.b1)
        self.p2.mul_(self.mom.b2)
        t, lr, P = (1 - self.p1, 1 - self.p2), self.lr, self.P
        a, mu, L, e = P['a'], P['mu'], P['L'], P['e']
        if self.units == 'sigma':
            s = torch.exp(e)
        elif self.units == 'tau':
            s = partial_std(L, e)
        elif self.units == 'data':
            s = self.data_units[None, :].expand_as(e)
        else:
            raise ValueError(self.units)
        # mixture logits: plain Adam
        if a.grad is not None:
            a.sub_(lr * self.mom.direction('a', a.grad, t))
        # mean: unique directions (+ factor directions)
        d_eps = self.mom.direction('eps', s * mu.grad, t)
        step_mu = s * d_eps
        if self.mean_frame == 'gen':
            gz = torch.einsum('cdk,cd->ck', L, mu.grad)
            dz = self.mom.direction('z', gz, t, None if self.z_v == 'entry' else [1])
            step_mu = step_mu + torch.einsum('cdk,ck->cd', L, dz)
        # loadings in units of s
        gB = s[:, :, None] * L.grad
        dB = self.mom.direction('B', gB, t, None if self.load_v == 'entry' else [2])
        step_L = s[:, :, None] * dB
        if self.load_factor:
            gR = torch.einsum('cdk,cdl->ckl', L, L.grad)
            dR = self.mom.direction('R', gR, t)
            step_L = step_L + torch.einsum('cdk,ckl->cdl', L, dR)
        # log unique standard deviations: plain Adam
        d_e = self.mom.direction('e', e.grad, t)
        mu.sub_(lr * step_mu)
        L.sub_(lr * step_L)
        e.sub_(lr * d_e)


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al., 2023): sign of an interpolated momentum."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, betas=betas))

    @torch.no_grad()
    def step(self):
        for gr in self.param_groups:
            b1, b2 = gr['betas']
            for p in gr['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                if 'm' not in st:
                    st['m'] = torch.zeros_like(p)
                m = st['m']
                p.add_(torch.sign(m.mul(b1).add(p.grad, alpha=1 - b1)), alpha=-gr['lr'])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


class _GraphOpt:
    """Minimal optimizers with device-side state only (no host synchronization), so that a whole training step
    can be captured in a CUDA graph. They implement exactly the update rules of torch.optim.Adam, RMSprop and
    SGD(nesterov=True) with default arguments."""

    def __init__(self, params, lr):
        self.params, self.lr = params, lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None


class GAdam(_GraphOpt):
    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr)
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.p1 = torch.ones((), device=params[0].device, dtype=params[0].dtype)
        self.p2 = torch.ones((), device=params[0].device, dtype=params[0].dtype)
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def step(self):
        self.p1.mul_(self.b1)
        self.p2.mul_(self.b2)
        bc1, bc2 = 1 - self.p1, 1 - self.p2
        for p, m, v in zip(self.params, self.m, self.v):
            m.mul_(self.b1).add_(p.grad, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(p.grad, p.grad, value=1 - self.b2)
            p.sub_(self.lr * (m / bc1) / ((v / bc2).sqrt() + self.eps))


class GRMSprop(_GraphOpt):
    def __init__(self, params, lr, alpha=0.99, eps=1e-8):
        super().__init__(params, lr)
        self.alpha, self.eps = alpha, eps
        self.v = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def step(self):
        for p, v in zip(self.params, self.v):
            v.mul_(self.alpha).addcmul_(p.grad, p.grad, value=1 - self.alpha)
            p.addcdiv_(p.grad, v.sqrt().add_(self.eps), value=-self.lr)


class GSGDN(_GraphOpt):
    def __init__(self, params, lr, momentum=0.9):
        super().__init__(params, lr)
        self.mu = momentum
        self.buf = [torch.zeros_like(p) for p in params]   # 0.9*0+g = g reproduces torch's first step

    @torch.no_grad()
    def step(self):
        for p, b in zip(self.params, self.buf):
            b.mul_(self.mu).add_(p.grad)
            p.sub_(self.lr * (p.grad + self.mu * b))


#: names accepted by :func:`make_optimizer` and what they are
OPTIMIZERS = {
    'ours': 'StudentizedAdam (unique standard deviations as units, mean along unique and factor directions)',
    'adam': 'Adam', 'rmsprop': 'RMSprop', 'sgdm': 'SGD with Nesterov momentum', 'lion': 'Lion',
    'adam_std': 'Adam on standardized data (fixed units, unique directions only)',
    'ours_data': 'ablation: fixed data units instead of sigma',
    'ours_tau': 'variant: partial standard deviations tau as units',
    'ours_unique': 'ablation: no factor directions for the mean',
    'ours_row': 'variant: rotation-invariant second moments',
    'ours_lf': 'variant: loadings also move along their own factor directions (latent mixing)',
    'ours_lf_unique': 'latent mixing without factor directions for the mean',
    'ours_lf_tau': 'latent mixing with partial standard deviations',
    'ours_lf_row': 'latent mixing with rotation-invariant second moments',
    'ours_lf_data': 'latent mixing with fixed data units',
}


def make_optimizer(name, P, lr, data_units=None, graph=False):
    """Optimizer ``name`` (a key of :data:`OPTIMIZERS`) for the MFA parameters ``P`` (dict or :class:`MFA`)."""
    P = P.param_dict() if hasattr(P, 'param_dict') else P
    plist = [P['a'], P['mu'], P['L'], P['e']]
    if graph and name == 'adam':
        return GAdam(plist, lr)
    if graph and name == 'rmsprop':
        return GRMSprop(plist, lr)
    if graph and name == 'sgdm':
        return GSGDN(plist, lr)
    if name == 'adam':
        return torch.optim.Adam(plist, lr=lr)
    if name == 'rmsprop':
        return torch.optim.RMSprop(plist, lr=lr, alpha=0.99, eps=1e-8)
    if name == 'sgdm':
        return torch.optim.SGD(plist, lr=lr, momentum=0.9, nesterov=True)
    if name == 'lion':
        return Lion(plist, lr=lr)
    if name == 'adam_std':      # Adam on standardized data (fixed global units)
        return StudentizedAdam(P, lr, units='data', mean_frame='unique', data_units=data_units)
    if name == 'ours':          # StudentizedAdam
        return StudentizedAdam(P, lr, units='sigma', mean_frame='gen', load_v='entry', z_v='entry')
    if name == 'ours_data':
        return StudentizedAdam(P, lr, units='data', mean_frame='gen', data_units=data_units)
    if name == 'ours_tau':
        return StudentizedAdam(P, lr, units='tau', mean_frame='gen', load_v='entry', z_v='entry')
    if name == 'ours_unique':
        return StudentizedAdam(P, lr, units='sigma', mean_frame='unique')
    if name == 'ours_row':
        return StudentizedAdam(P, lr, units='sigma', mean_frame='gen', load_v='row', z_v='scalar')
    if name == 'ours_lf':
        return StudentizedAdam(P, lr, units='sigma', mean_frame='gen', load_factor=True)
    if name == 'ours_lf_unique':
        return StudentizedAdam(P, lr, units='sigma', mean_frame='unique', load_factor=True)
    if name == 'ours_lf_tau':
        return StudentizedAdam(P, lr, units='tau', mean_frame='gen', load_factor=True)
    if name == 'ours_lf_row':
        return StudentizedAdam(P, lr, units='sigma', mean_frame='gen', load_v='row', z_v='scalar', load_factor=True)
    if name == 'ours_lf_data':
        return StudentizedAdam(P, lr, units='data', mean_frame='gen', load_factor=True, data_units=data_units)
    raise ValueError(name)
