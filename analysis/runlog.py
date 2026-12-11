"""Read a training log (runs/<family>/<data>/<method>.json) the same way in every table and figure.

An evaluation is valid when its training, validation and test likelihoods are finite and none exceeds the bound that
the floor on the unique standard deviations allows. With sigma_i >= sigma_min in the units of pixel i, every component
has det Sigma_c >= det Psi_c >= prod_i sigma_i^2, so the mixture density is at most (2 pi)^{-d/2} prod_i sigma_i^{-1}
and the negative log-likelihood per dimension of the original pixels is at least -1/2 log(2 pi) - log sigma_min (the
log-Jacobian of rescaled pixels cancels against the floor, which is set in the units of each pixel). A run counts as
diverged from its first invalid evaluation, and its entry is the best validation epoch before that, as in Table 2.

Over all runs this rule changes one entry: Adam at r = 3 of the units sweep, whose single-precision Woodbury
evaluation at epoch 80 returns a likelihood about 11 nats per dimension above the bound; the run returns NaN at
epoch 140.
"""
import json, math

LOG2, LOG256 = math.log(2.0), math.log(256.0)


def nll_bound(args):
    """Lowest negative log-likelihood per dimension (nats) that the floor allows, or None (no floor, logit space)."""
    s = float(args.get('sig_min') or 0.0)
    if s <= 0 or args.get('space', 'raw') != 'raw':
        return None
    return 0.5 * math.log(2 * math.pi) + math.log(s)


def bpd(v):
    """Bits per dimension of the 8-bit pixels from nats per dimension of the [0,1] dequantized pixels."""
    return (v + LOG256) / LOG2 if v is not None and math.isfinite(v) else None


def _valid(h, lo):
    vals = [h.get(k) for k in ('train', 'val', 'test')]
    if any(v is None or not math.isfinite(v) for v in vals):
        return False
    return lo is None or all(v >= lo - 1e-9 for v in vals)


def read(path):
    """Return a dict with
       status  'ok' or 'diverged@<epoch>' (first invalid evaluation, or the logged divergence if earlier),
       best    {'ep','train','val','test'} at the best validation epoch among the valid evaluations (or None),
       final   {'ep','train','val','test'} at the last evaluation if the run finished, else None,
       hist    the valid evaluations, in order,
       args    the run arguments."""
    r = json.load(open(path))
    args = r.get('args', {})
    lo = nll_bound(args)
    status = str(r.get('status', 'ok'))
    hist = []
    for h in r.get('hist', []):
        if not _valid(h, lo):
            ep = h.get('ep')
            logged = int(status.split('@')[1]) if status.startswith('diverged@') else None
            status = f'diverged@{min(ep, logged) if logged is not None else ep}'
            break
        hist.append(h)
    # repeated rows (the history logs the best evaluation twice) are harmless for min()
    best = min(hist, key=lambda h: h['val']) if hist else None
    final = hist[-1] if (hist and status == 'ok') else None
    return {'status': status, 'best': best, 'final': final, 'hist': hist, 'args': args}


def diverged(run):
    return run['status'].startswith('diverged')


def div_epoch(run):
    return int(run['status'].split('@')[1]) if diverged(run) else None
