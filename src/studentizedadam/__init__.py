"""StudentizedAdam: adaptive optimization of factor analyzers in studentized coordinates.

Public API:

    StudentizedAdam     the optimizer (Adam in the uniqueness frame of every mixture component)
    MFA                 a mixture of factor analyzers as a torch module (parameters a, mu, L, e)
    make_optimizer      every optimizer of the experiments by name (see OPTIMIZERS)
    mfa_loglik, comp_logpdf, responsibilities, partial_std, communalities
    estep_stats, mstep, OnlineEM   full-batch EM and online EM for mixtures of factor analyzers
"""
from .mfa import MFA, comp_logpdf, communalities, mfa_loglik, partial_std, responsibilities
from .optim import OPTIMIZERS, Lion, StudentizedAdam, make_optimizer
from .em import OnlineEM, estep_stats, mstep

__version__ = '1.0.0'
__all__ = ['StudentizedAdam', 'MFA', 'make_optimizer', 'OPTIMIZERS', 'Lion', 'mfa_loglik', 'comp_logpdf',
           'responsibilities', 'partial_std', 'communalities', 'estep_stats', 'mstep', 'OnlineEM']
