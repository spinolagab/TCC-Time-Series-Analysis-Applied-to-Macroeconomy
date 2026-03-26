"""
Bayesian VAR with Beveridge-Nelson Decomposition (Python Translation)
Translation from Berger, Richter & Wong (2022) MATLAB replication code

Modules:
    - core: OLS VAR estimation, Minnesota Prior regularization
    - irf: Impulse Response Function, FEVD, Historical Decomposition
    - decomposition: Beveridge-Nelson cycle extraction, Informational decomposition
    - identification: Structural identification (Cholesky, Penalty Function, Sign Restrictions)
    - posterior: Posterior simulation, posterior IRF distributions
    - utils: Matrix utilities, normalization helpers
"""

__version__ = "0.1.0"
__author__ = "Translation from Berger, Richter & Wong (2022)"

from . import core
from . import irf
from . import decomposition
from . import identification
from . import utils

__all__ = ['core', 'irf', 'decomposition', 'identification', 'utils']
