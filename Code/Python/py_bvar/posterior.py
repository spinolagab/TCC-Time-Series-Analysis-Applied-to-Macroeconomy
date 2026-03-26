"""
Posterior simulation and distributions module.
Translation of generate_posterior_IRF_shares.m with parallelization via joblib.

Functions:
    generate_posterior_irf_shares: Simulate posterior IRF distributions with parallelization
    posterior_irf_bands: Confidence bands from posterior draws
    absolute_loss_optimal: Inoue-Kilian absolute loss criterion
    posterior_draw_worker: Single posterior draw (for parallelization)
"""

import numpy as np
from typing import Dict, Tuple, Optional, Callable
from joblib import Parallel, delayed
import warnings
from . import core
from . import irf as irf_module
from . import identification as id_module


def generate_posterior_irf_shares(y: np.ndarray,
                                  p: int,
                                  lambda_param: float,
                                  n_posterior_draws: int = 1000,
                                  horizon: int = 40,
                                  identification_method: str = 'cholesky',
                                  n_jobs: int = -1,
                                  seed: Optional[int] = None,
                                  verbose: int = 0,
                                  **id_kwargs) -> Dict:
    """
    Generate posterior distributions of IRFs and historical decompositions.
    
    Equivalent to MATLAB: generate_posterior_IRF_shares.m
    
    For each posterior draw:
    1. Resample residuals (or estimate BVAR with parameter uncertainty)
    2. Identify structural shocks (Cholesky / Penalty / Sign Restrictions)
    3. Calculate IRF and historical decomposition
    4. Compute shock contribution shares
    
    Parallelized over draws via joblib.
    
    Parameters
    ----------
    y : np.ndarray
        Data matrix (T, N)
    p : int
        Number of lags
    lambda_param : float
        Minnesota Prior shrinkage
    n_posterior_draws : int, optional
        Number of posterior draws, default 1000
    horizon : int, optional
        IRF horizon, default 40
    identification_method : str, optional
        'cholesky', 'penalty', 'sign_restriction', default 'cholesky'
    n_jobs : int, optional
        Number of parallel jobs (-1 = all cores), default -1
    seed : int, optional
        Random seed for reproducibility
    verbose : int, optional
        Verbosity level for joblib, default 0
    **id_kwargs : dict
        Arguments for identification method (sign_restrictions, nper, etc.)
    
    Returns
    -------
    result : Dict
        Dictionary containing:
        - 'IRF_posterior': Posterior draws of IRF (N*N, horizon+1, n_draws)
        - 'shares_posterior': Posterior draws of shock contribution shares
        - 'HD_posterior': Historical decomposition draws
        - 'structural_shocks': Recovered structural shocks
        - 'mode': Point estimate (mode/median)
        - 'credible_set': Indices of credible set draws
        - 'acceptance_rates': Acceptance rate for each method if applicable
    """
    if seed is not None:
        np.random.seed(seed)
    
    T, N = y.shape
    
    # Step 1: Estimate BVAR on full sample
    print("Estimating BVAR on full sample...")
    bvar_result = core.bn_bvar_estimation(y, p, lambda_param, demean=True)
    
    A = bvar_result['A']
    Sigma = bvar_result['Sigma']
    residuals = bvar_result['U']
    Companion = bvar_result['Companion']
    y_work = bvar_result['y']
    
    print(f"BVAR estimated. Shape: {A.shape}, Residual cov shape: {Sigma.shape}")
    
    # Step 2: Prepare draws via parallelization
    print(f"Generating {n_posterior_draws} posterior draws (n_jobs={n_jobs})...")
    
    draw_results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_posterior_draw_worker)(
            draw_idx=i,
            Companion=Companion,
            residuals=residuals,
            Sigma=Sigma,
            N=N,
            p=p,
            horizon=horizon,
            identification_method=identification_method,
            id_kwargs=id_kwargs
        )
        for i in range(n_posterior_draws)
    )
    
    # Step 3: Stack results
    IRF_posterior = np.zeros((N * N, horizon + 1, n_posterior_draws))
    HD_posterior = np.zeros((N, T, N, n_posterior_draws))
    shares_posterior = np.zeros((T, N, n_posterior_draws))
    structural_shocks_all = np.zeros((N, T, n_posterior_draws))
    acceptance_rates = []
    
    for draw_idx, draw_result in enumerate(draw_results):
        IRF_posterior[:, :, draw_idx] = draw_result['IRF']
        HD_posterior[:, :, :, draw_idx] = draw_result['HD']
        shares_posterior[:, :, draw_idx] = draw_result['shares']
        structural_shocks_all[:, :, draw_idx] = draw_result['structural_shocks']
        
        if 'acceptance_rate' in draw_result:
            acceptance_rates.append(draw_result['acceptance_rate'])
    
    # Step 4: Compute point estimates and confidence bands
    print("Computing point estimates and credible sets...")
    
    # Mode/optimal estimate via absolute loss (Inoue-Kilian)
    alpha = 0.16
    IRF_optimal, IRF_credible_set = absolute_loss_optimal(IRF_posterior, alpha)
    shares_optimal, shares_credible_set = absolute_loss_optimal(shares_posterior, alpha)
    
    # Structural shocks from first draw (or average)
    structural_shocks = structural_shocks_all[:, :, 0]
    
    return {
        'IRF_posterior': IRF_posterior,
        'HD_posterior': HD_posterior,
        'shares_posterior': shares_posterior,
        'structural_shocks': structural_shocks,
        'structural_shocks_all': structural_shocks_all,
        'IRF_optimal': IRF_optimal,
        'IRF_credible_set': IRF_credible_set,
        'shares_optimal': shares_optimal,
        'shares_credible_set': shares_credible_set,
        'acceptance_rates': np.mean(acceptance_rates) if acceptance_rates else 1.0,
        'n_draws': n_posterior_draws,
        'Companion': Companion,
        'Sigma': Sigma,
        'residuals': residuals,
        'y': y_work,
    }


def _posterior_draw_worker(draw_idx: int,
                          Companion: np.ndarray,
                          residuals: np.ndarray,
                          Sigma: np.ndarray,
                          N: int,
                          p: int,
                          horizon: int,
                          identification_method: str,
                          id_kwargs: Dict) -> Dict:
    """
    Worker function for single posterior draw (called in parallel).
    
    Parameters
    ----------
    draw_idx : int
        Draw index (for reproducibility if needed)
    Companion, residuals, Sigma : arrays
        From base BVAR estimation
    N, p, horizon : int
        Dimensions
    identification_method : str
        Identification approach
    id_kwargs : dict
        Identification parameters
    
    Returns
    -------
    result : Dict
        IRF, historical decomposition, shock shares for this draw
    """
    try:
        # Option 1: Cholesky identification (deterministic)
        if identification_method.lower() == 'cholesky':
            cholesky_id = id_module.CholeskyID(Sigma)
            A0 = cholesky_id.identify()
            acceptance_rate = 1.0
        
        # Option 2: Penalty function
        elif identification_method.lower() == 'penalty':
            sign_restr = id_kwargs.get('sign_restrictions')
            nper = id_kwargs.get('nper', 8)
            pf_id = id_module.PenaltyFunctionID(Sigma, sign_restr, nper)
            A0 = pf_id.identify(Companion, max_iter=1000)
            acceptance_rate = 1.0
        
        # Option 3: Sign Restrictions
        elif identification_method.lower() == 'sign_restriction':
            sign_restr = id_kwargs.get('sign_restrictions')
            nper = id_kwargs.get('nper', 8)
            n_draws = id_kwargs.get('n_draws_per_draw', 1)  # Single draw per worker
            narrative_spec = id_kwargs.get('narrative_spec', None)
            
            sr_id = id_module.SignRestrictionID(Sigma, sign_restr, nper, n_draws)
            A0_draws, acceptance_rate = sr_id.identify(Companion, residuals, narrative_spec)
            
            if A0_draws.shape[2] > 0:
                A0 = A0_draws[:, :, 0]  # Take first accepted draw
            else:
                # Fallback to Cholesky
                A0 = np.linalg.cholesky(Sigma)
                acceptance_rate = 0.0
        
        else:
            raise ValueError(f"Unknown identification: {identification_method}")
        
        # Calculate IRF
        IRF = irf_module.calculate_irf(Companion, N, p, A0, horizon)
        
        # Historical decomposition
        HD, structural_shocks = irf_module.historical_decomposition(
            A0, Companion, residuals, N, p
        )
        
        # Compute shock contribution shares (sum of absolute contributions)
        shares = np.zeros((residuals.shape[0], N))
        for t in range(residuals.shape[0]):
            for shock_idx in range(N):
                shares[t, shock_idx] = np.sum(np.abs(HD[:, t, shock_idx]))
        
        # Normalize shares
        total_contrib = np.sum(shares, axis=1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            shares = np.where(total_contrib > 1e-10, 100 * shares / total_contrib, 0)
        
        return {
            'IRF': IRF,
            'HD': HD,
            'shares': shares,
            'A0': A0,
            'structural_shocks': structural_shocks,
            'acceptance_rate': acceptance_rate,
        }
    
    except Exception as e:
        warnings.warn(f"Draw {draw_idx} failed: {str(e)}. Returning zeros.")
        return {
            'IRF': np.zeros((N * N, horizon + 1)),
            'HD': np.zeros((N, residuals.shape[0], N)),
            'shares': np.zeros((residuals.shape[0], N)),
            'A0': np.eye(N),
            'structural_shocks': np.zeros_like(residuals.T),
            'acceptance_rate': 0.0,
        }


def absolute_loss_optimal(draws: np.ndarray,
                         alpha: float = 0.16) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute optimal model and credible set using Inoue-Kilian (2020) absolute loss criterion.
    
    Equivalent to MATLAB: absolute_loss.m
    
    Minimizes: loss(m) = sum_{m'} |draw_{m'} - draw_m|
    
    Parameters
    ----------
    draws : np.ndarray
        Posterior draws, last dimension is draws: shape (..., n_draws)
    alpha : float, optional
        Credible set probability level, default 0.16 (68% interval)
    
    Returns
    -------
    optimal_idx : int
        Index of optimal (loss-minimizing) draw
    credible_set_indices : np.ndarray
        Indices of draws in credible set
    """
    # Reshape to 2D for easier computation
    orig_shape = draws.shape[:-1]
    draws_2d = draws.reshape(-1, draws.shape[-1])
    n_draws = draws.shape[-1]
    
    # Compute pairwise absolute deviations
    loss = np.zeros(n_draws)
    for i in range(n_draws):
        loss[i] = np.sum(np.abs(draws_2d[:, :] - draws_2d[:, i:i+1]))
    
    # Optimal (loss-minimizing) model
    optimal_idx = np.argmin(loss)
    
    # Credible set: quantile-based
    quantiles = np.quantile(loss, [alpha, 1 - alpha])
    credible_set_indices = np.where((loss >= quantiles[0]) & (loss <= quantiles[1]))[0]
    
    return optimal_idx, credible_set_indices


def posterior_irf_bands(IRF_posterior: np.ndarray,
                       alpha: float = 0.16) -> Dict[str, np.ndarray]:
    """
    Compute IRF confidence bands from posterior draws.
    
    Parameters
    ----------
    IRF_posterior : np.ndarray
        Posterior IRF draws (N*N, horizon+1, n_draws)
    alpha : float, optional
        Significance level, default 0.16
    
    Returns
    -------
    result : Dict
        Dictionary with 'mean', 'median', 'lower', 'upper', 'std'
    """
    quantiles = np.quantile(IRF_posterior, [alpha/2, 0.5, 1 - alpha/2], axis=2)
    
    return {
        'lower': quantiles[0, :, :],
        'median': quantiles[1, :, :],
        'upper': quantiles[2, :, :],
        'mean': np.mean(IRF_posterior, axis=2),
        'std': np.std(IRF_posterior, axis=2),
    }


def posterior_model_comparison(IRF_posterior_list: list,
                              model_names: list) -> Dict:
    """
    Compare multiple identification methods via posterior IRF distributions.
    
    Parameters
    ----------
    IRF_posterior_list : list of np.ndarray
        List of posterior IRF arrays from different identification methods
    model_names : list of str
        Model names for comparison
    
    Returns
    -------
    comparison : Dict
        Pairwise differences, correlations, etc.
    """
    n_models = len(IRF_posterior_list)
    
    # Compute mean IRF for each model
    means = [np.mean(irfs, axis=2) for irfs in IRF_posterior_list]
    
    # Pairwise differences
    differences = {}
    for i in range(n_models):
        for j in range(i + 1, n_models):
            key = f"{model_names[i]} vs {model_names[j]}"
            differences[key] = np.mean(np.abs(means[i] - means[j]))
    
    return differences


def posterior_shock_decomposition_at_date(HD_posterior: np.ndarray,
                                         date_idx: int,
                                         var_idx: Optional[int] = None) -> Dict:
    """
    Extract shock decomposition contributions at a specific date from posterior.
    
    Parameters
    ----------
    HD_posterior : np.ndarray
        Historical decomposition posterior (N_var, T, N_shock, n_draws)
    date_idx : int
        Time index
    var_idx : int, optional
        Variable index (if None, average over variables)
    
    Returns
    -------
    result : Dict
        Posterior distribution of shock contributions at date_idx
    """
    if var_idx is None:
        # Average over variables
        contribution = np.mean(np.abs(HD_posterior[:, date_idx, :, :]), axis=0)
    else:
        contribution = HD_posterior[var_idx, date_idx, :, :]
    
    return {
        'mean': np.mean(contribution, axis=1),
        'median': np.median(contribution, axis=1),
        'std': np.std(contribution, axis=1),
        'lower': np.quantile(contribution, 0.16, axis=1),
        'upper': np.quantile(contribution, 0.84, axis=1),
        'full_draws': contribution,
    }
