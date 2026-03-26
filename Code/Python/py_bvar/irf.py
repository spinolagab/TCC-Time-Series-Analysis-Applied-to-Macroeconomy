"""
Impulse Response Function (IRF) module.
Translation of calculate_IRF.m, Historical_decomposition.m, and related functions.

Functions:
    calculate_irf: Compute IRF via companion matrix powers
    fevd: Forecast Error Variance Decomposition
    historical_decomposition: Attribute variable changes to shocks over time
    irf_with_bounds: IRF with confidence bands
"""

import numpy as np
from typing import Tuple, Dict, Optional
import pandas as pd
from . import utils


def calculate_irf(Companion: np.ndarray,
                  N: int,
                  p: int,
                  A0: np.ndarray,
                  horizon: int = 40) -> np.ndarray:
    """
    Calculate Impulse Response Functions (IRFs) from structural shocks.
    
    Equivalent to MATLAB: calculate_IRF.m
    
    The IRF at horizon h is computed as:
    IRF(:, h) = reshape(J @ Companion^h @ J' @ A0, [], 1)
    
    where J = [I_N, 0] selector matrix, A0 = structural impact matrix (Cholesky or identified)
    
    Parameters
    ----------
    Companion : np.ndarray
        Companion matrix (pN, pN)
    N : int
        Number of variables
    p : int
        Number of lags
    A0 : np.ndarray
        Structural impact matrix (N, N), typically lower triangular Cholesky
    horizon : int, optional
        Number of periods for IRF calculation, default 40
    
    Returns
    -------
    IRF : np.ndarray
        IRF matrix (N*N, horizon+1)
        Column h contains vectorized response at horizon h
        Rows correspond to each variable × shock pair
    """
    N_shocks = A0.shape[1]
    IRF = np.full((N * N_shocks, horizon + 1), np.nan)
    
    # Selector matrix J = [I_N, 0]
    J = utils.selector_matrix(N, p)
    
    # Calculate IRF for each horizon
    for h in range(horizon + 1):
        # Companion^h
        if h == 0:
            C_h = np.eye(p * N)
        else:
            C_h = np.linalg.matrix_power(Companion, h)
        
        # J @ Companion^h @ J' @ A0 (in vectorized form)
        # This gives N × N_shocks matrix, reshaped to (N × N_shocks, 1) for each shock
        response = J @ C_h @ J.T @ A0
        IRF[:, h] = response.flatten()
    
    return IRF


def fevd(IRF: np.ndarray,
         N: int,
         horizon: int,
         cum_vars: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute Forecast Error Variance Decomposition (FEVD) from IRFs.
    
    FEVD shows the percentage of forecast error variance in each variable
    explained by each shock over different horizons.
    
    Parameters
    ----------
    IRF : np.ndarray
        IRF matrix (N*N, horizon+1) from calculate_irf
    N : int
        Number of variables
    horizon : int
        Number of periods
    cum_vars : np.ndarray, optional
        Indices of variables for which to cumulate IRF (e.g., log-levels),
        default None (no cumulation)
    
    Returns
    -------
    FEVD : np.ndarray
        FEVD matrix (N, N, horizon+1)
        FEVD[i, j, h] = % of variance in variable i explained by shock j at horizon h
    """
    N_shocks = IRF.shape[0] // N
    FEVD = np.zeros((N, N_shocks, horizon + 1))
    
    for h in range(horizon + 1):
        # Extract IRF at horizon h
        IRF_h = IRF[:, h].reshape(N, N_shocks)  # (N variables, N shocks)
        
        # If cumulation needed, integrate (cumsum) IRF
        if cum_vars is not None:
            for var_idx in cum_vars:
                if h > 0:
                    IRF_h[var_idx, :] = np.sum(IRF[:, :h+1].reshape(N, N_shocks, h+1)[var_idx, :, :], axis=1)
        
        # Square and sum over shocks to get total forecast error variance
        irf_sq = IRF_h ** 2
        total_var = np.sum(irf_sq, axis=1, keepdims=True)
        
        # Normalize to percentage (avoid division by zero)
        with np.errstate(divide='ignore', invalid='ignore'):
            FEVD[:, :, h] = np.where(total_var > 1e-10, 100 * irf_sq / total_var, 0)
    
    return FEVD


def historical_decomposition(A0: np.ndarray,
                             Companion: np.ndarray,
                             residuals: np.ndarray,
                             N: int,
                             p: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate Historical Decomposition: attribute variable movements to structural shocks.
    
    Equivalent to MATLAB: Historical_decomposition.m
    
    Shows how much of each variable's path over time is attributable to each shock.
    
    HD[i, t, j] = contribution of shock j to variable i at time t
    
    Parameters
    ----------
    A0 : np.ndarray
        Structural impact matrix (N, N)
    Companion : np.ndarray
        Companion matrix (pN, pN)
    residuals : np.ndarray
        Reduced-form residuals (T, N)
    N : int
        Number of variables
    p : int
        Number of lags
    
    Returns
    -------
    HD : np.ndarray
        Historical decomposition (N, T, N)
        HD[i, t, j] = contribution of shock j to changes in variable i by time t
    ss : np.ndarray
        Structural shocks (T, N): eps_t = A0^{-1} @ u_t
    """
    T = residuals.shape[0]
    
    # Recover structural shocks: eps_t = (A0^{-1})' @ u_t
    A0_inv = np.linalg.inv(A0)
    ss = (residuals @ A0_inv.T).T  # Shape (N, T)
    
    # Selector matrix J
    J = utils.selector_matrix(N, p)
    
    # Historical decomposition
    HD = np.full((N, T, N), np.nan)  # (N variables, T time periods, N shocks)
    
    for t in range(T):
        for shock_idx in range(N):
            # Contribution of shock_idx to each variable up to time t
            contrib = np.zeros(N)
            
            for lag_idx in range(t + 1):
                # Companion^lag_idx
                if lag_idx == 0:
                    C = np.eye(p * N)
                else:
                    C = np.linalg.matrix_power(Companion, lag_idx)
                
                # IRF contribution: J @ Companion^lag @ J' @ A0 @ delta_shock
                # where delta_shock extracts shock_idx
                impulse_response = J @ C @ J.T @ A0[:, shock_idx]  # (N,)
                
                # Shock at time t-lag_idx
                if t - lag_idx >= 0:
                    contrib += impulse_response * ss[shock_idx, t - lag_idx]
            
            HD[:, t, shock_idx] = contrib
    
    return HD, ss


def irf_to_dataframe(IRF: np.ndarray,
                     var_names: Optional[list] = None,
                     shock_names: Optional[list] = None) -> Dict[str, pd.DataFrame]:
    """
    Convert IRF array to pandas DataFrames for easier manipulation/plotting.
    
    Parameters
    ----------
    IRF : np.ndarray
        IRF matrix (N*N, horizon+1)
    var_names : list, optional
        Variable names, default ['var_0', 'var_1', ...]
    shock_names : list, optional
        Shock names, default ['shock_0', 'shock_1', ...]
    
    Returns
    -------
    irf_dict : Dict[str, pd.DataFrame]
        Dictionary with keys 'shock_0', 'shock_1', etc.
        Each value is DataFrame: rows=variables, columns=horizons
    """
    N = int(np.sqrt(IRF.shape[0]))
    horizon = IRF.shape[1] - 1
    
    if var_names is None:
        var_names = [f'var_{i}' for i in range(N)]
    if shock_names is None:
        shock_names = [f'shock_{i}' for i in range(N)]
    
    irf_dict = {}
    for shock_idx in range(N):
        irf_shock = IRF[shock_idx*N:(shock_idx+1)*N, :]
        df = pd.DataFrame(irf_shock,
                         index=var_names,
                         columns=range(horizon + 1))
        irf_dict[shock_names[shock_idx]] = df
    
    return irf_dict


def cumulative_irf(IRF: np.ndarray,
                   N: int,
                   cum_indices: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute cumulative IRF for integrated variables (log-levels, prices, etc.).
    
    Parameters
    ----------
    IRF : np.ndarray
        IRF matrix (N*N, horizon+1)
    N : int
        Number of variables
    cum_indices : np.ndarray, optional
        Indices of variables to cumulate, default None (all)
    
    Returns
    -------
    IRF_cum : np.ndarray
        Cumulative IRF matrix (N*N, horizon+1)
    """
    if cum_indices is None:
        cum_indices = np.arange(N)
    
    IRF_cum = IRF.copy()
    horizon = IRF.shape[1] - 1
    
    for var_idx in cum_indices:
        for shock_idx in range(N):
            row_idx = shock_idx * N + var_idx
            for h in range(1, horizon + 1):
                IRF_cum[row_idx, h] += IRF_cum[row_idx, h - 1]
    
    return IRF_cum


def irf_with_standard_errors(IRF_draws: np.ndarray,
                             alpha: float = 0.16) -> Dict[str, np.ndarray]:
    """
    Compute IRF point estimate and confidence bands from posterior draws.
    
    Parameters
    ----------
    IRF_draws : np.ndarray
        Posterior IRF draws (N*N, horizon+1, n_draws)
    alpha : float, optional
        Significance level for credible interval, default 0.16 (68% interval)
        (alpha=0.05 for 90%, alpha=0.025 for 95%)
    
    Returns
    -------
    result : Dict[str, np.ndarray]
        Dictionary containing:
        - 'point': Point estimate (median or mean)
        - 'lower': Lower credible bound
        - 'upper': Upper credible bound
        - 'std': Standard deviation across draws
    """
    quantiles = np.quantile(IRF_draws, [alpha/2, 0.5, 1 - alpha/2], axis=2)
    
    return {
        'lower': quantiles[0, :, :],
        'point': quantiles[1, :, :],
        'upper': quantiles[2, :, :],
        'std': np.std(IRF_draws, axis=2),
        'mean': np.mean(IRF_draws, axis=2),
    }


def shock_contribution_over_time(HD: np.ndarray,
                                 var_indices: Optional[np.ndarray] = None) -> pd.DataFrame:
    """
    Summarize shock contributions to specific variables over time.
    
    Parameters
    ----------
    HD : np.ndarray
        Historical decomposition (N variables, T time, N shocks)
    var_indices : np.ndarray, optional
        Indices of variables to summarize, default all
    
    Returns
    -------
    contribution_df : pd.DataFrame
        DataFrame with time index, columns for each shock
    """
    N_var, T, N_shock = HD.shape
    
    if var_indices is None:
        var_indices = np.arange(N_var)
    
    # Average contribution across specified variables
    contribution = np.mean(HD[var_indices, :, :], axis=0)  # (T, N_shock)
    
    df = pd.DataFrame(contribution, columns=[f'shock_{i}' for i in range(N_shock)])
    
    return df
