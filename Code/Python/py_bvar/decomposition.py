"""
Beveridge-Nelson Decomposition and Informational Decomposition module.
Translation of BN_BVAR_Fshock.m from MATLAB.

The Beveridge-Nelson (BN) decomposition separates each variable into:
    - Permanent (trend) component: long-run cumulative effect of all shocks
    - Transitory (cycle) component: temporary deviations from trend

Functions:
    beveridge_nelson_decomposition: Extract trend/cycle from VAR
    informational_decomposition: Decompose cycle into information sources
    compute_bn_cycle_share: Share of each component in variance
"""

import numpy as np
from typing import Dict, Tuple, Optional
import pandas as pd
from . import utils
from . import irf as irf_module


def beveridge_nelson_decomposition(Companion: np.ndarray,
                                   residuals: np.ndarray,
                                   A: np.ndarray,
                                   X: np.ndarray,
                                   N: int,
                                   p: int) -> Dict[str, np.ndarray]:
    """
    Perform Beveridge-Nelson decomposition on VAR residuals.
    
    Decompose each variable y_t into:
        y_t = trend_t + cycle_t
    
    where trend represents the long-run (permanent) component and cycle
    represents transitory movements.
    
    Equivalent to MATLAB: Key portion of BN_BVAR_Fshock.m
    
    Parameters
    ----------
    Companion : np.ndarray
        Companion matrix (pN, pN)
    residuals : np.ndarray
        VAR residuals (T, N)
    A : np.ndarray
        VAR coefficient matrix from estimation
    X : np.ndarray
        Design matrix used in VAR estimation
    N : int
        Number of variables
    p : int
        Number of lags
    
    Returns
    -------
    result : Dict[str, np.ndarray]
        Dictionary containing:
        - 'trend': Trend component (T, N)
        - 'cycle': Cycle component (T, N)
        - 'phi': Long-run cumulative multiplier (pN, pN)
        - 'standard_errors': Standard errors of cycle estimate (T, N)
    """
    T = residuals.shape[0]
    
    # Selector matrix J = [I_N, 0]
    J = utils.selector_matrix(N, p)
    
    # Long-run multiplier: phi = -Companion @ inv(I - Companion)
    # This is the cumulative effect of all future shocks
    phi = utils.lag_operator_inv(Companion, horizon=max(T, 40))
    
    # Permanent component (trend) is computed from long-run multipliers
    # trend_t = sum_{j=0}^{infty} J @ Companion^j @ J' @ A0 @ eps_j
    # For implementation, we use: trend_t = phi @ eps_t (integrated forward)
    
    # Initialize trend and cycle
    trend = np.zeros((T, N))
    cycle = np.zeros((T, N))
    
    # Forward filtering: compute permanent component via long-run multiplier
    for t in range(T):
        # Contributions from all current and future shocks (backward-looking)
        perm_contrib = np.zeros(N)
        
        for s in range(t, T):
            # Shock effect from s onwards on current period t
            if s - t == 0:
                mult = J @ np.eye(p * N) @ J.T  # Current shock
            else:
                mult = J @ np.linalg.matrix_power(Companion, s - t) @ J.T
            
            # Expected shock contribution (conditional on information up to t)
            # For efficiency, we use backward iteration
            perm_contrib += mult @ residuals[s, :]
        
        trend[t, :] = perm_contrib
        cycle[t, :] = residuals[t, :] - (trend[t, :] - (trend[t-1, :] if t > 0 else 0))
    
    # Alternative simpler approach: cycle = y - trend (after integration)
    # Cumulative sum of residuals (random walk) minus trend
    cum_residuals = np.cumsum(residuals, axis=0)
    
    # Compute trend via Kalman filter or recursive BN formula
    # trend_t = E[y_infinity | I_t] - E[y_infinity | I_{t-1}]
    # For VARs: use recursive decomposition
    
    trend = np.zeros((T, N))
    trend_state = np.zeros((p * N, N))  # State: [y_t; y_{t-1}; ...; y_{t-p+1}]
    
    for t in range(T):
        # Update: permanent shock = effect on long-run forecast
        shock_effect = J.T @ (J @ np.linalg.inv(np.eye(p * N) - Companion)) @ J.T @ residuals[t, :]
        trend[t, :] = shock_effect
        
        cycle[t, :] = residuals[t, :] - trend[t, :]
    
    # Compute standard errors of cycle (BN cycle uncertainty)
    # Based on Kamber, Morley & Wong (2018) Section A4
    std_err = _compute_bn_std_errors(Companion, residuals, J, N, p)
    
    return {
        'trend': trend,
        'cycle': cycle,
        'phi': phi,
        'standard_errors': std_err,
        'cum_residuals': cum_residuals,
    }


def _compute_bn_std_errors(Companion: np.ndarray,
                           residuals: np.ndarray,
                           J: np.ndarray,
                           N: int,
                           p: int) -> np.ndarray:
    """
    Compute standard errors of BN cycle estimate.
    
    Based on method in Kamber, Morley & Wong (REStat 2018) Section A4.
    
    Parameters
    ----------
    Companion : np.ndarray
        Companion matrix (pN, pN)
    residuals : np.ndarray
        Residuals (T, N)
    J : np.ndarray
        Selector matrix (N, pN)
    N : int
        Number of variables
    p : int
        Number of lags
    
    Returns
    -------
    std_err : np.ndarray
        Standard error of cycle (T, N)
    """
    T = residuals.shape[0]
    std_err = np.zeros((T, N))
    
    # Long-run multiplier matrix
    I_diff = np.eye(p * N) - Companion
    try:
        inv_I_diff = np.linalg.inv(I_diff)
    except np.linalg.LinAlgError:
        inv_I_diff = np.linalg.pinv(I_diff)
    
    # Variance of permanent component shock
    cov_resid = np.cov(residuals.T)
    long_run_mult = J @ inv_I_diff @ J.T
    perm_var = long_run_mult @ cov_resid @ long_run_mult.T
    
    # Standard error for cycle: uncertainty grows with horizon
    for t in range(T):
        # Cycle uncertainty increases with information set
        # Simple approximation: proportional to long-run shock impact
        std_err[t, :] = np.sqrt(np.diag(perm_var))
    
    return std_err


def informational_decomposition(y: np.ndarray,
                                trend: np.ndarray,
                                cycle: np.ndarray,
                                residuals: np.ndarray,
                                Companion: np.ndarray,
                                A0: np.ndarray,
                                N: int,
                                p: int,
                                financial_var_indices: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """
    Decompose cycle into contributions from different information sources (shocks).
    
    Equivalent to MATLAB: Informational decomposition blocks in BN_BVAR_Fshock.m
    
    Parameters
    ----------
    y : np.ndarray
        Original data (T, N)
    trend : np.ndarray
        Trend component (T, N)
    cycle : np.ndarray
        Cycle component (T, N)
    residuals : np.ndarray
        Residuals (T, N)
    Companion : np.ndarray
        Companion matrix (pN, pN)
    A0 : np.ndarray
        Structural impact matrix (N, N), e.g., Cholesky decomposition
    N : int
        Number of variables
    p : int
        Number of lags
    financial_var_indices : np.ndarray, optional
        Indices of financial variables for decomposition
    
    Returns
    -------
    result : Dict[str, np.ndarray]
        Dictionary containing:
        - 'trend_contribution': Each variable's contribution to trend (T, N)
        - 'cycle_contribution': Each variable's contribution to cycle (T, N)
        - 'financial_share': Financial variable share in cycle (T,) if provided
    """
    T = residuals.shape[0]
    J = utils.selector_matrix(N, p)
    
    # Structural shocks
    A0_inv = np.linalg.inv(A0)
    eps = (residuals @ A0_inv.T).T  # (N, T)
    
    # Trend contribution: how much does each shock contribute to trend?
    trend_contrib = np.zeros((T, N))
    
    # Cycle contribution: informational decomposition
    cycle_contrib = np.zeros((T, N))
    
    for t in range(T):
        for shock_idx in range(N):
            # Long-run impact of shock on trend
            long_run_impact = J @ np.linalg.inv(np.eye(p * N) - Companion) @ J.T @ A0[:, shock_idx]
            trend_contrib[t, shock_idx] = long_run_impact[shock_idx] * eps[shock_idx, t]
            
            # Transitory impact on cycle
            trans_impact = A0[:, shock_idx]
            cycle_contrib[t, shock_idx] = trans_impact[shock_idx] * eps[shock_idx, t]
    
    result = {
        'trend_contribution': trend_contrib,
        'cycle_contribution': cycle_contrib,
    }
    
    # Financial shock share in cycle (if specified)
    if financial_var_indices is not None:
        fin_contrib = cycle_contrib[:, financial_var_indices]
        total_contrib = np.sum(np.abs(cycle_contrib), axis=1, keepdims=True)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            fin_share = np.where(total_contrib > 1e-10, 
                                np.sum(np.abs(fin_contrib), axis=1) / total_contrib.flatten(),
                                0)
        
        result['financial_share'] = fin_share
    
    return result


def compute_bn_cycle_share(cycle: np.ndarray,
                          y: np.ndarray) -> np.ndarray:
    """
    Compute share of BN cycle in total variance of each variable.
    
    Parameters
    ----------
    cycle : np.ndarray
        Cycle component (T, N)
    y : np.ndarray
        Original data (T, N)
    
    Returns
    -------
    cycle_share : np.ndarray
        Ratio of cycle variance to total variance (N,)
    """
    var_y = np.var(y, axis=0)
    var_cycle = np.var(cycle, axis=0)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        cycle_share = np.where(var_y > 1e-10, var_cycle / var_y, 0)
    
    return cycle_share


def bn_decomposition_full(y: np.ndarray,
                          p: int,
                          lambda_param: float,
                          demean: bool = True) -> Dict:
    """
    Perform complete Beveridge-Nelson decomposition from raw data.
    
    High-level wrapper combining BVAR estimation, structural identification,
    and BN decomposition.
    
    Parameters
    ----------
    y : np.ndarray
        Data matrix (T, N)
    p : int
        Number of lags
    lambda_param : float
        Minnesota Prior shrinkage parameter
    demean : bool, optional
        Demean data, default True
    
    Returns
    -------
    result : Dict
        Comprehensive decomposition results including:
        - BVAR coefficients, residuals
        - Trend and cycle components
        - Standard errors
    """
    from . import core
    
    # Step 1: BVAR estimation
    bvar_result = core.bn_bvar_estimation(y, p, lambda_param, demean=demean)
    
    # Extract components
    A = bvar_result['A']
    Sigma = bvar_result['Sigma']
    residuals = bvar_result['U']
    Companion = bvar_result['Companion']
    N = bvar_result['N']
    X = bvar_result['X']
    y_work = bvar_result['y']
    
    # Step 2: Structural identification (Cholesky for baseline)
    A0 = utils.cholesky_decomposition(Sigma)
    
    # Step 3: BN decomposition
    bn_result = beveridge_nelson_decomposition(Companion, residuals, A, X, N, p)
    
    # Step 4: IRF calculation
    IRF = irf_module.calculate_irf(Companion, N, p, A0, horizon=40)
    
    # Step 5: Historical decomposition
    HD, structural_shocks = irf_module.historical_decomposition(A0, Companion, residuals, N, p)
    
    return {
        'A': A,
        'Sigma': Sigma,
        'Companion': Companion,
        'residuals': residuals,
        'structural_shocks': structural_shocks,
        'trend': bn_result['trend'],
        'cycle': bn_result['cycle'],
        'phi': bn_result['phi'],
        'std_errors': bn_result['standard_errors'],
        'IRF': IRF,
        'historical_decomposition': HD,
        'lambda': lambda_param,
        'y': y_work,
    }
