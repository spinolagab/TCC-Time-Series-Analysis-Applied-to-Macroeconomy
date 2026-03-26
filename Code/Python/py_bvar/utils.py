"""
Utility functions for matrix operations, data processing, and normalization.
Translation from MATLAB helper functions.
"""

import numpy as np
from typing import Tuple, Union
import pandas as pd


def normalize_series(x: np.ndarray, base: float = 1.0) -> np.ndarray:
    """
    Normalize series to base value (default 1.0).
    
    Parameters
    ----------
    x : np.ndarray
        Input series (T,) or (T, N)
    base : float, optional
        Base normalization value, default 1.0
    
    Returns
    -------
    np.ndarray
        Normalized series, same shape as input
    """
    if x.ndim == 1:
        return base * x / x[0]
    else:
        return base * x / x[0, :]


def demean_data(y: np.ndarray) -> np.ndarray:
    """
    Demean multivariate time series.
    
    Parameters
    ----------
    y : np.ndarray
        Data matrix (T, N) where T=periods, N=variables
    
    Returns
    -------
    np.ndarray
        Demeaned data
    """
    return y - np.mean(y, axis=0, keepdims=True)


def backcast_data(y: np.ndarray, p: int) -> np.ndarray:
    """
    Backcast data by prepending p zero rows (for VAR lag structure).
    Corresponds to MATLAB: y = [zeros(p, N); y]
    
    Parameters
    ----------
    y : np.ndarray
        Data matrix (T, N)
    p : int
        Number of lags
    
    Returns
    -------
    np.ndarray
        Backcasted data (T+p, N)
    """
    return np.vstack([np.zeros((p, y.shape[1])), y])


def create_lag_matrix(y: np.ndarray, p: int, include_constant: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create VAR lag design matrix X and dependent variable matrix Y.
    Follows MATLAB: Y = y(p+1:end, :); X = [ones, y(p:-1:1, :), ..., y(1:-p:1, :)]
    
    Parameters
    ----------
    y : np.ndarray
        Backcasted data (T+p, N)
    p : int
        Number of lags
    include_constant : bool, optional
        Include constant term, default True
    
    Returns
    -------
    X : np.ndarray
        Design matrix ((T+p-p) × (1 + p×N)) or ((T+p-p) × (p×N)) if no constant
    Y : np.ndarray
        Dependent variable matrix (T, N)
    """
    T = y.shape[0] - p
    N = y.shape[1]
    
    Y = y[p:, :]  # Cut away first p lags
    
    if include_constant:
        X = np.ones((T, 1))
    else:
        X = np.empty((T, 0))
    
    for i in range(p):
        Z = y[p - i - 1:-i - 1 if i > 0 else None, :]  # Lag i+1
        X = np.hstack([X, Z])
    
    return X, Y


def construct_companion_matrix(A: np.ndarray, N: int, p: int) -> np.ndarray:
    """
    Construct companion matrix from VAR coefficient matrix A.
    
    Companion form:
    [y_t]     [A_1  A_2  ...  A_p]   [y_{t-1}]     [u_t]
    [y_{t-1}] = [I    0   ...  0   ] * [y_{t-2}]  +  [0  ]
    [...]     [0    I   ...  0   ]   [...]          [0  ]
    
    Parameters
    ----------
    A : np.ndarray
        VAR coefficient matrix (pN, N) from stacking lags
    N : int
        Number of variables
    p : int
        Number of lags
    
    Returns
    -------
    np.ndarray
        Companion matrix (pN, pN)
    """
    Companion = np.zeros((p * N, p * N))
    Companion[:N, :] = A.T  # First row of companion: [A_1, A_2, ..., A_p]
    Companion[N:, :N * (p - 1)] = np.eye(N * (p - 1))  # Identity block
    
    return Companion


def selector_matrix(N: int, p: int) -> np.ndarray:
    """
    Create selector matrix J that picks current period from companion form.
    J = [I_N, 0_{N × N(p-1)}]
    
    Parameters
    ----------
    N : int
        Number of variables
    p : int
        Number of lags
    
    Returns
    -------
    np.ndarray
        Selector matrix (N, pN)
    """
    return np.hstack([np.eye(N), np.zeros((N, N * (p - 1)))])


def lag_operator_inv(A: np.ndarray, horizon: int = 40) -> np.ndarray:
    """
    Compute permanent component via (I - L)^{-1} approximation.
    Used for Beveridge-Nelson decomposition.
    
    phi = -Companion @ inv(I - Companion)
    
    Parameters
    ----------
    A : np.ndarray
        Companion matrix (pN, pN)
    horizon : int, optional
        Number of periods for approximation, default 40
    
    Returns
    -------
    np.ndarray
        Long-run multiplier matrix (pN, pN)
    """
    dim = A.shape[0]
    I = np.eye(dim)
    
    try:
        phi = -A @ np.linalg.inv(I - A)
    except np.linalg.LinAlgError:
        # If singular, use truncated approximation
        phi = np.zeros_like(A)
        power = I.copy()
        for h in range(horizon):
            phi -= power
            power = power @ A
    
    return phi


def variance_covariance_matrix(residuals: np.ndarray, degrees_of_freedom: int = 1) -> np.ndarray:
    """
    Compute variance-covariance matrix of residuals.
    
    Parameters
    ----------
    residuals : np.ndarray
        Residual matrix (T, N)
    degrees_of_freedom : int, optional
        Degrees of freedom adjustment, default 1 (unbiased)
    
    Returns
    -------
    np.ndarray
        Variance-covariance matrix (N, N)
    """
    T = residuals.shape[0]
    return (residuals.T @ residuals) / (T - degrees_of_freedom)


def ar_variance(y: np.ndarray, p: int = 4) -> np.ndarray:
    """
    Estimate univariate AR(p) residual variance for each series.
    Used for Minnesota Prior signal-to-noise ratio.
    
    Parameters
    ----------
    y : np.ndarray
        Input series (T,) or (T, N)
    p : int, optional
        AR lag order, default 4
    
    Returns
    -------
    np.ndarray
        Residual variance vector (N,) or scalar if 1D input
    """
    from .core import olsvar
    
    if y.ndim == 1:
        y = y[:, np.newaxis]
    
    N = y.shape[1]
    sigma2 = np.zeros(N)
    
    for i in range(N):
        y_i = y[:, i:i+1]
        _, sigma2[i], _, _, _ = olsvar(y_i, p, include_constant=True)
    
    return sigma2


def structural_shocks(residuals: np.ndarray, A0: np.ndarray) -> np.ndarray:
    """
    Recover structural shocks from reduced-form residuals.
    eps_t = A0^{-1} @ u_t
    
    Parameters
    ----------
    residuals : np.ndarray
        Reduced-form residuals (T, N)
    A0 : np.ndarray
        Structural impact matrix (N, N), typically lower triangular Cholesky
    
    Returns
    -------
    np.ndarray
        Structural shocks (T, N)
    """
    A0_inv = np.linalg.inv(A0)
    return (residuals @ A0_inv.T).T  # Shape (N, T)


def cholesky_decomposition(Sigma: np.ndarray) -> np.ndarray:
    """
    Compute lower triangular Cholesky decomposition of covariance matrix.
    
    Parameters
    ----------
    Sigma : np.ndarray
        Covariance matrix (N, N), positive definite
    
    Returns
    -------
    np.ndarray
        Lower triangular Cholesky factor (N, N)
    """
    return np.linalg.cholesky(Sigma)


def align_data_to_dates(data: Union[np.ndarray, pd.DataFrame], 
                        dates: Union[np.ndarray, pd.DatetimeIndex]) -> pd.DataFrame:
    """
    Align time series data to dates index.
    
    Parameters
    ----------
    data : np.ndarray or pd.DataFrame
        Data matrix (T, N) or DataFrame
    dates : np.ndarray or pd.DatetimeIndex
        Date index (T,)
    
    Returns
    -------
    pd.DataFrame
        DataFrame with date index
    """
    if isinstance(data, pd.DataFrame):
        data.index = dates
        return data
    else:
        if data.ndim == 1:
            return pd.Series(data, index=dates)
        else:
            return pd.DataFrame(data, index=dates)
