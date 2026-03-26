"""
Core VAR estimation module.
Translation of olsvar.m and Minnesota Prior regularization from MATLAB.

Functions:
    olsvar: OLS VAR estimation
    minnesota_prior: Minnesota Prior dummy observations setup
    bn_bvar_estimation: Bayesian VAR with Minnesota Prior
    lambda_optimization: Out-of-sample RMSE optimization for lambda hyperparameter
"""

import numpy as np
from typing import Tuple, Optional, Dict
from scipy.optimize import minimize_scalar
import pandas as pd
from . import utils


def olsvar(y: np.ndarray, 
           p: int, 
           include_constant: bool = True) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate reduced-form VAR(p) model via OLS.
    
    Equivalent to MATLAB: [A, SIGMA, U, invXX, X] = olsvar(y, p, nc)
    
    The VAR model: y_t = A_1*y_{t-1} + ... + A_p*y_{t-p} + c + u_t
    
    Parameters
    ----------
    y : np.ndarray
        Data matrix (T, N) where T=number of observations, N=number of variables
    p : int
        Number of lags
    include_constant : bool, optional
        Include constant term, default True
    
    Returns
    -------
    A : np.ndarray
        VAR coefficients stacked vertically: [(1+p*N), N] if constant, else [p*N, N]
        First row (if constant=True): constant terms
        Rows 2:p*N+1: Lag coefficients A_1, A_2, ..., A_p
    SIGMA : float
        Residual variance-covariance matrix (N, N)
    U : np.ndarray
        Residuals (T-p, N)
    invXX : np.ndarray
        Inverse of X'X for later use in regularization
    X : np.ndarray
        Design matrix ((T-p), (1+p*N)) or ((T-p), p*N)
    """
    T_orig = y.shape[0]
    N = y.shape[1]
    
    # Create lag matrices
    X, Y = utils.create_lag_matrix(y, p, include_constant=include_constant)
    
    T = X.shape[0]  # Effective sample after lags
    
    # OLS estimation: A = (X'X)^{-1} X'Y
    XtX = X.T @ X
    XtY = X.T @ Y
    
    try:
        invXX = np.linalg.inv(XtX)
        A = invXX @ XtY
    except np.linalg.LinAlgError:
        raise ValueError("X'X is singular. Check data for multicollinearity.")
    
    # Residuals
    U = Y - X @ A
    
    # Residual covariance: SIGMA = (U'U) / (T - #params)
    # dof adjustment: T - (number of regressors per equation) = T - (1 + p*N) or T - p*N
    dof = T - A.shape[0]  # Number of effective regressors
    SIGMA = (U.T @ U) / dof
    
    return A, SIGMA, U, invXX, X


def minnesota_prior(y: np.ndarray,
                    p: int,
                    lambda_param: float,
                    include_constant: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Set up Minnesota Prior dummy observations for BVAR regularization.
    
    Equivalent to MATLAB blocks in BN_BVAR_Fshock.m that create Y_d and X_d.
    
    The prior shrinks coefficients towards a random walk (diagonal identity for lag 1),
    with tighter shrinkage for higher-order lags and other variables.
    
    Parameters
    ----------
    y : np.ndarray
        Backcasted data (T+p, N)
    p : int
        Number of lags
    lambda_param : float
        Shrinkage hyperparameter. Higher λ → more shrinkage
    include_constant : bool, optional
        Include dummy observations for constant, default True
    
    Returns
    -------
    Y_d : np.ndarray
        Dummy dependent variable matrix
    X_d : np.ndarray
        Dummy design matrix
    """
    N = y.shape[1]
    
    # Estimate univariate AR(p) residual variance for each series
    sigma2 = utils.ar_variance(y, p=p)
    
    # AR coefficient stack for random walk prior (diagonal 1's)
    # Shape (p, N): first lag has 1's (random walk), others 0
    Stack_AR_coeff = np.zeros((p, N))
    Stack_AR_coeff[0, :] = 1.0  # First lag: identity (random walk)
    
    # Minnesota Prior setup
    # Y_d: dummy observations for priors on coefficients
    Y_d_list = []
    
    # Dummy observations for lag coefficients (p blocks of N×N diagonals)
    for i in range(1, p + 1):
        # Block i: prior on coefficients of lag i
        # Prior expectation: [i*σ^2] / λ with diagonal structure
        diag_vals = (Stack_AR_coeff[i-1, :] * i * np.sqrt(sigma2)) / lambda_param
        Y_d_list.append(np.diag(diag_vals))
    
    Y_d = np.vstack(Y_d_list) if Y_d_list else np.empty((0, N))
    
    # X_d: dummy design matrix for lag coefficients
    X_d_list = []
    for i in range(1, p + 1):
        # Block i: prior on coefficients of lag i
        diag_vals = np.sqrt(sigma2) / (lambda_param * i)
        X_d_list.append(np.kron(np.eye(N), np.ones((1, 1)) * np.sqrt(sigma2[0] / (lambda_param * i))))
    
    X_d = np.vstack(X_d_list) if X_d_list else np.empty((0, 1 + p*N))
    
    # Proper Minnesota Prior construction
    X_d = np.zeros((p * N, 1 + p * N)) if include_constant else np.zeros((p * N, p * N))
    Y_d = np.zeros((p * N, N))
    
    for i in range(1, p + 1):
        for j in range(N):
            row_idx = (i - 1) * N + j
            # Prior tightness: decreases with lag order i
            tightness = np.sqrt(sigma2[j]) / (lambda_param * i)
            
            if include_constant:
                # Skip column 0 (constant), put prior at correct lag position
                col_idx = 1 + (i - 1) * N + j
            else:
                col_idx = (i - 1) * N + j
            
            X_d[row_idx, col_idx] = 1.0 / tightness
            
            # Diagonal prior: lag 1 of same variable gets prior value 1
            if i == 1:
                Y_d[row_idx, j] = np.sqrt(sigma2[j]) / lambda_param
    
    return Y_d, X_d


def bn_bvar_estimation(y: np.ndarray,
                       p: int,
                       lambda_param: float,
                       demean: bool = True) -> Dict:
    """
    Estimate Bayesian VAR with Minnesota Prior.
    
    Combines reduced-form VAR with Minnesota Prior dummy observations
    to produce regularized BVAR coefficients.
    
    Parameters
    ----------
    y : np.ndarray
        Original data matrix (T, N)
    p : int
        Number of lags
    lambda_param : float
        Shrinkage hyperparameter
    demean : bool, optional
        Demean data before estimation, default True
    
    Returns
    -------
    result : Dict
        Dictionary containing:
        - 'A': BVAR coefficient matrix
        - 'Sigma': Residual covariance matrix
        - 'U': Residuals from actual sample
        - 'Companion': Companion matrix
        - 'y': Demeaned data
        - 'X': Design matrix
        - 'Y': Dependent variable matrix
    """
    T, N = y.shape
    
    if demean:
        y = utils.demean_data(y)
    
    # Backcast data
    y_bc = utils.backcast_data(y, p)
    
    # Set up Minnesota Prior dummy observations
    Y_d, X_d = minnesota_prior(y_bc, p, lambda_param, include_constant=True)
    
    # Create actual data matrices
    X, Y = utils.create_lag_matrix(y_bc, p, include_constant=True)
    
    # Augment with dummy observations (prior)
    Y_star = np.vstack([Y, Y_d])
    X_star = np.vstack([X, X_d])
    
    # Estimate BVAR via least squares on augmented system
    XtX = X_star.T @ X_star
    XtY = X_star.T @ Y_star
    
    try:
        invXX = np.linalg.inv(XtX)
        A = invXX @ XtY
    except np.linalg.LinAlgError:
        raise ValueError("X_star'X_star is singular.")
    
    # Residuals from actual sample (not dummy observations)
    U = Y - X @ A
    Sigma = (U.T @ U) / (U.shape[0] - A.shape[0])
    
    # Construct companion matrix
    Companion = utils.construct_companion_matrix(A, N, p)
    
    return {
        'A': A,
        'Sigma': Sigma,
        'U': U,
        'Companion': Companion,
        'y': y,
        'X': X,
        'Y': Y,
        'N': N,
        'p': p,
        'lambda': lambda_param,
    }


def lambda_optimization(y: np.ndarray,
                        p: int,
                        target_variables: Optional[np.ndarray] = None,
                        demean: bool = True,
                        lambda_range: Tuple[float, float] = (0.01, 2.0),
                        n_eval: int = 20) -> Tuple[float, np.ndarray]:
    """
    Optimize shrinkage hyperparameter λ via one-step-ahead out-of-sample RMSE.
    
    Equivalent to MATLAB: BN_BVAR_oos_RMSE optimization routine.
    
    Parameters
    ----------
    y : np.ndarray
        Original data matrix (T, N)
    p : int
        Number of lags
    target_variables : np.ndarray, optional
        Indices of variables for which to optimize RMSE, default all
    demean : bool, optional
        Demean before estimation, default True
    lambda_range : Tuple[float, float], optional
        Search range for λ, default (0.01, 2.0)
    n_eval : int, optional
        Number of evaluation points, default 20
    
    Returns
    -------
    lambda_opt : float
        Optimized shrinkage parameter
    rmse_vals : np.ndarray
        RMSE values for each λ tested
    """
    T, N = y.shape
    
    if target_variables is None:
        target_variables = np.arange(N)
    
    if demean:
        y_work = utils.demean_data(y)
    else:
        y_work = y.copy()
    
    # Training cutoff: first 20 years = 80 quarters
    train_end = min(80, T // 2)
    
    lambda_vals = np.linspace(lambda_range[0], lambda_range[1], n_eval)
    rmse_vals = np.zeros(n_eval)
    
    for k, lam in enumerate(lambda_vals):
        oos_errors = []
        
        # Iterate over out-of-sample period
        for t_fore in range(train_end, T - 1):
            # Use data up to t_fore for training
            y_train = y_work[:t_fore + 1, :]
            
            # Estimate BVAR on training sample
            y_bc = utils.backcast_data(y_train, p)
            Y_d, X_d = minnesota_prior(y_bc, p, lam, include_constant=True)
            X_train, Y_train = utils.create_lag_matrix(y_bc, p, include_constant=True)
            
            Y_star = np.vstack([Y_train, Y_d])
            X_star = np.vstack([X_train, X_d])
            
            # OLS on augmented system
            try:
                A_fore = np.linalg.lstsq(X_star, Y_star, rcond=None)[0]
            except:
                continue
            
            # One-step-ahead forecast
            y_obs_t = np.hstack([1.0, y_train[-p:, :].flatten()])  # Include constant
            y_hat = y_obs_t @ A_fore
            
            # Forecast error
            error = y_work[t_fore + 1, target_variables] - y_hat[target_variables]
            oos_errors.append(error)
        
        # RMSE: det of covariance of errors
        if oos_errors:
            oos_errors = np.array(oos_errors)
            cov_error = np.cov(oos_errors.T)
            rmse_vals[k] = np.linalg.det(cov_error) if cov_error.ndim > 0 else cov_error
        else:
            rmse_vals[k] = np.inf
    
    # Find λ minimizing RMSE
    lambda_opt = lambda_vals[np.argmin(rmse_vals)]
    
    return lambda_opt, rmse_vals
