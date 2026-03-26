"""
Practical Examples of py_bvar Usage

This file contains ready-to-use code snippets for common BVAR tasks.
Copy and adapt for your specific application.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from py_bvar import core, irf, decomposition, identification, posterior


# ============================================================================
# EXAMPLE 1: Basic BVAR Estimation with Cholesky Identification
# ============================================================================

def example_basic_bvar():
    """
    Simplest BVAR workflow: Load data → Estimate → Identify → IRF
    """
    # 1. Load your data
    # data shape: (T, N) where T=observations, N=variables
    data = np.random.randn(200, 3)
    
    # 2. Estimate BVAR
    bvar = core.bn_bvar_estimation(data, p=2, lambda_param=0.5)
    
    # 3. Identify structural shocks (Cholesky)
    A0 = identification.CholeskyID(bvar['Sigma']).identify()
    
    # 4. Calculate IRF
    IRF = irf.calculate_irf(
        bvar['Companion'], 
        N=data.shape[1], 
        p=2, 
        A0=A0, 
        horizon=20
    )
    
    print(f"IRF shape: {IRF.shape}")
    return bvar, A0, IRF


# ============================================================================
# EXAMPLE 2: Full Decomposition Pipeline
# ============================================================================

def example_full_decomposition():
    """
    Complete pipeline: data → BVAR → BN decomposition → Trend/Cycle
    """
    # Generate synthetic data
    np.random.seed(42)
    T, N = 200, 3
    data = np.cumsum(np.random.randn(T, N), axis=0)  # I(1) processes
    
    # Run full decomposition
    result = decomposition.bn_decomposition_full(
        y=data,
        p=2,
        lambda_param=0.5,
        demean=True
    )
    
    # Extract components
    trend = result['trend']
    cycle = result['cycle']
    IRF = result['IRF']
    HD = result['historical_decomposition']
    
    print(f"Trend shape: {trend.shape}")
    print(f"Cycle shape: {cycle.shape}")
    print(f"IRF shape: {IRF.shape}")
    print(f"Historical Decomposition shape: {HD.shape}")
    
    # Analyze cycle share
    for i in range(N):
        cycle_share = 100 * np.var(cycle[:, i]) / np.var(data[:, i])
        print(f"Variable {i}: cycle explains {cycle_share:.1f}% of variance")
    
    return result


# ============================================================================
# EXAMPLE 3: Sign Restrictions (Financial Shock Identification)
# ============================================================================

def example_sign_restrictions():
    """
    Identify financial shock via sign restrictions:
    - Financial shock increases: credit spread, VIX, decreases stock prices
    """
    # Data: [GDP, Stock_Price, Credit_Spread, ...]
    data = np.random.randn(200, 3)
    
    # Estimate BVAR
    bvar = core.bn_bvar_estimation(data, p=2, lambda_param=0.5)
    
    # Define sign restrictions:
    # Rows = variables, Cols = shocks
    # 0 = unrestricted, 1 = positive IRF, -1 = negative IRF
    sign_restrictions = np.array([
        [1,  0,  0],      # GDP:   +shock1, unrestricted on 2,3
        [-1, 0,  0],      # Stock: -shock1 (financial shock)
        [1,  0,  0],      # Spread: +shock1
    ])
    
    # Identify with sign restrictions
    sr_id = identification.SignRestrictionID(
        Sigma=bvar['Sigma'],
        sign_restrictions=sign_restrictions,
        nper=8,        # sign restrictions hold for 8 quarters
        n_draws=500    # draw 500 random rotations
    )
    
    A0_draws, acceptance_rate = sr_id.identify(
        Companion=bvar['Companion'],
        residuals=bvar['U']
    )
    
    print(f"Accepted {acceptance_rate*100:.1f}% of random rotations")
    print(f"A0 draws shape: {A0_draws.shape}")
    
    if A0_draws.shape[2] > 0:
        # Use first accepted draw
        A0 = A0_draws[:, :, 0]
        IRF = irf.calculate_irf(bvar['Companion'], 3, 2, A0, horizon=20)
        print(f"IRF computed for accepted draw")
    
    return A0_draws, acceptance_rate


# ============================================================================
# EXAMPLE 4: Posterior Simulation with Parallelization
# ============================================================================

def example_posterior_simulation():
    """
    Generate posterior IRF distributions in parallel
    (Note: Cholesky is deterministic, so this mainly tests parallelization)
    """
    # Data
    data = np.random.randn(200, 3)
    
    # Generate posterior draws
    result = posterior.generate_posterior_irf_shares(
        y=data,
        p=2,
        lambda_param=0.5,
        n_posterior_draws=100,  # Start small for testing
        horizon=20,
        identification_method='cholesky',
        n_jobs=-1,  # Use all available cores
        seed=42
    )
    
    # Access results
    IRF_posterior = result['IRF_posterior']  # (N*N, horizon+1, n_draws)
    shares_posterior = result['shares_posterior']  # (T, N, n_draws)
    
    # Compute confidence bands
    bands = posterior.posterior_irf_bands(IRF_posterior, alpha=0.16)
    
    print(f"IRF posterior shape: {IRF_posterior.shape}")
    print(f"Mean IRF shape: {bands['mean'].shape}")
    print(f"Acceptance rate: {result['acceptance_rates']:.2%}")
    
    return result, bands


# ============================================================================
# EXAMPLE 5: PAYEMS Application (Univariate AR)
# ============================================================================

def example_payems_univariate():
    """
    Simple AR model for PAYEMS log-differenced employment
    (Note: for VAR, combine with other macro variables)
    """
    # Load PAYEMS (assume already loaded)
    # payems_csv = pd.read_csv('PAYEMS.csv')
    # payems_raw = payems_csv['value'].values
    
    # Simulate PAYEMS-like data
    payems_raw = np.exp(np.cumsum(0.002 + 0.01 * np.random.randn(240)))
    
    # Prepare: log-difference
    payems_log = np.log(payems_raw)
    payems_diff = np.diff(payems_log)
    
    # Convert to (T, 1) for VAR
    data = payems_diff[:, np.newaxis]
    
    # Estimate AR(2) via BVAR framework
    bvar = core.bn_bvar_estimation(data, p=2, lambda_param=0.5)
    
    # Identify (trivial for 1-variable case)
    A0 = np.array([[np.sqrt(bvar['Sigma'][0, 0])]])
    
    # IRF = impulse response of employment growth to its own shock
    IRF = irf.calculate_irf(bvar['Companion'], N=1, p=2, A0=A0, horizon=12)
    
    print(f"PAYEMS mean growth (monthly): {np.mean(payems_diff)*100:.3f}%")
    print(f"PAYEMS std growth: {np.std(payems_diff)*100:.3f}%")
    print(f"Autocorrelation (lag 1): {np.corrcoef(payems_diff[:-1], payems_diff[1:])[0, 1]:.3f}")
    
    # Forecast next 12 months
    # Estimate AR(2) coefficients directly from the differenced series
    y_target = payems_diff[2:]
    X_lags = np.column_stack([payems_diff[1:-1], payems_diff[:-2]])
    ar_params, *_ = np.linalg.lstsq(X_lags, y_target, rcond=None)
    
    forecast = []
    history = list(payems_diff[-2:])
    for h in range(12):
        # Simple AR(2) recursive prediction
        pred = ar_params[0] * history[-1] + ar_params[1] * history[-2]
        forecast.append(pred)
        history.append(pred)
    
    print(f"12-month employment growth forecast: {np.mean(forecast)*100:.3f}%")
    
    return bvar, data


# ============================================================================
# EXAMPLE 6: Multi-Variable PAYEMS Analysis
# ============================================================================

def example_payems_multivariate():
    """
    VAR with PAYEMS, unemployment rate, stock prices
    """
    # Simulated data
    T = 200
    payems_growth = 0.002 + 0.01 * np.random.randn(T)
    unemployment = 5.0 + np.cumsum(0.01 * np.random.randn(T))
    stock_returns = 0.01 + 0.03 * np.random.randn(T)
    
    # Combine into VAR
    data = np.column_stack([payems_growth, unemployment, stock_returns])
    
    # Estimate
    bvar = core.bn_bvar_estimation(data, p=2, lambda_param=0.3)
    
    # Identify with Cholesky (PAYEMS ordered first = most exogenous)
    A0 = identification.CholeskyID(bvar['Sigma']).identify()
    
    # IRF
    IRF = irf.calculate_irf(bvar['Companion'], 3, 2, A0, horizon=12)
    
    # Historical decomposition
    HD, eps = irf.historical_decomposition(A0, bvar['Companion'], bvar['U'], 3, 2)
    
    # How much did each shock contribute to unemployment in 2008?
    unemp_idx = 1
    t_2008 = 100
    contribution = HD[unemp_idx, t_2008, :]
    print(f"Unemployment change attributable to:")
    print(f"  PAYEMS shock: {contribution[0]:.4f}")
    print(f"  Unemployment shock: {contribution[1]:.4f}")
    print(f"  Stock shock: {contribution[2]:.4f}")
    
    return bvar, A0, IRF, HD


# ============================================================================
# EXAMPLE 7: Visualization Functions
# ============================================================================

def plot_irf_grid(IRF, N, var_names=None, shock_names=None):
    """Plot IRF grid (N x N matrix of impulse responses)"""
    if var_names is None:
        var_names = [f'Var {i}' for i in range(N)]
    if shock_names is None:
        shock_names = [f'Shock {i}' for i in range(N)]
    
    horizon = IRF.shape[1] - 1
    IRF_reshaped = IRF.reshape(N, N, -1)
    
    fig, axes = plt.subplots(N, N, figsize=(12, 10))
    if N == 1:
        axes = np.array([[axes]])
    
    for shock_idx in range(N):
        for var_idx in range(N):
            ax = axes[var_idx, shock_idx]
            response = IRF_reshaped[var_idx, shock_idx, :]
            
            ax.plot(response, 'b-', linewidth=2)
            ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
            ax.fill_between(range(len(response)), response, alpha=0.3)
            ax.set_title(f'{var_names[var_idx]} ← {shock_names[shock_idx]}')
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_trend_cycle(y, trend, cycle, var_names=None):
    """Plot BN decomposition for each variable"""
    N = y.shape[1]
    if var_names is None:
        var_names = [f'Variable {i}' for i in range(N)]
    
    fig, axes = plt.subplots(N, 1, figsize=(12, 3*N))
    if N == 1:
        axes = [axes]
    
    for i in range(N):
        ax = axes[i]
        ax.plot(y[:, i], 'b-', linewidth=2, label='Original')
        ax.plot(trend[:, i], 'r--', linewidth=2, label='Trend')
        ax.fill_between(range(len(cycle)), cycle[:, i], alpha=0.3, label='Cycle')
        ax.set_ylabel(var_names[i])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_historical_decomposition(HD, dates=None, var_idx=0):
    """
    Plot stacked bar chart: how much each shock contributed at each time
    HD shape: (N_var, T, N_shock)
    """
    N_shock = HD.shape[2]
    T = HD.shape[1]
    
    if dates is None:
        dates = np.arange(T)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Stack contributions
    contributions = HD[var_idx, :, :].T  # (N_shock, T)
    
    x = np.arange(T)
    ax.bar(x, contributions[0], label='Shock 0')
    bottom = contributions[0].copy()
    
    for shock_idx in range(1, N_shock):
        ax.bar(x, contributions[shock_idx], bottom=bottom, label=f'Shock {shock_idx}')
        bottom += contributions[shock_idx]
    
    ax.set_ylabel('Contribution')
    ax.set_xlabel('Time')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return fig


# ============================================================================
# Main: Run Examples
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("py_bvar - Practical Examples")
    print("="*70)
    
    print("\n[1] Basic BVAR with Cholesky...")
    example_basic_bvar()
    
    print("\n[2] Full Decomposition Pipeline...")
    example_full_decomposition()
    
    print("\n[3] Sign Restrictions...")
    example_sign_restrictions()
    
    print("\n[4] Posterior Simulation...")
    example_posterior_simulation()
    
    print("\n[5] PAYEMS Univariate...")
    example_payems_univariate()
    
    print("\n[6] PAYEMS Multivariate...")
    example_payems_multivariate()
    
    print("\n✓ All examples completed!")
    print("="*70)
