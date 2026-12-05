import numpy as np
from scipy.stats import chi2

def xcov_unbiased(y):
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    y_centered = y - np.mean(y)

    gamma = np.zeros(2 * n - 1)
    lags = np.arange(-(n - 1), n)

    for idx, lag in enumerate(lags):
        if lag >= 0:
            num = np.sum(y_centered[:n - lag] * y_centered[lag:])
            den = n - lag
        else:
            num = np.sum(y_centered[-lag:] * y_centered[:n + lag])
            den = n + lag
        gamma[idx] = num / den

    return gamma

def estimate_spectral_density(y, M, varagin=None):
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    gammahat = xcov_unbiased(y)

    omegagrid = np.arange(-np.pi, np.pi + 1 / 1000, 1 / 1000)
    omegagrid_n = omegagrid / np.pi

    lambda_ = np.zeros(2 * n - 1)
    for i in range(1, 2 * n):
        s = i - 1 - (n - 1)
        if abs(s) < M / 2:
            lambda_[i - 1] = 1 - 6 * (s / M) ** 2 + 6 * (abs(s) / M) ** 3
        elif abs(s) <= M:
            lambda_[i - 1] = 2 * (1 - (abs(s) / M)) ** 3

    f = np.zeros(len(omegagrid), dtype=complex)
    for i, w in enumerate(omegagrid):
        f_1 = np.zeros(2 * n - 1, dtype=complex)
        for k in range(1, 2 * n):
            j = k - 1 - (n - 1)
            f_1[k - 1] = lambda_[k - 1] * gammahat[k - 1] * np.exp(-1j * j * w)
        f[i] = (1 / (2 * np.pi)) * np.sum(f_1)

    nu = 3.708614 * (n / M)
    f_hi = nu * f / chi2.ppf(0.95, nu)
    f_low = nu * f / chi2.ppf(0.05, nu)

    start_idx = len(omegagrid_n) // 2
    norm_freq = omegagrid_n[start_idx:]
    spec_density = np.real(f[start_idx:])
    CI = np.vstack([np.real(f_hi[start_idx:]), np.real(f_low[start_idx:])])

    return norm_freq, spec_density, CI
