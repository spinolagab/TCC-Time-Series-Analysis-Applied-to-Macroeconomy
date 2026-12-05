import numpy as np

def olsvar(y, p, nc=None):
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    T = y.shape[0] - p
    Y = y[p:, :]

    X = np.ones((T, 1)) if nc is None else np.empty((T, 0))
    for i in range(1, p + 1):
        Z = y[p - i:-i, :]
        X = np.hstack([X, Z])

    A = np.linalg.solve(X.T @ X, X.T @ Y)
    U = Y - X @ A
    SIGMA = (U.T @ U) / (T - A.shape[0])
    invXX = np.linalg.inv(X.T @ X)

    return A, SIGMA, U, invXX, X
