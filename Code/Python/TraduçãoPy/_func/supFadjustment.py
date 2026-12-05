import numpy as np

def supFadjustment(y, dates, Variables):
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    dates = np.asarray(dates).ravel()

    T = y.shape[0]
    X1 = np.ones((T, 1))

    beta = np.linalg.solve(X1.T @ X1, X1.T @ y)
    resid_R = y - X1 @ beta
    SSR_R = np.sum(resid_R ** 2)

    F_stat = np.zeros((T, 1))

    for jj in range(2, T + 1):
        X2 = np.zeros((T, 1))
        X2[:jj - 1] = 1
        X = np.hstack([X1, X2])

        beta = np.linalg.solve(X.T @ X, X.T @ y)
        resid_UR = y - X @ beta
        SSR_UR = np.sum(resid_UR ** 2)
        F_stat[jj - 1, 0] = (SSR_R - SSR_UR) / (SSR_UR / (T - 2))

    start = int(np.ceil(0.15 * T)) - 1
    end = int(np.floor(0.85 * T))
    sup_F = np.max(F_stat[start:end, :])

    break_index = np.where(F_stat[:, 0] == sup_F)[0][0]
    print(f"{Variables}break date = {dates[break_index]}")

    X2 = np.zeros((T, 1))
    X2[:break_index] = 1
    X = np.hstack([X1, X2])
    beta = np.linalg.solve(X.T @ X, X.T @ y)

    y_adj = y - X @ beta
    return y_adj.ravel()
