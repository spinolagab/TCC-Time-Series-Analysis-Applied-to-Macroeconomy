import numpy as np

def calculate_IRF(Companion, N, p, A0, hor):
    N_shocks = A0.shape[1]
    IRF = np.full((N_shocks * N, hor + 1), np.nan)
    bigeye = np.hstack([np.eye(N), np.zeros((N, N * (p - 1)))])

    for jj in range(hor + 1):
        response = bigeye @ np.linalg.matrix_power(Companion, jj) @ bigeye.T @ A0
        IRF[:, jj] = response.reshape(-1, order="F")

    return IRF
