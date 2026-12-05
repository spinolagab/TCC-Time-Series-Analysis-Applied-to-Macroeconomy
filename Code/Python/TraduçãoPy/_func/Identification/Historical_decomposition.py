import numpy as np

def Historical_decomposition(A0, Companion, U):
    A0 = np.asarray(A0, dtype=float)
    Companion = np.asarray(Companion, dtype=float)
    U = np.asarray(U, dtype=float)

    N = A0.shape[0]
    p = Companion.shape[1] // N
    bigeye = np.hstack([np.eye(N), np.zeros((N, N * (p - 1)))])
    T = U.shape[0]

    HD = np.full((N, T, N), np.nan)
    ss = np.full_like(U, np.nan)

    A0_inv = np.linalg.solve(A0, np.eye(N))
    for jj in range(T):
        ss[jj, :] = A0_inv @ U[jj, :]

    IRF = np.full((N**2, T), np.nan)
    for jj in range(T):
        response = bigeye @ np.linalg.matrix_power(Companion, jj) @ bigeye.T @ A0
        IRF[:, jj] = response.reshape(-1, order="F")

        for ii in range(N):
            for kk in range(N):
                row_idx = ii * N + kk
                HD[ii, jj, kk] = np.dot(IRF[row_idx, :jj + 1], ss[jj::-1, ii])

    return HD, ss
