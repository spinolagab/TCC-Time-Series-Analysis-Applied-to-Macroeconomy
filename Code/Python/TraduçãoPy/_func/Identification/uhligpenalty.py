import numpy as np

def uhligpenalty(P, B, s, R, nper, nshock):
    P = np.asarray(P, dtype=float)
    B = np.asarray(B, dtype=float)
    s = np.asarray(s, dtype=float).reshape(-1)
    R = np.asarray(R, dtype=float)

    nvar = P.shape[0]
    VMA = np.zeros((nvar, nvar, nper))
    VMA[:, :, 0] = np.eye(nvar)

    if nper > 1:
        for i in range(2, nper + 1):
            temp = np.linalg.matrix_power(B, i - 1)
            VMA[:, :, i - 1] = temp[:nvar, :nvar]

    theta = np.diag(np.full(nvar, np.pi / 2))
    mufactor = P.copy()
    f = np.zeros((nvar, nshock))
    fflag = 0

    for k in range(nshock):
        sbar = R[:, k] / s

        for i in range(nper):
            IRFsr = VMA[:, :, i] @ mufactor
            f[:, k] = f[:, k] + IRFsr.T @ sbar

        for i in range(k + 1, nvar):
            if f[i - 1, k] == 0:
                theta[k, i] = 0.0
            else:
                theta[k, i] = np.arctan(np.sin(theta[k, i - 1]) * f[i, k] / f[i - 1, k])

            for j in range(nvar):
                tau1 = mufactor[j, k]
                tau2 = mufactor[j, i]
                mufactor[j, k] = tau1 * np.cos(theta[k, i]) + tau2 * np.sin(theta[k, i])
                mufactor[j, i] = -tau1 * np.sin(theta[k, i]) + tau2 * np.cos(theta[k, i])

        IRFtemp = np.stack([VMA[:, :, i] @ mufactor for i in range(nper)], axis=2)

        lhs = np.sign(np.tile(R[:, [k]], (1, nper)))
        rhs1 = np.sign(np.abs(np.sign(np.tile(R[:, [k]], (1, nper)))) * np.squeeze(IRFtemp[:, k, :]))
        rhs2 = np.sign(np.abs(np.sign(np.tile(R[:, [k]], (1, nper)))) * np.squeeze(-IRFtemp[:, k, :]))

        if np.all(lhs == rhs1):
            fflag = 1
        elif np.all(lhs == rhs2):
            mufactor[:, k] = -mufactor[:, k]
            fflag = 1
        else:
            fflag = 0
            break

    return mufactor, fflag
