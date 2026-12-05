import numpy as np

def absolute_loss(draws, alpha):
    """Translation of MATLAB absolute_loss.m"""
    draws = np.asarray(draws, dtype=float)
    M = draws.shape[-1]
    draws_2d = draws.reshape(-1, M)

    loss = np.zeros(M)
    for ii in range(M):
        for jj in range(M):
            loss[ii] += np.sum(np.abs(draws_2d[:, jj] - draws_2d[:, ii]))

    optimal_model = np.where(loss == np.min(loss))[0] + 1
    bounds = np.quantile(loss, [alpha, 1 - alpha])

    in_set = np.zeros(M, dtype=int)
    for jj in range(M):
        if loss[jj] >= bounds[0] and loss[jj] <= bounds[1]:
            in_set[jj] = 1

    credible_Set = np.where(in_set == 1)[0] + 1
    return optimal_model, credible_Set
