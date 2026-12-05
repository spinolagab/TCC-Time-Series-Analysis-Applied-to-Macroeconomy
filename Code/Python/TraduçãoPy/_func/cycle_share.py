import numpy as np


def cycle_share(Y, X, A, A0):
    """
    Porte de _func/cycle_share.m (Benjamin Wong): participacao acumulada de
    cada choque estrutural no CICLO da 1a variavel de Y (o PIB, na ordem
    usada no artigo), ao longo do tempo.

    Formula identica ao .m -- so a implementacao muda: o laco duplo O(T^2)
    original (que recalcula Companion^count do zero a cada iteracao) e
    substituido por uma convolucao causal no tempo (mesma matematica,
    O(T log T)). Isso importa aqui porque generate_posterior_IRF_shares.py
    chama esta funcao uma vez por sorteio posterior (ate 1000 vezes).
    """
    U = Y - X @ A
    T, N = U.shape
    p = A.shape[0] // N

    bigeye_sec = np.hstack([np.eye(N), np.zeros((N, N * (p - 1)))])
    Companion = np.vstack([
        A.T,
        np.hstack([np.eye(N * (p - 1)), np.zeros((N * (p - 1), N))]),
    ])
    bigeye = np.eye(N * p)
    phi = -Companion @ np.linalg.solve(bigeye - Companion, np.eye(N * p))

    eta = (np.linalg.solve(A0, U.T)).T                       # (T, N)

    # M1[c, :] = selector_vec @ bigeye_sec @ (phi @ Companion^c) @ bigeye_sec.T
    # com selector_vec = [1,0,...,0] (so a 1a variavel, o PIB) -> e so a
    # LINHA 0 de bigeye_sec @ phi@Companion^c @ bigeye_sec.T
    M1 = np.empty((T, N * p))
    Cpow = np.eye(N * p)
    for c in range(T):
        M1[c] = (phi @ Cpow)[0, :]
        Cpow = Cpow @ Companion
    M1 = M1 @ bigeye_sec.T                                    # (T, N)
    MA1 = M1 @ A0                                             # (T, N)

    n = 2 * T - 1
    MA1_fft = np.fft.rfft(MA1, n=n, axis=0)
    eta_fft = np.fft.rfft(eta, n=n, axis=0)
    share = np.fft.irfft(MA1_fft * eta_fft, n=n, axis=0)[:T]  # (T, N)

    return share
