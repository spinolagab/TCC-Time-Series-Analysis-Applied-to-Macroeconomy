import numpy as np

from olsvar import olsvar


def BN_BVAR_oos_RMSE(y, p, lambda_val, demean, target_variable, n_train=80):
    """
    Porte fiel de _func/BN_BVAR_oos_RMSE.m (Benjamin Wong, Monash University).

    Usa os primeiros `n_train` trimestres (padrao 80 = 20 anos, como no .m,
    pensado para os 189 trimestres dos EUA) como treino e vai expandindo a
    janela, calculando o erro de previsao 1 passo a frente fora da amostra
    para cada trimestre seguinte. Amostras curtas (Brasil, ~90 trimestres)
    ficam com poucos trimestres fora da amostra se n_train=80; nesse caso
    passe um n_train menor.

    O criterio devolvido e  det( cov( erros_fora_da_amostra[:, target_variable] ) )
    -- exatamente como no .m, apesar do nome "RMSE". Para uma unica variavel
    alvo isso e a variancia amostral (ddof=1) dos erros de previsao. E o valor
    minimizado em lambda por GenerateBasicResults.

    Diferenca em relacao ao .m: `target_variable` aqui e 0-based.
    """
    y = np.asarray(y, dtype=float)
    T, N = y.shape

    # lambda <= 0 (ou nao finito) faz as observacoes dummy explodirem
    # (divisao por lambda). fminsearch parte de 0 no .m; aqui devolvemos um
    # valor grande e finito para o Nelder-Mead se afastar dessa regiao.
    if not (np.isfinite(lambda_val) and lambda_val > 0):
        return np.inf

    if demean == 1:
        y = y - y.mean(axis=0)

    y = np.vstack([np.zeros((p, N)), y])          # backcast
    K = p * N
    n_rows = y.shape[0]

    Y = y[p:, :]
    X = np.hstack([y[p - i:n_rows - i, :] for i in range(1, p + 1)])   # (T, K)

    target_variable = np.atleast_1d(np.asarray(target_variable, dtype=int)).ravel()

    oos_resid = []
    # .m: for jj = 80:T-1 (1-based), treina em Y(1:jj) e preve Y(jj+1).
    # 0-based: jj e a linha prevista, de 80 ate T-1 -> range(80, T).
    for jj in range(n_train, T):
        small_sig2 = np.ones(N)
        Stack_AR_coeff = np.zeros((p, N))     # identicamente zero, como no .m
        for i in range(N):
            tmp = np.concatenate([np.zeros(p), Y[:jj, i]])
            _, sig2, _, _, _ = olsvar(tmp, p, 1)
            small_sig2[i] = np.asarray(sig2).item()

        Y_d = np.vstack([np.zeros((N * p, N)), np.diag(np.sqrt(small_sig2))])
        for i in range(p):
            Y_d[i * N:(i + 1) * N, :] = np.diag(
                Stack_AR_coeff[i, :] * (i + 1) * np.sqrt(small_sig2)
            ) / lambda_val
        X_d = np.vstack([
            np.kron(np.diag(np.arange(1, p + 1)),
                    np.diag(np.sqrt(small_sig2) / lambda_val)),
            np.zeros((N, K)),
        ])

        Y_star = np.vstack([Y[:jj, :], Y_d])
        X_star = np.vstack([X[:jj, :], X_d])
        A_post = np.linalg.solve(X_star.T @ X_star, X_star.T @ Y_star)

        Y_F = X[jj:jj + 1, :] @ A_post        # previsao 1 passo a frente
        oos_resid.append((Y[jj:jj + 1, :] - Y_F).ravel())

    oos_resid = np.asarray(oos_resid)         # (n_oos, N)

    sub = oos_resid[:, target_variable]       # (n_oos, k)
    cov = np.atleast_2d(np.cov(sub, rowvar=False))
    crit = float(np.linalg.det(cov))
    return crit if np.isfinite(crit) else np.inf
