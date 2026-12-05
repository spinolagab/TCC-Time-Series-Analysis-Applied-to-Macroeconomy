import os
import sys

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from olsvar import olsvar
from calculate_IRF import calculate_IRF

# uhligpenalty vive em _func/Identification/ ; garante que a subpasta esteja
# no path (o resto do projeto ja usa esse mesmo padrao de ajuste de sys.path).
_ID_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Identification")
if _ID_DIR not in sys.path:
    sys.path.insert(0, _ID_DIR)
from uhligpenalty import uhligpenalty  # noqa: E402
from FSR_financial_shock_sign_restriction_narrative_change import (  # noqa: E402
    FSR_financial_shock_sign_restriction_narrative_change,
)

# RR (linhas 171-193 do .m): restricao de sinal para o choque financeiro no
# ramo 'FRS_Sign_Narrative'. Ordem das 23 variaveis identica a `Variables`
# em GenerateBasicResults.py. 0 = sem restricao.
_RR_SIGN_NARRATIVE = np.array(
    [-1, -1, -1, -1, -1, -1, 1, -1, 0, 0, 0, -1, -1, 0, -1, 1, -1, 0, 0, 0, -1, -1, 1],
    dtype=float,
)


def BN_BVAR_Fshock(y, p, lambda_val, demean, target_variable, *options,
                    n_sign_draws=1000, sign_seed=None,
                    financial_shock_idx=15, sign_restriction_vector=None,
                    investment_idx=12, pf_second_idx=22,
                    narr_q3=142, narr_q4=143, narr_end=144, sign_max_trials=None,
                    linhas_estimacao=None):
    """
    Porte fiel de _func/BN_BVAR_Fshock.m (Berger, Richter & Wong, 2022;
    codigo original de Benjamin Wong, Monash University).

    Estima um BVAR grande com prior de Minnesota (versao Normal-Wishart, via
    observacoes dummy), faz a decomposicao de Beveridge-Nelson e decompoe
    tendencia e ciclo em fontes de informacao multivariada e em choques
    estruturais (Morley & Wong, JAE).

    Ramos de identificacao portados:
        'Choleski'           -> Cholesky (choque financeiro = EBP, 16a posicao)
        'Penalty_Function'   -> abordagem de funcao penalidade (Uhlig)
        'FRS_Sign_Narrative' -> restricao de sinal + narrativa (1000 sorteios
                                por padrao; ver FSR_financial_shock_sign_
                                restriction_narrative_change.py)
        'Cross_Correlations' -> correlacoes cruzadas + erro-padrao do ciclo
                                (Kamber, Morley & Wong, REStat 2018, apendice)
        'Decomposition'      -> liga as decomposicoes informacional/estrutural

    Para 'FRS_Sign_Narrative', `IRF` volta como dict {"MT": ..., "all": ...}
    (igual ao .m: IRF.MT e IRF.all) e `shock_decom["cycle"/"trend"]` ganham
    uma 4a dimensao com os `n_sign_draws` sorteios aceitos. Nesse ramo,
    Info_decom/FEVD/Cross_Correl NAO sao calculados (o .m tambem nao usa
    Info_decom nem FEVD desse ramo em GenerateBasicResults.m -- so
    shock_decom e IRF importam ali).

    Ramo NAO portado (levanta NotImplementedError) -- restricao de sinal
    "pura", sem a restricao narrativa (nao usada em GenerateBasicResults):
        'FRS_Pure_Sign', 'Penalty_Function_2'

    Assinatura e retornos seguem o .m:
        [BN_cycle, Info_decom, shock_decom, IRF, FEVD, Cross_Correl]

    Observacao sobre indices: aqui `target_variable` e 0-based (coluna de y),
    diferente do .m, que e 1-based. GenerateBasicResults.py ja passa 0-based.

    Parametros extras (nao existem no .m, controlam o custo do ramo
    'FRS_Sign_Narrative'):
        n_sign_draws  -- quantos sorteios aceitos gerar (.m usa sempre 1000)
        sign_seed     -- semente do gerador aleatorio (None = aleatorio)

    Parametros extras (nao existem no .m, permitem trocar a variavel que
    faz o papel do EBP -- usados pelo painel brasileiro, que nao tem EBP;
    defaults reproduzem exatamente o comportamento fixo do .m original):
        financial_shock_idx  -- posicao da variavel-ancora do choque
            financeiro (Choleski = propria inovacao dela; Penalty/Sign
            tambem usam essa posicao). Default 15 = EBP (EUA).
        sign_restriction_vector -- vetor RR (tamanho N) para Penalty_Function
            e FRS_Sign_Narrative. None usa o vetor americano de 23 posicoes
            (so faz sentido com N=23).
        investment_idx -- posicao do Investimento na restricao "Investimento
            >= PIB" do ramo FRS_Sign_Narrative. None desativa essa restricao.
        pf_second_idx -- 2a posicao fixada em RR pelo Penalty_Function
            (ignorada de fato, pois nshock=1); None desativa.
        narr_q3, narr_q4, narr_end -- janela narrativa (indices 0-based)
            do ramo FRS_Sign_Narrative.
    """
    options = tuple(options)
    y = np.asarray(y, dtype=float)
    T, N = y.shape

    # ------------------------------------------------------------------ #
    # Preliminares (linhas ~49-103 do .m)
    # ------------------------------------------------------------------ #
    if demean == 1:
        y = y - y.mean(axis=0)

    y = np.vstack([np.zeros((p, N)), y])          # backcast
    K = p * N                                     # parametros por equacao
    n_rows = y.shape[0]

    small_sig2 = np.zeros(N)
    # Stack_AR_coeff e identicamente zero no .m; mantido so por fidelidade
    Stack_AR_coeff = np.zeros((p, N))
    for i in range(N):
        # variancia de cada equacao ajustando um AR(p) sem constante
        _, sig2, _, _, _ = olsvar(y[:, i], p, 1)
        small_sig2[i] = np.asarray(sig2).item()

    Y = y[p:, :]
    X = np.hstack([y[p - i:n_rows - i, :] for i in range(1, p + 1)])   # (T, K)

    # observacoes dummy do prior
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

    # linhas_estimacao (extensao do TCC, 21/10/2026): indices ou mascara das equacoes usadas para estimar
    # A_post e SIGMA; None = todas (comportamento original). As demais continuam no ciclo BN e nas
    # decomposicoes (U usa todas as linhas), como na exclusao das observacoes da pandemia de Lenza e Primiceri (2022).
    if linhas_estimacao is None:
        Y_star = np.vstack([Y, Y_d])
        X_star = np.vstack([X, X_d])
    else:
        Y_star = np.vstack([Y[linhas_estimacao], Y_d])
        X_star = np.vstack([X[linhas_estimacao], X_d])

    A_post = np.linalg.solve(X_star.T @ X_star, X_star.T @ Y_star)    # (K, N)
    U = Y - X @ A_post                       # residuo reduzido (usa o X ORIGINAL)
    U_star = Y_star - X_star @ A_post
    SIGMA = (U_star.T @ U_star) / (Y_star.shape[0] - A_post.shape[0])

    # ------------------------------------------------------------------ #
    # Decomposicao BN (linhas ~106-119 do .m)
    # ------------------------------------------------------------------ #
    # incorpora o periodo corrente ao conjunto de informacao
    new_row = np.hstack([Y[-1:, :], X[-1:, :N * (p - 1)]])
    X = np.vstack([X[1:, :], new_row])                                # (T, K)

    Companion = np.vstack([
        A_post.T,
        np.hstack([np.eye(N * (p - 1)), np.zeros((N * (p - 1), N))]),
    ])
    bigeye = np.eye(N * p)
    phi = -Companion @ np.linalg.solve(bigeye - Companion, np.eye(N * p))

    BN_cycle = (phi @ X.T)[:N, :].T                                   # (T, N)

    # ------------------------------------------------------------------ #
    # Preparacao das saidas opcionais
    # ------------------------------------------------------------------ #
    bigeye_sec = np.hstack([np.eye(N), np.zeros((N, N * (p - 1)))])   # matriz H
    Info_decom = {}
    shock_decom = {}
    IRF = np.array([])
    FEVD = {}
    Cross_Correl = {}

    target_variable = np.atleast_1d(np.asarray(target_variable, dtype=int)).ravel()
    n_targets = target_variable.size
    selector_vec = np.zeros((n_targets, N))
    for jj in range(n_targets):
        selector_vec[jj, target_variable[jj]] = 1.0

    do_decomp = "Decomposition" in options
    is_chol = "Choleski" in options
    is_pf = "Penalty_Function" in options
    is_sign = "FRS_Sign_Narrative" in options

    if "FRS_Pure_Sign" in options:
        raise NotImplementedError(
            "Ramo 'FRS_Pure_Sign' (sem restricao narrativa) nao portado "
            "(nao usado em GenerateBasicResults)."
        )
    if "Penalty_Function_2" in options:
        raise NotImplementedError(
            "Ramo 'Penalty_Function_2' nao portado (nao usado em GenerateBasicResults)."
        )

    # ================================================================== #
    # DECOMPOSICOES INFORMACIONAL / ESTRUTURAL  (linhas ~139-406 do .m)
    # ================================================================== #
    if do_decomp and is_sign:
        # ---------------------------------------------------------------
        # Ramo 'FRS_Sign_Narrative' (linhas 168-213, 292-384 do .m)
        # ---------------------------------------------------------------
        RR_narrative = (
            _RR_SIGN_NARRATIVE if sign_restriction_vector is None
            else np.asarray(sign_restriction_vector, dtype=float)
        )
        A0_MT, A0_draws = FSR_financial_shock_sign_restriction_narrative_change(
            SIGMA, Companion, RR_narrative, U,
            ndraws=n_sign_draws, seed=sign_seed,
            financial_shock_idx=financial_shock_idx, investment_idx=investment_idx,
            narr_q3=narr_q3, narr_q4=narr_q4, narr_end=narr_end,
            max_trials=sign_max_trials,
        )
        n_draws = A0_draws.shape[2]

        # -- IRF.MT (ponto central) e IRF.all (resposta ao 1o choque, cada
        # sorteio) -- linhas 204-212 do .m --
        IRF_MT = calculate_IRF(Companion, N, p, A0_MT, 20)            # (N*N, 21)

        Mpow = np.empty((21, N, N))                                  # H F^h H'  (sem A0)
        Cpow_h = np.eye(N * p)
        for h in range(21):
            Mpow[h] = bigeye_sec @ Cpow_h @ bigeye_sec.T
            Cpow_h = Cpow_h @ Companion
        a0_col_all = A0_draws[:, 0, :]                                # (N, n_draws) 1o choque de cada sorteio
        IRF_all = np.stack([Mpow[h] @ a0_col_all for h in range(21)], axis=1)  # (N, 21, n_draws)
        IRF = {"MT": IRF_MT, "all": IRF_all}

        # -- shock_decom.cycle / .trend para cada um dos n_draws sorteios
        # (linhas 319-377 do .m) -- vetorizado via convolucao no tempo em
        # vez do laco duplo O(T^2) do .m (repetido para cada sorteio) --
        BigPhi = np.linalg.solve(bigeye - Companion, np.eye(N * p))
        SB = selector_vec @ bigeye_sec
        BE = bigeye_sec.T
        nX = X.shape[0]

        M_cycle = np.empty((nX, n_targets, N))
        Cpow = np.eye(N * p)
        for c in range(nX):
            M_cycle[c] = SB @ (phi @ Cpow) @ BE
            Cpow = Cpow @ Companion
        T_info = SB @ BigPhi @ BE                                    # (n_targets, N)

        Shock_cycle = np.empty((nX, N, n_targets, n_draws))
        Shock_trend = np.empty((nX, N, n_targets, n_draws))
        n_fft = 2 * nX - 1
        for k in range(n_draws):
            A0_k = A0_draws[:, :, k]
            eta_k = (np.linalg.solve(A0_k, U.T)).T                   # (T, N)

            T_shock_k = T_info @ A0_k                                 # (n_targets, N)
            Shock_trend[:, :, :, k] = np.transpose(
                T_shock_k[None, :, :] * eta_k[:, None, :], (0, 2, 1)
            )

            MA_cycle_k = M_cycle @ A0_k                               # (nX, n_targets, N)
            MA_fft = np.fft.rfft(MA_cycle_k, n=n_fft, axis=0)
            eta_fft = np.fft.rfft(eta_k, n=n_fft, axis=0)
            conv = np.fft.irfft(MA_fft * eta_fft[:, None, :], n=n_fft, axis=0)
            Shock_cycle[:, :, :, k] = np.transpose(conv[:nX], (0, 2, 1))

        shock_decom = {"cycle": Shock_cycle, "trend": Shock_trend}
        # Info_decom, FEVD e Cross_Correl NAO sao calculados neste ramo:
        # GenerateBasicResults.py so consome shock_decom e IRF daqui.

    elif do_decomp:
        # -- identificacao de A0 --
        if is_chol:
            A0 = np.linalg.cholesky(SIGMA)          # chol(SIGMA,'lower')
        elif is_pf:
            RR = np.zeros((N, N))
            RR[financial_shock_idx, 0] = 1.0        # .m: RR(16,1)=1  (EBP nos EUA)
            if pf_second_idx is not None:
                RR[pf_second_idx, 1] = 1.0          # .m: RR(23,2)=1  (ignorado: nshock=1)
            A0, _fflag = uhligpenalty(
                np.linalg.cholesky(SIGMA), Companion,
                np.sqrt(np.diag(SIGMA)), RR, 3, 1,
            )
        else:
            raise NotImplementedError(
                "Com 'Decomposition' e preciso indicar 'Choleski', "
                "'Penalty_Function' ou 'FRS_Sign_Narrative'."
            )

        # -- IRF (linha ~203 do .m) --
        IRF = calculate_IRF(Companion, N, p, A0, 20)                  # (N*N, 21)

        # -- choques estruturais historicos + contrafactual so financeiro --
        A0_inv = np.linalg.solve(A0, np.eye(N))
        eta = (A0_inv @ U.T).T                                       # (T, N)
        cf_eta = np.zeros_like(U)
        if is_chol:
            cf_eta[:, financial_shock_idx] = eta[:, financial_shock_idx]  # .m: cf_eta(:,16)
        else:
            cf_eta[:, 0] = eta[:, 0]                                 # .m: cf_eta(:,1)
        cf_U = (A0 @ cf_eta.T).T                                     # (T, N)

        # -- pre-calculos comuns aos somatorios (linhas ~262-288 do .m) --
        BigPhi = np.linalg.solve(bigeye - Companion, np.eye(N * p))
        SB = selector_vec @ bigeye_sec                               # (n_targets, K)
        BE = bigeye_sec.T                                            # (K, N)

        nX = X.shape[0]                                              # == T
        nFEVD = 101
        n_pow = max(nX, nFEVD)

        # phi @ Companion^c  para c = 0 .. n_pow-1  (reaproveitado no FEVD)
        phiC = np.empty((n_pow, N * p, N * p))
        M_cycle = np.empty((nX, n_targets, N))
        Cpow = np.eye(N * p)
        for c in range(n_pow):
            phiC[c] = phi @ Cpow
            if c < nX:
                M_cycle[c] = SB @ phiC[c] @ BE
            Cpow = Cpow @ Companion
        MA_cycle = M_cycle @ A0                                      # (nX, n_targets, N)
        T_info = SB @ BigPhi @ BE                                    # (n_targets, N)
        T_shock = T_info @ A0                                        # (n_targets, N)

        Info_cycle = np.zeros((nX, N, n_targets))
        Info_cycle_cf = np.zeros((nX, N, n_targets))
        Info_trend = np.zeros((nX, N, n_targets))
        Shock_cycle = np.zeros((nX, N, n_targets))
        Shock_trend = np.zeros((nX, N, n_targets))

        # M * diag(v)  ==  M * v[None, :]  (escala de colunas); ".T" leva de
        # (n_targets, N) para (N, n_targets), como no .m (transposta final)
        for j in range(nX):
            # termo de tendencia: so quando ii == jj  (c = 0, r = j)
            Info_trend[j] = (T_info * U[j][None, :]).T
            Shock_trend[j] = (T_shock * eta[j][None, :]).T
            for c in range(j + 1):
                r = j - c
                Info_cycle[j] += (M_cycle[c] * U[r][None, :]).T
                Info_cycle_cf[j] += (M_cycle[c] * cf_U[r][None, :]).T
                Shock_cycle[j] += (MA_cycle[c] * eta[r][None, :]).T

        Info_decom = {"cycle": Info_cycle, "trend": Info_trend, "cycle_cf": Info_cycle_cf}
        shock_decom = {"cycle": Shock_cycle, "trend": Shock_trend}

        # -- FEVD do ciclo e da tendencia (linhas ~388-406 do .m) --
        FEVD_cycle = np.zeros((N, n_targets, nFEVD))
        for i in range(nFEVD):
            full = bigeye_sec @ phiC[i] @ BE @ A0                    # (N, N)
            temp = full[target_variable, :] ** 2                     # (n_targets, N)
            if i == 0:
                FEVD_cycle[:, :, 0] = temp.T
            else:
                FEVD_cycle[:, :, i] = FEVD_cycle[:, :, i - 1] + temp.T

        tr = bigeye_sec @ BigPhi @ BE @ A0
        FEVD_trend = (tr[target_variable, :] ** 2).T                 # (N, n_targets)
        FEVD_trend = 100 * FEVD_trend / FEVD_trend.sum(axis=0, keepdims=True)
        FEVD = {"cycle": FEVD_cycle, "trend": FEVD_trend}

    # ================================================================== #
    # CORRELACOES CRUZADAS + ERRO-PADRAO DO CICLO (linhas ~411-533 do .m)
    # Kamber, Morley & Wong (REStat, 2018), apendice online
    # ================================================================== #
    if "Cross_Correlations" in options:
        N5 = 5 * N
        Q = np.zeros((N5, N5))
        Q[:N, :N] = SIGMA
        Comp5 = np.zeros((N5, N5))
        Comp5[:N, :N * p] = A_post.T
        Comp5[N:, :4 * N] = np.eye(4 * N)
        phi5 = -Comp5 @ np.linalg.solve(np.eye(N5) - Comp5, np.eye(N5))

        # SIGMA_X resolve  SIGMA_X = F SIGMA_X F' + Q, que e exatamente
        # vec(SIGMA_X) = (I - kron(F,F))^{-1} vec(Q)  do .m -- so que sem
        # montar a matriz (5N)^2 x (5N)^2 (equacao de Lyapunov discreta).
        SIGMA_X = solve_discrete_lyapunov(Comp5, Q)
        Covar_unc = phi5 @ SIGMA_X @ phi5.T

        Std_err = np.sqrt(np.diag(Covar_unc[:N, :N]))
        d = np.sqrt(np.diag(Covar_unc))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr_unc = Covar_unc / d[:, None] / d[None, :]

        lag_idx = 4 * N + target_variable
        Cross_Correl = {
            "Std_err": Std_err,
            "lag_4_unconditional_Xcorrel": corr_unc[np.ix_(lag_idx, target_variable)],
            "unconditional_contemporaneous": corr_unc[np.ix_(target_variable, target_variable)],
        }

        # correlacao dinamica CONDICIONAL a um choque financeiro identificado
        if do_decomp and (is_chol or is_pf):
            A0_restricted = np.zeros((N, N))
            if is_chol:
                A0_restricted[:, financial_shock_idx] = A0[:, financial_shock_idx]  # .m: A0_restricted(:,16)  (EBP)
            else:
                A0_restricted[:, 0] = A0[:, 0]
            Q_r = np.zeros((N5, N5))
            Q_r[:N, :N] = A0_restricted @ A0_restricted.T
            SIGMA_X_r = solve_discrete_lyapunov(Comp5, Q_r)
            Covar_cond = phi5 @ SIGMA_X_r @ phi5.T
            dc = np.sqrt(np.diag(Covar_cond))
            with np.errstate(divide="ignore", invalid="ignore"):
                corr_cond = Covar_cond / dc[:, None] / dc[None, :]
            Cross_Correl["lag_4_conditional_Xcorrel"] = corr_cond[np.ix_(lag_idx, target_variable)]
            Cross_Correl["conditional_contemporaneous"] = corr_cond[np.ix_(target_variable, target_variable)]

    return BN_cycle, Info_decom, shock_decom, IRF, FEVD, Cross_Correl
