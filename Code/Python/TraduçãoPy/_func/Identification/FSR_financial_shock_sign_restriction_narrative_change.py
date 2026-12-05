import numpy as np

from Historical_decomposition import Historical_decomposition


def _rows_of_H_Fh_Ht(Companion, N, p, rows, n_h):
    """
    Para h = 0..n_h-1, devolve as linhas `rows` (0-based) de
    H @ Companion^h @ H'  (H = bigeye_sec, a matriz que so pega as N
    variaveis "atuais" da forma companion). Isso e o pedaco de
    calculate_IRF que NAO depende do candidato A0 -- pre-calculado uma unica
    vez e reaproveitado em todas as tentativas/sorteios.
    """
    H = np.hstack([np.eye(N), np.zeros((N, N * (p - 1)))])
    Ht = H.T
    out = np.empty((n_h, len(rows), N))
    Cpow = np.eye(N * p)
    for h in range(n_h):
        out[h] = (H @ Cpow @ Ht)[rows, :]
        Cpow = Cpow @ Companion
    return out


def FSR_financial_shock_sign_restriction_narrative_change(
    SIGMA, Companion, RR, U, ndraws=1000, seed=None, verbose=True,
    batch=500, max_trials=None,
    financial_shock_idx=15, gdp_idx=0, investment_idx=12,
    narr_q3=142, narr_q4=143, narr_end=144,
):
    """
    Porte de _func/Identification/FSR_financial_shock_sign_restriction_narrative_change.m
    (Benjamin Wong, Monash University, Mar. 2019).

    Identifica um choque financeiro por restricao de sinal (matriz RR) +
    restricao narrativa: entre rotacoes aleatorias da Cholesky de SIGMA,
    mantem so as que fazem o choque financeiro identificado responder por
    pelo menos metade do alargamento da variavel-ancora financeira (`
    financial_shock_idx`, EBP no painel americano original) entre
    `narr_q3` e `narr_q4` (colapso do Lehman, 2008Q3-Q4, no painel
    original -- indices 142/143/144 0-based, fixos porque dependiam da
    amostra comecar em 1973Q1).

    Parametros adicionados em relacao ao .m original (todos com default
    identico ao comportamento fixo do .m, para nao alterar o painel
    americano):
        financial_shock_idx -- posicao da variavel-ancora (EBP nos EUA;
            para o Brasil, ver GenerateBasicResults_BR.py, usamos Credito)
        gdp_idx              -- posicao do PIB (usada para normalizar sinal)
        investment_idx        -- posicao do Investimento, usada na restricao
            "Investimento responde >= PIB"; None desativa essa restricao
            (nao temos Investimento no painel brasileiro)
        narr_q3, narr_q4, narr_end -- indices (0-based) da janela narrativa;
            recalcule para a data de interesse na amostra em uso

    Diferencas de implementacao em relacao ao .m (resultado matematicamente
    identico, so muda o custo):
      - as potencias de Companion usadas para obter a IRF da variavel-ancora
        a um choque (H*F^h*H') NAO dependem do candidato A0 e sao calculadas
        uma unica vez (rows_needed), nao a cada tentativa;
      - o teste de sinal e feito em lotes vetorizados (varios candidatos
        Haar-aleatorios de uma vez, via QR em lote) em vez de 1 por vez;
      - a decomposicao historica usada no teste de sinal/narrativa e obtida
        por convolucao causal (equivalente a Historical_decomposition, mas
        O(T) por candidato em vez de reconstruir a decomposicao inteira).

    Retorna (A0_MT, A0_draws), como no .m:
        A0_MT     -- A0 do "Fry-Pagan median target" entre os `ndraws` aceitos
        A0_draws  -- (N, N, ndraws) com as rotacoes aceitas (coluna 0 = choque financeiro)
    """
    rng = np.random.default_rng(seed)

    N = SIGMA.shape[0]
    p = Companion.shape[1] // N
    cholSigma = np.linalg.cholesky(SIGMA)

    EBP_IDX = financial_shock_idx
    GDP_IDX = gdp_idx
    INVEST_IDX = investment_idx
    NARR_Q3 = narr_q3
    NARR_Q4 = narr_q4
    NARR_END = narr_end

    Row_EBP = _rows_of_H_Fh_Ht(Companion, N, p, [EBP_IDX], NARR_END)[:, 0, :]  # (NARR_END, N)

    # variacao total do EBP entre 2008Q3 e 2008Q4 segundo a Cholesky (igual ao .m)
    HD_temp, _ = Historical_decomposition(cholSigma, Companion, U)
    total_variation = HD_temp.sum(axis=0)                                   # (T, N)
    total_change_in_spread = (
        total_variation[NARR_Q4, EBP_IDX] - total_variation[NARR_Q3, EBP_IDX]
    )

    A0_draws = np.zeros((N, N, ndraws))
    draws_found = 0
    trials = 0
    e0 = np.zeros(N)
    e0[0] = 1.0

    while draws_found < ndraws:
        if max_trials is not None and trials >= max_trials:
            raise RuntimeError(
                f"[FSR] limite de {max_trials} tentativas atingido com so "
                f"{draws_found}/{ndraws} sorteios aceitos."
            )

        # --- lote de candidatos ortogonais Haar-aleatorios ---
        # .m: Q=randn(N); Q=Q*Q'; [Q,R]=qr(Q); A0_candidate = cholSigma*Q
        G = rng.standard_normal((batch, N, N))
        S = G @ G.transpose(0, 2, 1)
        Qort, _ = np.linalg.qr(S)
        A0_cand = cholSigma @ Qort                                # (batch, N, N)
        trials += batch

        # normaliza o sinal de cada coluna (choque) pelo PIB
        flip = np.where(A0_cand[:, GDP_IDX, :] > 0, -1.0, 1.0)     # (batch, N)
        A0_cand = A0_cand * flip[:, None, :]

        # --- restricao de sinal, vetorizada em todo o lote ---
        with np.errstate(divide="ignore", invalid="ignore"):
            chk = RR[None, :, None] / A0_cand                      # (batch, N, N)
            if INVEST_IDX is not None:
                extra = A0_cand[:, INVEST_IDX, :] / A0_cand[:, GDP_IDX, :] - 1.0
                chk_full = np.concatenate([chk, extra[:, None, :]], axis=1)  # (batch, N+1, N)
            else:
                chk_full = chk
        match = ~np.any(chk_full < 0, axis=1)                       # (batch, N) bool

        b_idx, col_idx = np.nonzero(match)
        for b, j in zip(b_idx.tolist(), col_idx.tolist()):
            if draws_found >= ndraws:
                break
            a0_col = A0_cand[b, :, j]

            cols = [j] + [c for c in range(N) if c != j]
            A0_match_sign = A0_cand[b][:, cols]

            row0_Ainv = np.linalg.solve(A0_match_sign.T, e0)        # linha 0 de A0_match_sign^-1
            shock0 = U[:NARR_END, :] @ row0_Ainv                    # (144,) choque financeiro reconstruido
            irf_ebp = Row_EBP @ a0_col                              # (144,) resposta do EBP ao choque

            HD_Q3 = np.dot(irf_ebp[:NARR_Q4], shock0[:NARR_Q4][::-1])
            HD_Q4 = np.dot(irf_ebp[:NARR_END], shock0[:NARR_END][::-1])
            HD_check3 = HD_Q4 - HD_Q3

            if (shock0[NARR_Q3] > 0 and shock0[NARR_Q4] > 0
                    and HD_check3 > total_change_in_spread / 2):
                A0_draws[:, :, draws_found] = A0_match_sign
                draws_found += 1
                if verbose and draws_found % 200 == 0:
                    print(f"  [FSR] {draws_found}/{ndraws} sorteios aceitos "
                          f"({trials} tentativas, taxa ~{draws_found/trials:.3%})")

    if verbose:
        print(f"[FSR] concluido: {ndraws} sorteios aceitos em {trials} tentativas "
              f"(taxa de aceitacao ~{ndraws/trials:.3%})")

    # --- Fry-Pagan median target: dentre os sorteios aceitos, pega o mais
    # "central" (resposta do PIB a cada choque mais proxima da mediana entre
    # sorteios, normalizada pelo desvio-padrao entre sorteios) ---
    col1 = A0_draws[GDP_IDX, :, :]                                   # (N choques, ndraws)
    medianas = np.median(col1, axis=1, keepdims=True)
    desvios = (col1 - medianas) / col1.std(axis=1, ddof=1, keepdims=True)
    desvios_quad = np.sum(desvios ** 2, axis=0)                      # (ndraws,)
    mt = int(np.argmin(desvios_quad))
    A0_MT = A0_draws[:, :, mt]

    return A0_MT, A0_draws
