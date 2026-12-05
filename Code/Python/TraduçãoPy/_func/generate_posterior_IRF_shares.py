import multiprocessing as mp
import os
import sys

import numpy as np
from scipy.stats import invwishart

from olsvar import olsvar
from calculate_IRF import calculate_IRF
from cycle_share import cycle_share

_ID_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Identification")
if _ID_DIR not in sys.path:
    sys.path.insert(0, _ID_DIR)
from uhligpenalty import uhligpenalty  # noqa: E402

_RR_SIGN_NARRATIVE = np.array(
    [-1, -1, -1, -1, -1, -1, 1, -1, 0, 0, 0, -1, -1, 0, -1, 1, -1, 0, 0, 0, -1, -1, 1],
    dtype=float,
)

EBP_IDX = 15
GDP_IDX = 0
INVEST_IDX = 12
NARR_Q3 = 142
NARR_Q4 = 143
NARR_END = 144


def _rows_of_H_Fh_Ht(Companion, N, p, rows, n_h):
    H = np.hstack([np.eye(N), np.zeros((N, N * (p - 1)))])
    Ht = H.T
    out = np.empty((n_h, len(rows), N))
    Cpow = np.eye(N * p)
    for h in range(n_h):
        out[h] = (H @ Cpow @ Ht)[rows, :]
        Cpow = Cpow @ Companion
    return out


def _reduced_form_setup(y, p, lambda_val):
    """Tudo que so precisa ser calculado uma vez, compartilhado por todos os
    sorteios posteriores (serial ou em paralelo)."""
    y = np.asarray(y, dtype=float)
    T, N = y.shape

    y = y - y.mean(axis=0)
    y = np.vstack([np.zeros((p, N)), y])
    K = p * N
    n_rows = y.shape[0]

    small_sig2 = np.zeros(N)
    for i in range(N):
        _, sig2, _, _, _ = olsvar(y[:, i], p, 1)
        small_sig2[i] = np.asarray(sig2).item()

    Y = y[p:, :]
    X = np.hstack([y[p - i:n_rows - i, :] for i in range(1, p + 1)])

    Y_d = np.vstack([np.zeros((N * p, N)), np.diag(np.sqrt(small_sig2))])
    X_d = np.vstack([
        np.kron(np.diag(np.arange(1, p + 1)), np.diag(np.sqrt(small_sig2) / lambda_val)),
        np.zeros((N, K)),
    ])
    Y_star = np.vstack([Y, Y_d])
    X_star = np.vstack([X, X_d])

    A_post = np.linalg.solve(X_star.T @ X_star, X_star.T @ Y_star)
    U = Y - X @ A_post
    U_star = Y_star - X_star @ A_post
    SIGMA = (U_star.T @ U_star) / (Y_star.shape[0] - A_post.shape[0])

    Companion = np.vstack([
        A_post.T,
        np.hstack([np.eye(N * (p - 1)), np.zeros((N * (p - 1), N))]),
    ])

    XXinv = np.linalg.inv(X_star.T @ X_star)
    L_XXinv = np.linalg.cholesky(XXinv)
    L_SIGMA = np.linalg.cholesky(SIGMA)
    df_iw = U_star.shape[0] - A_post.shape[0] - 1

    return {
        "Y": Y, "X": X, "A_post": A_post, "U": U, "SIGMA": SIGMA,
        "Companion": Companion, "L_XXinv": L_XXinv, "L_SIGMA": L_SIGMA,
        "df_iw": df_iw, "U_star_TU_star": U_star.T @ U_star,
        "N": N, "T": T, "K": K,
    }


def _posterior_mode_A0(rf, method):
    SIGMA = rf["SIGMA"]
    Companion = rf["Companion"]
    N, p_times_N = SIGMA.shape[0], Companion.shape[1]
    p = p_times_N // N

    if method == "Choleski":
        A0 = np.linalg.cholesky(SIGMA)
        return np.hstack([A0[:, [EBP_IDX]], A0[:, :EBP_IDX], A0[:, EBP_IDX + 1:]])
    RR = np.zeros((N, N))
    RR[EBP_IDX, 0] = 1.0
    A0, _ = uhligpenalty(np.linalg.cholesky(SIGMA), Companion, np.sqrt(np.diag(SIGMA)), RR, 3, 1)
    return A0


def _one_draw(rf, method, p, nhor, n_reweight, rng):
    """Um sorteio posterior completo (equivale a uma iteracao do laco `for kk`
    da versao serial original). Nao depende de estado global alem de `rf`."""
    A_post = rf["A_post"]
    Companion = rf["Companion"]
    L_XXinv = rf["L_XXinv"]
    L_SIGMA = rf["L_SIGMA"]
    SIGMA_dummy_df = rf["df_iw"]
    U_star_TU_star = rf["U_star_TU_star"]
    Y, X = rf["Y"], rf["X"]
    N, K = rf["N"], rf["K"]

    Z = rng.standard_normal((K, N))
    A_draw = A_post + L_XXinv @ Z @ L_SIGMA.T
    SIGMA_draw = invwishart.rvs(df=SIGMA_dummy_df, scale=U_star_TU_star, random_state=rng)

    Companion_draw = Companion.copy()
    Companion_draw[:N, :] = A_draw.T

    if method in ("Choleski", "Penalty_Function"):
        if method == "Choleski":
            A0_draw = np.linalg.cholesky(SIGMA_draw)
            A0_draw = np.hstack([
                A0_draw[:, [EBP_IDX]], A0_draw[:, :EBP_IDX], A0_draw[:, EBP_IDX + 1:]
            ])
        else:
            RR = np.zeros((N, N))
            RR[EBP_IDX, 0] = 1.0
            A0_draw, _ = uhligpenalty(np.linalg.cholesky(SIGMA_draw), Companion_draw,
                                       np.sqrt(np.diag(SIGMA_draw)), RR, 3, 1)
        reweight = 1.0
    else:  # FRS_Sign_Narrative
        A_draw, Companion_draw, A0_draw, reweight = _sign_narrative_single_draw(
            A_post, L_XXinv, L_SIGMA, U_star_TU_star, SIGMA_dummy_df, Y, X, Companion, N, p,
            n_reweight=n_reweight, rng=rng, verbose=False,
        )

    IRF_temp = calculate_IRF(Companion_draw, N, p, A0_draw, nhor)
    irf_col = IRF_temp[:N, :]
    shares_col = cycle_share(Y, X, A_draw, A0_draw)[:, 0]
    return irf_col, shares_col, reweight


_WORKER_STATE = None


def _init_worker(rf, method, p, nhor, n_reweight):
    global _WORKER_STATE
    _WORKER_STATE = (rf, method, p, nhor, n_reweight)


def _worker_draw(seed):
    rf, method, p, nhor, n_reweight = _WORKER_STATE
    rng = np.random.default_rng(seed)
    return _one_draw(rf, method, p, nhor, n_reweight, rng)


def generate_posterior_IRF_shares(
    y, p, lambda_val, n_posterior_draws, nhor, method,
    seed=None, n_reweight=1000, verbose=True, n_workers=1,
):
    """
    Porte de _func/generate_posterior_IRF_shares.m (Benjamin Wong).

    Simula a distribuicao a posteriori das IRFs e da participacao do choque
    financeiro no ciclo do PIB (`cycle_share`), para os 3 metodos de
    identificacao ('Choleski', 'Penalty_Function', 'FRS_Sign_Narrative').

    Otimizacoes em relacao ao .m (resultado estatisticamente identico, so
    muda o custo):
      - o sorteio de A_draw usa a identidade da distribuicao normal-matricial
        em vez de montar e fatorar kron(SIGMA, inv(X'X)) a cada sorteio;
      - cycle_share usa convolucao no tempo em vez do laco O(T^2);
      - no ramo 'FRS_Sign_Narrative', a reponderacao tambem usa convolucao;
      - `n_workers > 1` distribui os sorteios (independentes entre si) por
        varios processos via multiprocessing.Pool -- e o ramo Sign+Narrative
        quem mais se beneficia disso, por ser o mais caro.

    NOTA (preservada de proposito): a condicao de aceitacao da reponderacao
    no .m usa "HD_check3" (valor dos dados reais) em vez de recalcula-lo com
    os choques simulados dessa replicacao -- reproduzido tal como esta, ver
    _sign_narrative_single_draw.

    NOTA sobre `seed`/paralelismo: cada sorteio recebe uma sub-semente
    independente derivada de `numpy.random.SeedSequence(seed).spawn(...)`.
    Isso torna o resultado reprodutivel (mesma seed -> mesmos sorteios) mas
    os sorteios individuais NAO sao identicos aos de uma chamada serial
    anterior com o mesmo `seed` simples (que usava um unico gerador avancado
    sequencialmente) -- ambas as formas sao estatisticamente validas.
    """
    rf = _reduced_form_setup(y, p, lambda_val)
    N, T = rf["N"], rf["T"]
    Y, X = rf["Y"], rf["X"]

    IRF_mode = None
    A0_mode = None
    if method in ("Choleski", "Penalty_Function"):
        A0_mode = _posterior_mode_A0(rf, method)
        IRF_mode = calculate_IRF(rf["Companion"], N, p, A0_mode, nhor)[:N, :]
    elif method != "FRS_Sign_Narrative":
        raise ValueError(f"metodo desconhecido: {method}")

    seed_seq = np.random.SeedSequence(seed)
    child_seeds = seed_seq.spawn(n_posterior_draws)

    IRF_all = np.empty((N, nhor + 1, n_posterior_draws))
    shares_all = np.empty((T, n_posterior_draws))
    reweights = np.ones(n_posterior_draws)

    if n_workers and n_workers > 1:
        # "fork" (padrao no Linux): os processos-filho herdam o processo pai
        # ja com sys.path ajustado, modulos importados e (se configurado
        # antes do primeiro import do numpy no processo principal) o BLAS
        # limitado a 1 thread -- evita ter que re-resolver imports ad-hoc
        # em cada processo-filho, o que "spawn" exigiria.
        ctx = mp.get_context("fork")
        with ctx.Pool(
            n_workers, initializer=_init_worker,
            initargs=(rf, method, p, nhor, n_reweight),
        ) as pool:
            for kk, (irf_col, shares_col, rew) in enumerate(
                pool.imap(_worker_draw, child_seeds, chunksize=4)
            ):
                IRF_all[:, :, kk] = irf_col
                shares_all[:, kk] = shares_col
                reweights[kk] = rew
                if verbose and (kk + 1) % 100 == 0:
                    print(f"  [posterior IRF/shares - {method}] {kk + 1}/{n_posterior_draws} "
                          f"({n_workers} processos)")
    else:
        for kk in range(n_posterior_draws):
            rng = np.random.default_rng(child_seeds[kk])
            irf_col, shares_col, rew = _one_draw(rf, method, p, nhor, n_reweight, rng)
            IRF_all[:, :, kk] = irf_col
            shares_all[:, kk] = shares_col
            reweights[kk] = rew
            if verbose and (kk + 1) % 100 == 0:
                print(f"  [posterior IRF/shares - {method}] {kk + 1}/{n_posterior_draws}")

    IRF = {"posterior": IRF_all}
    shares = {"posterior": shares_all}

    if method in ("Choleski", "Penalty_Function"):
        shares["mode"] = cycle_share(Y, X, rf["A_post"], A0_mode)[:, 0]
        IRF["mode"] = IRF_mode
    else:
        rng = np.random.default_rng(seed_seq.spawn(1)[0])
        probs = reweights / reweights.sum()
        new_idx = rng.choice(n_posterior_draws, size=n_posterior_draws, replace=True, p=probs)
        IRF["posterior"] = IRF_all[:, :, new_idx]
        shares["posterior"] = shares_all[:, new_idx]

    return IRF, shares


def _sign_narrative_single_draw(A_post, L_XXinv, L_SIGMA, U_star_TU_star, df_iw, Y, X,
                                 Companion, N, p, n_reweight, rng, verbose=False,
                                 progress_every=200, max_trials=None):
    """
    Um sorteio da posteriori (A_draw, SIGMA_draw) + rotacao A0 que satisfaz
    sinal + narrativa (linhas 197-380 do .m, ramo FRS_Sign_Narrative dentro
    do parfor). Redesenha tudo do zero (A_draw, SIGMA_draw E a rotacao Q) a
    cada tentativa ate achar uma combinacao valida -- e por isso mais caro
    que FSR_financial_shock_sign_restriction_narrative_change.py (que fixa
    Companion e so varia a rotacao).

    Devolve tambem o peso de reponderacao (n_reweight / numero de
    replicacoes simuladas que "confirmariam" essa mesma narrativa).

    Nao chama Historical_decomposition (o .m chama, mas e o(T*N^2) em Python
    puro e ficaria caro demais dentro do laco de tentativas): o
    total_change_in_spread e obtido pela mesma convolucao usada no resto do
    modulo, com resultado identico.
    """
    K = A_post.shape[0]
    e0 = np.zeros(N)
    e0[0] = 1.0
    n_fft = 2 * NARR_END - 1
    trials = 0

    while True:
        trials += 1
        if max_trials is not None and trials > max_trials:
            raise RuntimeError(
                f"[generate_posterior_IRF_shares] {max_trials} tentativas sem achar "
                "um sorteio que satisfaca sinal + narrativa."
            )

        Z = rng.standard_normal((K, N))
        A_draw = A_post + L_XXinv @ Z @ L_SIGMA.T
        U_draw = Y - X @ A_draw

        SIGMA_draw = invwishart.rvs(df=df_iw, scale=U_star_TU_star, random_state=rng)
        Companion_draw = Companion.copy()
        Companion_draw[:N, :] = A_draw.T
        cholSigma_draw = np.linalg.cholesky(SIGMA_draw)

        Row_EBP = _rows_of_H_Fh_Ht(Companion_draw, N, p, [EBP_IDX], NARR_END)[:, 0, :]  # (144, N)

        # total_change_in_spread via Cholesky, por convolucao (equivalente a
        # Historical_decomposition(cholSigma_draw,...) somado sobre os
        # choques, so que sem o laco duplo O(T*N^2) em Python puro)
        eta_chol = (np.linalg.solve(cholSigma_draw, U_draw[:NARR_END, :].T)).T   # (144, N)
        irf_ebp_chol = Row_EBP @ cholSigma_draw                                  # (144, N)
        conv_chol = np.fft.irfft(
            np.fft.rfft(irf_ebp_chol, n=n_fft, axis=0) * np.fft.rfft(eta_chol, n=n_fft, axis=0),
            n=n_fft, axis=0,
        )
        total_change_in_spread = conv_chol[NARR_Q4, :].sum() - conv_chol[NARR_Q3, :].sum()

        G = rng.standard_normal((N, N))
        S = G @ G.T
        Qort, _ = np.linalg.qr(S)
        A0_candidate = cholSigma_draw @ Qort
        flip = np.where(A0_candidate[GDP_IDX, :] > 0, -1.0, 1.0)
        A0_candidate = A0_candidate * flip[None, :]

        with np.errstate(divide="ignore", invalid="ignore"):
            chk = _RR_SIGN_NARRATIVE[:, None] / A0_candidate
            extra = A0_candidate[INVEST_IDX, :] / A0_candidate[GDP_IDX, :] - 1.0
        chk_full = np.vstack([chk, extra[None, :]])
        match_cols = np.where(~np.any(chk_full < 0, axis=0))[0]

        for j in match_cols:
            a0_col = A0_candidate[:, j]
            cols = [j] + [c for c in range(N) if c != j]
            A0_match_sign = A0_candidate[:, cols]

            row0_Ainv = np.linalg.solve(A0_match_sign.T, e0)
            shock0 = U_draw[:NARR_END, :] @ row0_Ainv
            irf_ebp = Row_EBP @ a0_col

            HD_Q3 = np.dot(irf_ebp[:NARR_Q4], shock0[:NARR_Q4][::-1])
            HD_Q4 = np.dot(irf_ebp[:NARR_END], shock0[:NARR_END][::-1])
            HD_check3 = HD_Q4 - HD_Q3

            if not (shock0[NARR_Q3] > 0 and shock0[NARR_Q4] > 0
                    and HD_check3 > total_change_in_spread / 2):
                continue

            # --- achou: reponderacao (linhas 325-366 do .m) ---
            if verbose:
                print(f"    [sign draw] achado em {trials} tentativas")
            A0_draw = A0_match_sign
            A0_inv = np.linalg.inv(A0_draw)
            IRF_EBP_ALL = Row_EBP @ A0_draw            # (144, N): resposta do EBP a cada choque

            simulated_shocks = rng.standard_normal((n_reweight, U_draw.shape[0], N))
            eta_sim = simulated_shocks[:, :NARR_END, :] @ A0_inv.T   # (n_reweight, 144, N)

            EBP_fft = np.fft.rfft(IRF_EBP_ALL, n=n_fft, axis=0)             # (freq, N)
            eta_fft = np.fft.rfft(eta_sim, n=n_fft, axis=1)                 # (n_reweight, freq, N)
            conv = np.fft.irfft(EBP_fft[None, :, :] * eta_fft, n=n_fft, axis=1)  # (n_reweight, n_fft, N)
            total_change_sim = conv[:, NARR_Q4, :].sum(axis=1) - conv[:, NARR_Q3, :].sum(axis=1)

            fin_shock_sim = eta_sim[:, :, 0]                # choque financeiro (coluna 0), simulado
            # NOTA (preservada, ver docstring do modulo): compara com o
            # HD_check3 dos dados reais, nao com um "check3_sim".
            aceita = (
                (fin_shock_sim[:, NARR_Q3] > 0)
                & (fin_shock_sim[:, NARR_Q4] > 0)
                & (HD_check3 > total_change_sim / 2)
            )
            peso = n_reweight / max(int(aceita.sum()), 1)

            return A_draw, Companion_draw, A0_draw, peso

        if verbose and trials % progress_every == 0:
            print(f"    [sign draw] {trials} tentativas, ainda procurando...")
