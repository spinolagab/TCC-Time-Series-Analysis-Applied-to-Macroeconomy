"""
Incerteza posterior dos contrafactuais (Cholesky e penalidade), Brasil e EUA, para o artigo v5.

Adaptado de posterior_br.py (Henrique Pena Ribeiro, pacote de 18/10/2026), com duas mudancas:
  1. amostrador igual ao dos autores (generate_posterior_IRF_shares.m, linhas 178 e 181):
     B ~ MN(B_moda, (X*'X*)^-1, Sigma_moda) e Sigma ~ IW(U*'U*, M-K-1), sorteados de forma independente;
  2. ancora de Cholesky/penalidade segundo a decisao hibrida (Credito), com EMBI mantido como robustez.

EUA: sorteios ja salvos pela replica (generate_posterior_IRF_shares, 1000 sorteios, baseline),
em Backup/Plots Tradução/EUA_baseline_posterior_{chol,pf,sign}_1000.npz (shares_posterior).

Bandas de 68% (quantis 16/84) sao o criterio usado por Berger, Richter e Wong (2022, Fig. 7);
as de 95% sao reportadas junto. Saida: Plots/Artigo_v5/posterior_contrafactuais.csv

Uso:  python posterior_contrafactuais.py [n_sorteios=1000]
"""
import contextlib
import io
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_THIS = os.path.dirname(os.path.abspath(__file__))
_TRAD = os.path.normpath(os.path.join(_THIS, "..", "TraduçãoPy"))
for _d in (_TRAD, os.path.join(_TRAD, "_func"), os.path.join(_TRAD, "_func", "Identification")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import invwishart  # noqa: E402

import br_ancora as ba  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from olsvar import olsvar  # noqa: E402
from uhligpenalty import uhligpenalty  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

OUT = os.path.join(_THIS, "Plots", "Artigo_v5")
# sorteios posteriores da reproducao americana (1.000 sorteios, 24/09/2026): copia no repositorio;
# se ausente, usa o local antigo, fora do repositorio (TCC/Backup/Plots Tradução)
EUA_NPZ = os.path.normpath(os.path.join(_THIS, "..", "TraduçãoPy", "Plots"))
if not os.path.exists(os.path.join(EUA_NPZ, "EUA_baseline_posterior_chol_1000.npz")):
    EUA_NPZ = os.path.normpath(os.path.join(_THIS, *[".."] * 5, "Backup", "Plots Tradução"))
JANELAS = {"2003T1-2005T4": ("2003Q1", "2005Q4"), "2008T2-2009T1": ("2008Q2", "2009Q1"),
           "2002T1-2005T4": ("2002Q1", "2005Q4")}
JANELAS_BR = {"2003T1-2005T4": ("2003Q1", "2005Q4"), "2008T2-2009T1": ("2008Q2", "2009Q1"),
              "2003T3-2008T3": ("2003Q3", "2008Q3")}
ESPECS = {"credito_11var": ("painel_core_11var_{}_sa.csv", "Credito"),
          "credito_12var": ("painel_core_12var_{}_sa.csv", "Credito"),
          "embi_12var": ("painel_core_12var_{}_sa.csv", "EMBI")}
LAM = 0.05
P = 4


def forma_reduzida(y, p=P, lam=LAM, linhas=None):
    y = np.asarray(y, float)
    T, N = y.shape
    K = N * p
    yb = np.vstack([np.zeros((p, N)), y - y.mean(axis=0)])
    s2 = np.array([np.asarray(olsvar(yb[:, i], p, 1)[1]).item() for i in range(N)])
    Y = yb[p:, :]
    X = np.hstack([yb[p - i:yb.shape[0] - i, :] for i in range(1, p + 1)])
    Yd = np.vstack([np.zeros((K, N)), np.diag(np.sqrt(s2))])
    Xd = np.vstack([np.kron(np.diag(np.arange(1, p + 1)), np.diag(np.sqrt(s2) / lam)), np.zeros((N, K))])
    # linhas: equacoes usadas na estimacao (None = todas); Y e X completos seguem para as contribuicoes
    Ys = np.vstack([Y if linhas is None else Y[linhas], Yd])
    Xs = np.vstack([X if linhas is None else X[linhas], Xd])
    V = np.linalg.inv(Xs.T @ Xs)
    B = V @ Xs.T @ Ys
    S = (Ys - Xs @ B).T @ (Ys - Xs @ B)
    return dict(T=T, N=N, K=K, Y=Y, X=X, B=B, V=V, S=S, M=Ys.shape[0], Sigma=S / (Ys.shape[0] - K))


def contribuicao(rf, B, Sigma, idx, metodo):
    N, K, T = rf["N"], rf["K"], rf["T"]
    U = rf["Y"] - rf["X"] @ B
    F = np.vstack([B.T, np.hstack([np.eye(K - N), np.zeros((K - N, N))])])
    if np.max(np.abs(np.linalg.eigvals(F))) >= 1:
        raise ValueError("VAR instavel")
    Pc = np.linalg.cholesky(Sigma)
    if metodo == "cholesky":
        a, e = Pc[:, idx], np.linalg.solve(Pc, U.T).T[:, idx]
    else:
        RR = np.zeros((N, N))
        RR[idx, 0] = 1.0
        A0, ok = uhligpenalty(Pc, F, np.sqrt(np.diag(Sigma)), RR, 3, 1)
        if not ok:
            raise ValueError("penalidade nao atendeu o sinal")
        a, e = A0[:, 0], np.linalg.solve(A0, U.T).T[:, 0]
    ey = np.zeros(K)
    ey[:N] = a
    st = -F @ np.linalg.solve(np.eye(K) - F, ey)
    irf = np.empty(T)
    for t in range(T):
        irf[t] = st[0]
        st = F @ st
    return np.convolve(irf, e)[:T]


def conferir_moda(rf, y, idx):
    _, _, sc, _, _, _ = BN_BVAR_Fshock(y, P, LAM, 1, [0], "Decomposition", "Choleski", financial_shock_idx=idx)
    _, _, sp, _, _, _ = BN_BVAR_Fshock(y, P, LAM, 1, [0], "Decomposition", "Penalty_Function",
                                       financial_shock_idx=idx, pf_second_idx=None)
    erro = max(np.max(np.abs(sc["cycle"][:, idx, 0] - contribuicao(rf, rf["B"], rf["Sigma"], idx, "cholesky"))),
               np.max(np.abs(sp["cycle"][:, 0, 0] - contribuicao(rf, rf["B"], rf["Sigma"], idx, "penalidade"))))
    assert erro < 1e-10, f"reimplementacao diverge do BN_BVAR_Fshock na moda ({erro})"
    return erro


def resumo(d):
    q = np.quantile(d, [.025, .16, .5, .84, .975])
    return dict(n=len(d), mediana=q[2], q16=q[1], q84=q[3], q025=q[0], q975=q[4], prob_pos=float((d > 0).mean()))


def main(n=1000, seed=20261018):
    os.makedirs(OUT, exist_ok=True)
    linhas = []
    for m, nome in [("chol", "cholesky"), ("pf", "penalidade"), ("sign", "sinal")]:
        s = np.load(os.path.join(EUA_NPZ, f"EUA_baseline_posterior_{m}_1000.npz"))["shares_posterior"]
        per = pd.period_range("1973Q1", periods=s.shape[0], freq="Q")
        for jan, (a, b) in JANELAS.items():
            d = s[per.get_loc(pd.Period(b, freq="Q"))] - s[per.get_loc(pd.Period(a, freq="Q"))]
            linhas.append(dict(pais="EUA", espec="baseline", conv="-", metodo=nome, janela=jan, **resumo(d)))

    rng = np.random.default_rng(seed)
    for espec, (csv, anc) in ESPECS.items():
        for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
            with contextlib.redirect_stdout(io.StringIO()):
                _, var, _, dates, y = ba.preparar(csv.format(conv))
            per = decimal_para_trimestre(dates)
            idx = var.index(anc)
            rf = forma_reduzida(y)
            erro = conferir_moda(rf, y, idx)
            LV, LS = np.linalg.cholesky(rf["V"]), np.linalg.cholesky(rf["Sigma"])
            res = {k: {j: [] for j in JANELAS_BR} for k in ["cholesky", "penalidade"]}
            falhas = {"cholesky": 0, "penalidade": 0}
            for _ in range(n):
                B = rf["B"] + LV @ rng.standard_normal((rf["K"], rf["N"])) @ LS.T
                Sig = invwishart.rvs(df=rf["M"] - rf["K"] - 1, scale=rf["S"], random_state=rng)
                for metodo in res:
                    try:
                        c = contribuicao(rf, B, Sig, idx, metodo)
                    except (ValueError, np.linalg.LinAlgError):
                        falhas[metodo] += 1
                        continue
                    for jan in res[metodo]:
                        a, b = JANELAS_BR[jan]
                        res[metodo][jan].append(c[per.get_loc(pd.Period(b, freq="Q"))] - c[per.get_loc(pd.Period(a, freq="Q"))])
            print(f"{espec:14s} {conv:21s} erro_moda={erro:.1e} falhas={falhas}", flush=True)
            for metodo, porjan in res.items():
                for jan, d in porjan.items():
                    linhas.append(dict(pais="Brasil", espec=espec, conv=conv, metodo=metodo, janela=jan,
                                       **resumo(np.array(d))))
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(OUT, "posterior_contrafactuais.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:+.2f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
