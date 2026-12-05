"""
Issue #7: formaliza a escolha de lambda SEM vazamento de informacao
temporal. A V1 do Henrique propos o protocolo (treino 2003T1-2014T4, 20
previsoes 1 passo a frente de 2015T1 a 2019T4) mas o diagnostico exploratorio
dele usa paineis cuja sazonalidade (STL) e quebras estruturais foram
calculadas com a amostra inteira -- o proprio Henrique identificou isso como
vazamento. Aqui, para cada uma das 20 origens, a sazonalidade e a quebra
estrutural sao recalculadas usando SO os dados disponiveis ate aquela
origem.

Escopo (por causa do prazo): painel core de 11 variaveis (sem EMBI/FBKF),
conversao por medias trimestrais. O diagnostico do Henrique usou um painel
de 13 variaveis; estender esta versao sem vazamento para esse painel fica
para depois.

Nao altera build_panel.py, build_panel_sa.py nem nenhum painel existente --
reconstroi tudo internamente, so para este diagnostico.

Uso:  python calibrar_lambda_sem_vazamento.py
"""
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

_THIS = os.path.dirname(os.path.abspath(__file__))
_TRAD = os.path.normpath(os.path.join(_THIS, "..", "TraduçãoPy"))
for _d in (_TRAD, os.path.join(_TRAD, "_func")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from scipy.stats import ttest_ind  # noqa: E402

from olsvar import olsvar  # noqa: E402
from supFadjustment import supFadjustment  # noqa: E402
import build_panel as bp  # noqa: E402

PASTA = "médias trimestrais"
P = 4
AJUSTADAS = ['PIB', 'Consumo', 'IPCA', 'Producao_Industrial', 'Cap_Utilizacao', 'M1', 'M2', 'Credito']
CORE = [n for _a, (n, _c) in bp.VARIAVEIS.items() if n not in bp.NOMES_TARDIOS]
COD = {n: c for _a, (n, c) in bp.VARIAVEIS.items()}
ORIGENS = pd.date_range("2015-03-01", "2019-12-01", freq="QS-MAR")
LAMBDAS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]


def construir_y_ate(data_corte):
    """Painel de 11 variaveis com STL e quebra estrutural recalculados
    usando so dados ate data_corte (inclusive) -- sem vazamento."""
    bruto, _ = bp.montar_painel(PASTA)
    bruto = bruto.loc[:data_corte]

    bruto_sa = bruto.copy()
    for nome in AJUSTADAS:
        s = bruto[nome].dropna()
        grade = pd.date_range(s.index.min(), s.index.max(), freq="QS-MAR")
        s = s.reindex(grade)
        if COD[nome] == 1:
            x = np.log(s)
            sa = np.exp(x - STL(x, period=4, robust=True).fit().seasonal)
        else:
            sa = s - STL(s, period=4, robust=True).fit().seasonal
        bruto_sa[nome] = sa.reindex(bruto.index)

    transformado = pd.DataFrame(index=bruto_sa.index)
    for nome in CORE:
        c = COD[nome]
        transformado[nome] = 100 * np.log(bruto_sa[nome]).diff() if c == 1 else bruto_sa[nome]
    transformado = transformado.loc[transformado.index >= bp.DATA_INICIO].dropna()

    y = transformado[CORE].values.astype(float)
    dt = transformado.index
    dates = dt.year.values + (dt.month.values - 1) / 12.0

    T, N = y.shape
    tcut = int(np.floor(T / 2 + 0.5))
    for j in range(N):
        _, pv = ttest_ind(y[:tcut, j], y[tcut:, j], equal_var=True, nan_policy='omit')
        if pv < 0.1:
            y[:, j] = supFadjustment(y[:, j], dates, CORE[j])

    return y


def passo_residual(y, p, lam, alvo=0):
    """Um passo a frente: treina em y[:-1], preve a ultima linha de y.
    Mesma logica (observacoes-dummy do prior de Minnesota) de
    BN_BVAR_oos_RMSE.m, isolada para um unico passo."""
    T, N = y.shape
    y2 = np.vstack([np.zeros((p, N)), y])
    K = p * N
    Y = y2[p:, :]
    X = np.hstack([y2[p - i:y2.shape[0] - i, :] for i in range(1, p + 1)])
    jj = T - 1

    small_sig2 = np.ones(N)
    Stack_AR_coeff = np.zeros((p, N))
    for i in range(N):
        tmp = np.concatenate([np.zeros(p), Y[:jj, i]])
        _, sig2, _, _, _ = olsvar(tmp, p, 1)
        small_sig2[i] = np.asarray(sig2).item()

    Y_d = np.vstack([np.zeros((N * p, N)), np.diag(np.sqrt(small_sig2))])
    for i in range(p):
        Y_d[i * N:(i + 1) * N, :] = np.diag(Stack_AR_coeff[i, :] * (i + 1) * np.sqrt(small_sig2)) / lam
    X_d = np.vstack([
        np.kron(np.diag(np.arange(1, p + 1)), np.diag(np.sqrt(small_sig2) / lam)),
        np.zeros((N, K)),
    ])
    Y_star = np.vstack([Y[:jj, :], Y_d])
    X_star = np.vstack([X[:jj, :], X_d])
    A_post = np.linalg.solve(X_star.T @ X_star, X_star.T @ Y_star)
    Y_F = X[jj:jj + 1, :] @ A_post
    return (Y[jj:jj + 1, :] - Y_F).ravel()[alvo]


def main():
    tic = time.time()
    print(f"Construindo {len(ORIGENS)} paineis (um por origem de previsao, STL e quebras recalculadas em cada um)...")
    ys = []
    for i, origem in enumerate(ORIGENS):
        y = construir_y_ate(origem)
        ys.append(y)
        print(f"  [{i+1}/{len(ORIGENS)}] origem {origem.date()}: T={y.shape[0]} trimestres")
    print(f"Paineis prontos em {time.time()-tic:.1f}s\n")

    print(f"{'lambda':>8s} {'variancia':>11s} {'RMSE':>8s}")
    resultados = []
    for lam in LAMBDAS:
        resid = np.array([passo_residual(y, P, lam, alvo=0) for y in ys])
        var = resid.var(ddof=1)
        rmse = np.sqrt(np.mean(resid ** 2))
        resultados.append((lam, var, rmse))
        print(f"{lam:8.3f} {var:11.4f} {rmse:8.4f}")

    var_arr = np.array([r[1] for r in resultados])
    rmse_arr = np.array([r[2] for r in resultados])
    melhor_var = LAMBDAS[int(np.argmin(var_arr))]
    melhor_rmse = LAMBDAS[int(np.argmin(rmse_arr))]
    var_005 = resultados[LAMBDAS.index(0.05)][1]
    reducao = 100 * (1 - var_arr.min() / var_005)

    print(f"\nMelhor lambda pela variancia: {melhor_var}")
    print(f"Melhor lambda pelo RMSE: {melhor_rmse}")
    print(f"Variancia com lambda=0.05: {var_005:.4f}")
    print(f"Reducao relativa da variancia (melhor vs 0,05): {reducao:.1f}%")

    with open("lambda_sem_vazamento_resumo.txt", "w", encoding="utf-8") as f:
        f.write("lambda,variancia,rmse\n")
        for lam, var, rmse in resultados:
            f.write(f"{lam},{var:.6f},{rmse:.6f}\n")
        f.write(f"\nmelhor_lambda_variancia,{melhor_var}\n")
        f.write(f"melhor_lambda_rmse,{melhor_rmse}\n")
        f.write(f"variancia_lambda_005,{var_005:.6f}\n")
        f.write(f"reducao_relativa_pct,{reducao:.1f}\n")
    print("\nResumo gravado em lambda_sem_vazamento_resumo.txt")


if __name__ == "__main__":
    main()
