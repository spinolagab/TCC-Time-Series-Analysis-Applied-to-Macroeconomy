"""
Issue #7, versao completa: estende calibrar_lambda_sem_vazamento.py (que so
cobria o painel de 11 variaveis na conversao por media) para as 4 combinacoes
-- painel de 11 variaveis e de 13 (com EMBI e FBKF), nas duas conversoes.

Mesma logica sem vazamento: para cada uma das 20 origens de previsao
(2015T1-2019T4), a sazonalidade (STL, so nas 8 variaveis que precisam) e a
quebra estrutural (supFadjustment, em todas) sao recalculadas usando so os
dados disponiveis ate aquela origem. EMBI e FBKF nao levam STL (EMBI e nivel,
FBKF ja usa a serie oficial dessazonalizada), mas passam pela mesma quebra
estrutural, recalculada por origem.

Nao altera build_panel.py, build_panel_sa.py, build_panel_embi.py,
build_panel_fbkf.py nem nenhum painel existente -- reconstroi tudo
internamente, so para este diagnostico.

Uso:  python calibrar_lambda_sem_vazamento_completo.py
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
from build_panel_embi import baixar_diaria as embi_baixar_diaria, para_trimestral as embi_para_trimestral  # noqa: E402
from build_panel_fbkf import baixar as fbkf_baixar, COD_OFICIAL as FBKF_COD  # noqa: E402

P = 4
AJUSTADAS = ['PIB', 'Consumo', 'IPCA', 'Producao_Industrial', 'Cap_Utilizacao', 'M1', 'M2', 'Credito']
CORE = [n for _a, (n, _c) in bp.VARIAVEIS.items() if n not in bp.NOMES_TARDIOS]
COD = {n: c for _a, (n, c) in bp.VARIAVEIS.items()}
ORDEM_13 = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "Investimento",
            "EMBI", "Selic", "M1", "M2", "Credito", "Ibovespa", "Volatilidade_VIX"]
ORIGENS = pd.date_range("2015-03-01", "2019-12-01", freq="QS-MAR")
LAMBDAS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
CONVERSOES = {"médias trimestrais": "medias_trimestrais", "último mes trimestre": "ultimo_mes_trimestre"}


def construir_core_ate(pasta, data_corte):
    """Painel de 11 variaveis (DataFrame), com STL recalculado so com dados
    ate data_corte (inclusive). Ainda SEM quebra estrutural (aplicada depois,
    junto com EMBI/FBKF, para cobrir todas as colunas do painel final)."""
    bruto, _ = bp.montar_painel(pasta)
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
    return transformado


def obter_embi_ate(conv_slug, data_corte, diaria):
    tri = (embi_para_trimestral(diaria, conv_slug) / 100.0).rename("EMBI")
    return tri.loc[:data_corte]


def obter_fbkf_ate(data_corte, oficial_bruto):
    oficial = oficial_bruto.copy()
    oficial.index = oficial.index.to_period("Q").asfreq("M", "end").to_timestamp()
    cresc = (100 * np.log(oficial).diff()).rename("Investimento")
    return cresc.loc[:data_corte]


def finalizar_y(df, nomes):
    """Aplica a quebra estrutural (recalculada so com os dados ja truncados)
    e devolve o array y pronto para o BVAR."""
    df = df[nomes].dropna()
    y = df.values.astype(float)
    dt = df.index
    dates = dt.year.values + (dt.month.values - 1) / 12.0

    T, N = y.shape
    tcut = int(np.floor(T / 2 + 0.5))
    for j in range(N):
        _, pv = ttest_ind(y[:tcut, j], y[tcut:, j], equal_var=True, nan_policy='omit')
        if pv < 0.1:
            y[:, j] = supFadjustment(y[:, j], dates, nomes[j])
    return y


def passo_residual(y, p, lam, alvo=0):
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
    diaria_embi = embi_baixar_diaria()
    fbkf_oficial = fbkf_baixar(FBKF_COD)
    print(f"EMBI e FBKF brutos baixados/cacheados em {time.time()-tic:.1f}s\n")

    resultados = {}  # (painel, pasta) -> lista de ys (20 origens)
    for pasta in CONVERSOES:
        conv_slug = CONVERSOES[pasta]
        ys_11, ys_13 = [], []
        print(f"Construindo paineis para '{pasta}'...")
        for origem in ORIGENS:
            core_df = construir_core_ate(pasta, origem)
            y11 = finalizar_y(core_df, CORE)
            ys_11.append(y11)

            embi = obter_embi_ate(conv_slug, origem, diaria_embi)
            fbkf = obter_fbkf_ate(origem, fbkf_oficial)
            df13 = core_df.join(embi, how="inner").join(fbkf, how="inner")
            y13 = finalizar_y(df13, ORDEM_13)
            ys_13.append(y13)
        resultados[("11var", pasta)] = ys_11
        resultados[("13var", pasta)] = ys_13
        print(f"  prontos (T final: 11var={ys_11[-1].shape[0]}, 13var={ys_13[-1].shape[0]})")

    print(f"\nTodos os paineis prontos em {time.time()-tic:.1f}s\n")

    linhas_resumo = []
    for (painel, pasta), ys in resultados.items():
        print(f"\n=== {painel}, {pasta} ===")
        print(f"{'lambda':>8s} {'variancia':>11s} {'RMSE':>8s}")
        vals = []
        for lam in LAMBDAS:
            resid = np.array([passo_residual(y, P, lam, alvo=0) for y in ys])
            var = resid.var(ddof=1)
            rmse = np.sqrt(np.mean(resid ** 2))
            vals.append((lam, var, rmse))
            print(f"{lam:8.3f} {var:11.4f} {rmse:8.4f}")
        var_arr = np.array([v[1] for v in vals])
        rmse_arr = np.array([v[2] for v in vals])
        melhor_var = LAMBDAS[int(np.argmin(var_arr))]
        melhor_rmse = LAMBDAS[int(np.argmin(rmse_arr))]
        var_005 = vals[LAMBDAS.index(0.05)][1]
        reducao = 100 * (1 - var_arr.min() / var_005)
        print(f"Melhor lambda (variancia): {melhor_var} | (RMSE): {melhor_rmse} | "
              f"var(0,05)={var_005:.4f} | reducao={reducao:.1f}%")
        linhas_resumo.append((painel, pasta, melhor_var, melhor_rmse, var_005, var_arr.min(), reducao))

    print(f"\n{'painel':8s} {'conversao':22s} {'melhor_var':>10s} {'melhor_rmse':>11s} {'var(0.05)':>10s} {'var_min':>8s} {'reducao%':>9s}")
    for painel, pasta, mv, mr, v005, vmin, red in linhas_resumo:
        print(f"{painel:8s} {pasta:22s} {mv:10.3f} {mr:11.3f} {v005:10.4f} {vmin:8.4f} {red:9.1f}")

    with open("lambda_sem_vazamento_completo_resumo.txt", "w", encoding="utf-8") as f:
        f.write("painel,conversao,melhor_lambda_variancia,melhor_lambda_rmse,var_lambda005,var_minima,reducao_pct\n")
        for painel, pasta, mv, mr, v005, vmin, red in linhas_resumo:
            f.write(f"{painel},{pasta},{mv},{mr},{v005:.6f},{vmin:.6f},{red:.1f}\n")
    print("\nResumo gravado em lambda_sem_vazamento_completo_resumo.txt")


if __name__ == "__main__":
    main()
