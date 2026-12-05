"""
Rodada de 30/10/2026, R3 de REGRAS_PRE_REGISTRADAS_30out.md: calibracao de lambda por previsao um
passo a frente do PIB em pseudo-tempo real, corrigindo dois problemas de
Brasil/calibrar_lambda_sem_vazamento_completo.py apontados no parecer de 29/10:

  1. la, o painel era cortado ATE o trimestre-alvo (inclusive) e o alvo era a ultima linha: o proprio
     alvo entrava no STL e na deteccao de quebras dos dados de treino;
  2. la, a previsao nao retirava medias (o BVAR principal retira), e as series sem quebra entravam com
     a media -- p.ex. utilizacao da capacidade com media ~82 num VAR sem intercepto.

Aqui, para cada alvo t (2015T1..2019T4):
  - treino: painel montado so com dados ate t-1 (STL sobre a historia desde 1990, como em
    build_panel_sa; transformacoes; teste t + sup-F para as quebras), cada serie menos a media do seu
    regime (o que zera tambem as series sem quebra) e prior com as escalas do treino;
  - alvo: crescimento dessazonalizado do PIB em t, com STL calculado com dados ate t, menos a media do
    ultimo regime do PIB no treino;
  - previsao: x_t (defasagens t-1..t-4 do treino ajustado) vezes os coeficientes do treino.
O conjunto de series com STL e o da especificacao principal (as oito da uniao das conversoes), fixo.

Roda nas duas bases -- 'corrigido' (este diretorio) e 'nominal' (Code/Python/Brasil, como ate a v13)
-- para separar o efeito do protocolo do efeito dos dados. Paineis de 11 e 13 variaveis (13 = com
EMBI+ e FBKF, ate 2024T2), nas duas conversoes.

Saidas novas em Plots/Calibracao_pseudo_tempo_real/.  Uso:  python calibrar_lambda_pseudo_tempo_real.py
"""
import contextlib
import importlib.util
import io
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_THIS = os.path.dirname(os.path.abspath(__file__))
_TRAD = os.path.normpath(os.path.join(_THIS, "..", "TraduçãoPy"))
for _d in (_THIS, _TRAD, os.path.join(_TRAD, "_func")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ttest_ind  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402

from olsvar import olsvar  # noqa: E402
from build_panel_embi import baixar_diaria as embi_baixar_diaria, para_trimestral as embi_para_trimestral  # noqa: E402
from build_panel_fbkf import baixar as fbkf_baixar, COD_OFICIAL as FBKF_COD  # noqa: E402

OUT = os.path.join(_THIS, "Plots", "Calibracao_pseudo_tempo_real")
P = 4
AJUSTADAS = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "M1", "M2", "Credito"]
ORDEM_13 = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "Investimento",
            "EMBI", "Selic", "M1", "M2", "Credito", "Ibovespa", "Volatilidade_VIX"]
ALVOS = pd.date_range("2015-03-01", "2019-12-01", freq="QS-MAR")
LAMBDAS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
CONVERSOES = {"médias trimestrais": "medias_trimestrais", "último mes trimestre": "ultimo_mes_trimestre"}


def carregar_bp(nome, pasta_codigo):
    spec = importlib.util.spec_from_file_location(nome, os.path.join(pasta_codigo, "build_panel.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASES = {"corrigido": carregar_bp("bp_corrigido", _THIS),
         "nominal": carregar_bp("bp_nominal", os.path.normpath(os.path.join(_THIS, "..", "Brasil")))}


def painel_ate(bp, pasta, corte):
    """Painel de 11 variaveis (transformado, dessazonalizado) com dados ate `corte` inclusive."""
    bruto = pd.concat([bp.carregar_variavel(pasta, a) for a in bp.VARIAVEIS], axis=1, sort=True)
    bruto = bruto.loc[(bruto.index >= "1990-01-01") & (bruto.index <= corte)]
    for arquivo, (nome, codigo) in bp.VARIAVEIS.items():
        if nome not in AJUSTADAS:
            continue
        s = bruto[arquivo].dropna()
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="QS-MAR"))
        if codigo == 1:
            x = np.log(s)
            sa = np.exp(x - STL(x, period=4, robust=True).fit().seasonal)
        else:
            sa = s - STL(s, period=4, robust=True).fit().seasonal
        bruto[arquivo] = sa.reindex(bruto.index)
    out = pd.DataFrame(index=bruto.index)
    for arquivo, (nome, codigo) in bp.VARIAVEIS.items():
        if nome in bp.NOMES_TARDIOS:
            continue
        out[nome] = 100 * np.log(bruto[arquivo]).diff() if codigo == 1 else bruto[arquivo]
    return out.loc[out.index >= bp.DATA_INICIO]


def regimes(y):
    """Teste t entre metades + sup-F (como no codigo original), so com o treino. Devolve, por serie,
    o vetor de medias de regime em cada t do treino e a media do ultimo regime."""
    T, N = y.shape
    t2 = int(np.floor(T / 2 + 0.5))
    lo, hi = int(np.ceil(0.15 * T)) - 1, int(np.floor(0.85 * T))
    medias = np.tile(y.mean(axis=0), (T, 1))
    for j in range(N):
        if ttest_ind(y[:t2, j], y[t2:, j], equal_var=True)[1] >= 0.1:
            continue
        s = y[:, j]
        ssr_r = np.sum((s - s.mean()) ** 2)
        f = np.zeros(T)
        for jj in range(2, T + 1):
            k = jj - 1
            ssr = np.sum((s[:k] - s[:k].mean()) ** 2) + np.sum((s[k:] - s[k:].mean()) ** 2)
            f[jj - 1] = (ssr_r - ssr) / (ssr / (T - 2))
        k = int(np.where(f == f[lo:hi].max())[0][0])
        medias[:k, j] = s[:k].mean()
        medias[k:, j] = s[k:].mean()
    return medias, medias[-1]


def erro_um_passo(y_treino, alvo_pib, lam, p=P):
    """y_treino ja sem as medias de regime; alvo_pib na mesma escala."""
    T, N = y_treino.shape
    K = p * N
    y2 = np.vstack([np.zeros((p, N)), y_treino])
    Y = y2[p:, :]
    X = np.hstack([y2[p - i:y2.shape[0] - i, :] for i in range(1, p + 1)])
    s2 = np.array([np.asarray(olsvar(np.concatenate([np.zeros(p), Y[:, i]]), p, 1)[1]).item() for i in range(N)])
    Y_d = np.vstack([np.zeros((N * p, N)), np.diag(np.sqrt(s2))])
    X_d = np.vstack([np.kron(np.diag(np.arange(1, p + 1)), np.diag(np.sqrt(s2) / lam)), np.zeros((N, K))])
    A = np.linalg.solve(np.vstack([X, X_d]).T @ np.vstack([X, X_d]), np.vstack([X, X_d]).T @ np.vstack([Y, Y_d]))
    x_t = np.concatenate([y_treino[-i, :] for i in range(1, p + 1)])
    return alvo_pib - (x_t @ A)[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        diaria_embi = embi_baixar_diaria()
        fbkf_oficial = fbkf_baixar(FBKF_COD)
    fbkf_oficial.index = fbkf_oficial.index.to_period("Q").asfreq("M", "end").to_timestamp()
    fbkf = (100 * np.log(fbkf_oficial).diff()).rename("Investimento")

    linhas = []
    for base, bp in BASES.items():
        for pasta, slug in CONVERSOES.items():
            embi = (embi_para_trimestral(diaria_embi, slug) / 100.0).rename("EMBI")
            erros = {(pn, lam): [] for pn in ("11var", "13var") for lam in LAMBDAS}
            for alvo in ALVOS:
                antes = alvo - pd.offsets.QuarterBegin(1, startingMonth=3)
                ate_t = painel_ate(bp, pasta, alvo)
                ate_t1 = painel_ate(bp, pasta, antes)
                assert ate_t1.index[-1] == antes and ate_t.index[-1] == alvo
                for pn in ("11var", "13var"):
                    if pn == "11var":
                        tr, vt = ate_t1.dropna(), ate_t
                        nomes = list(tr.columns)
                    else:
                        tr = ate_t1.join(embi, how="inner").join(fbkf, how="inner")[ORDEM_13].dropna()
                        vt = ate_t.join(embi, how="inner").join(fbkf, how="inner")[ORDEM_13]
                        nomes = ORDEM_13
                    y = tr.values.astype(float)
                    medias, ultimo = regimes(y)
                    alvo_pib = float(vt.loc[alvo, "PIB"]) - ultimo[nomes.index("PIB")]
                    for lam in LAMBDAS:
                        erros[(pn, lam)].append(erro_um_passo(y - medias, alvo_pib, lam))
            for (pn, lam), e in erros.items():
                e = np.array(e)
                linhas.append(dict(base=base, painel=pn, conversao=slug, lam=lam, n=len(e),
                                   variancia=e.var(ddof=1), rmse=np.sqrt(np.mean(e ** 2)), vies=e.mean()))
            print(f"{base} {slug} pronto", flush=True)

    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(OUT, "calibracao_pseudo_tempo_real.csv"), index=False)

    texto = ["Calibracao em pseudo-tempo real (R3). Minimos por base, painel e conversao:"]
    for (base, pn, conv), g in tab.groupby(["base", "painel", "conversao"], sort=False):
        lv, lr = g.loc[g.variancia.idxmin(), "lam"], g.loc[g.rmse.idxmin(), "lam"]
        v005 = float(g.loc[g.lam == 0.05, "variancia"].iloc[0])
        texto.append(f"  {base:9s} {pn:5s} {conv:21s} min variancia em {lv:<5} | min RMSE em {lr:<5} | "
                     f"variancia no minimo {100 * (1 - g.variancia.min() / v005):.1f}% menor que em 0,05")
    principal = tab[(tab.base == "corrigido") & (tab.painel == "11var")]
    mins = [float(g.loc[g.variancia.idxmin(), "lam"]) for _, g in principal.groupby("conversao")]
    if all(m >= 0.15 for m in mins):
        leitura = "corrobora lambda acima de 0,05"
    elif all(m <= 0.075 for m in mins):
        leitura = "favorece 0,05"
    else:
        leitura = "inconclusivo"
    texto.append(f"Leitura pela regra R3 (corrigido, 11 variaveis, variancia; minimos {mins}): {leitura}")
    with open(os.path.join(OUT, "resumo_R3.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texto) + "\n")
    print("\n".join(texto))


if __name__ == "__main__":
    main()
