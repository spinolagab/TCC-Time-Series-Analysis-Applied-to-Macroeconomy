"""
Acrescenta o EMBI+ Risco-Brasil ao painel nucleo dessazonalizado, gerando
painel_core_12var_<conversao>_sa.csv. Nao altera nenhum arquivo existente.

Fonte: Ipeadata JPM366_EMBI366 (JP Morgan), diaria, spread soberano em pontos-base,
1994-04 a 2024-07. A serie esta marcada como INATIVA no Ipeadata: "Serie
interrompida por descontinuidade de fornecimento de dados" -- os dados
historicos continuam disponiveis, mas nao ha mais atualizacao. Por isso a
amostra do painel de 12 variaveis termina no ultimo trimestre completo
(2024T2).

Conversao trimestral IGUAL a das demais series diarias do painel (scripts em
Code/R): 1) ultimo valor de cada mes; 2) "medias_trimestrais" = media dos 3
meses do trimestre (so trimestres com 3 meses); "ultimo_mes_trimestre" =
valor do ultimo mes do trimestre. Unidade: pontos percentuais (bp / 100), nivel
(codigo de transformacao 0, como o EBP do artigo original).

Posicao do EMBI no painel: logo depois de Cap_Utilizacao e antes de Selic, M1,
M2, Credito, Ibovespa e VIX. Segue a ordem do artigo original, onde o EBP
(16a de 23) vem depois das variaveis reais/de precos lentas e antes das
variaveis financeiras rapidas (Fed Funds, M1, M2, Credito, S&P500, VIX), o que
importa para a identificacao por Cholesky.
"""
import json
import os

import numpy as np
import pandas as pd
import requests

import build_panel as bp

COD = "JPM366_EMBI366"
CACHE = os.path.join(bp.OUT_DIR, "embi_diario.csv")
ORDEM = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "EMBI",
         "Selic", "M1", "M2", "Credito", "Ibovespa", "Volatilidade_VIX"]


def baixar_diaria():
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE, parse_dates=["data"]).set_index("data")["embi_bp"]
    url = f"http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{COD}')"
    v = json.loads(requests.get(url, timeout=120).text)["value"]
    s = pd.Series({pd.Timestamp(x["VALDATA"][:10]): x["VALVALOR"] for x in v}).dropna().sort_index()
    s.rename("embi_bp").rename_axis("data").to_csv(CACHE)
    return s


def para_trimestral(diaria, conversao):
    mensal = diaria.groupby(diaria.index.to_period("M")).last()
    mensal.index = mensal.index.to_timestamp()
    if conversao == "medias_trimestrais":
        fim_tri = mensal.index.to_period("Q").asfreq("M", "end").to_timestamp()
        g = mensal.groupby(fim_tri)
        return g.mean()[g.size() == 3]
    return mensal[mensal.index.month.isin([3, 6, 9, 12])]


def main():
    diaria = baixar_diaria()
    print(f"EMBI+ diario: {diaria.index.min().date()} .. {diaria.index.max().date()} ({len(diaria)} obs)")

    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        core = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{conv}_sa{bp.SUFIXO}.csv"),
                           parse_dates=["data"]).set_index("data")
        embi = (para_trimestral(diaria, conv) / 100.0).rename("EMBI")
        df = core.join(embi, how="inner")[ORDEM]
        df.to_csv(os.path.join(bp.OUT_DIR, f"painel_core_12var_{conv}_sa{bp.SUFIXO}.csv"))

        q = df.index.quarter
        m = df["EMBI"].groupby(q).transform("mean")
        r2 = 1 - ((df["EMBI"] - m) ** 2).sum() / ((df["EMBI"] - df["EMBI"].mean()) ** 2).sum()
        print(f"\n[{conv}] painel_core_12var_{conv}_sa.csv: {df.index.min().date()} .. {df.index.max().date()}"
              f" ({len(df)} trimestres; o painel de 11 variaveis tem {len(core)})")
        print(f"  EMBI (p.p.): 2008T2={df.loc['2008-06-01','EMBI']:.2f} 2008T3={df.loc['2008-09-01','EMBI']:.2f} "
              f"2008T4={df.loc['2008-12-01','EMBI']:.2f} | 2019T4={df.loc['2019-12-01','EMBI']:.2f} "
              f"2020T1={df.loc['2020-03-01','EMBI']:.2f} 2020T2={df.loc['2020-06-01','EMBI']:.2f}")
        print(f"  R2 de dummies de trimestre do EMBI: {r2:.3f} (sem sazonalidade, nao precisa de ajuste)")


if __name__ == "__main__":
    main()
