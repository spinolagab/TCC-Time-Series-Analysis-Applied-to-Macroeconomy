"""
Acrescenta os termos de troca do Brasil (Funcex, via Ipeadata) ao painel,
como variavel real de controle -- motivo: o boom de commodities 2002-2011 e
um confundidor plausivel para a identificacao (ver testar_hipotese_
commodities.py), e nao existe equivalente nas 23 variaveis do artigo
original (os EUA nao sao exportador liquido de commodities). Entra como
variavel comum do VAR (informa a estimacao conjunta), SEM restricao de sinal
-- mesma logica ja aplicada a Selic/IPCA: nao ha um sinal teorico inequivoco
para a resposta dos termos de troca a um choque financeiro domestico (so
haveria um prior mais forte, negativo, se o choque fosse necessariamente
global/Lehman-like).

Codigo: FUNCEX12_TTR12 (razao preco de exportacao/importacao, mensal, ativa).
Codigo de transformacao 1 (log-diff): e um indice, nao-estacionario em
nivel, mesma logica do PIB/Consumo/Producao Industrial/FBKF.

Posicao: logo depois de Cap_Utilizacao (bloco de variaveis reais/lentas,
antes do bloco financeiro -- mesma logica de ordenacao do EMBI/Investimento).

Gera dois paineis novos, SEM alterar nenhum existente:
  painel_core_12var_<conv>_comTT_sa.csv   (11var + TT, ancora Credito)
  painel_core_13var_<conv>_comTT_sa.csv   (12var EMBI + TT, ancora EMBI ou Credito)

Uso:  python build_panel_tt.py
"""
import json
import os

import numpy as np
import pandas as pd
import requests

import build_panel as bp

COD_TT = "FUNCEX12_TTR12"

ORDEM_12 = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "Termos_de_Troca",
            "Selic", "M1", "M2", "Credito", "Ibovespa", "Volatilidade_VIX"]
ORDEM_13 = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "Termos_de_Troca",
            "EMBI", "Selic", "M1", "M2", "Credito", "Ibovespa", "Volatilidade_VIX"]


def baixar(codigo, tentativas=5):
    url = f"http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{codigo}')"
    import time
    for i in range(tentativas):
        try:
            v = json.loads(requests.get(url, timeout=120).text)["value"]
            return pd.Series({pd.Timestamp(x["VALDATA"][:10]): x["VALVALOR"] for x in v}).dropna().sort_index()
        except (requests.exceptions.RequestException, json.JSONDecodeError, KeyError) as e:
            if i == tentativas - 1:
                raise
            print(f"  (tentativa {i + 1} falhou: {e!r})")
            time.sleep(5 * (i + 1))


def mensal_para_trimestral(mensal, conversao):
    if conversao == "médias trimestrais":
        fim_tri = mensal.index.to_period("Q").asfreq("M", "end").to_timestamp()
        g = mensal.groupby(fim_tri)
        return g.mean()[g.size() == 3]
    return mensal[mensal.index.month.isin([3, 6, 9, 12])]


def main():
    tt_mensal = baixar(COD_TT)
    print(f"Termos de troca: {tt_mensal.index.min().date()} .. {tt_mensal.index.max().date()} ({len(tt_mensal)} obs)")

    for conv in bp.PASTAS:
        slug = conv.replace(" ", "_").replace("é", "e").replace("ú", "u")
        tt_tri = mensal_para_trimestral(tt_mensal, conv)
        tt_cresc = (100 * np.log(tt_tri).diff()).rename("Termos_de_Troca")

        core = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}_sa.csv"),
                            parse_dates=["data"]).set_index("data")
        df12 = core.join(tt_cresc, how="inner")[ORDEM_12]
        df12.to_csv(os.path.join(bp.OUT_DIR, f"painel_core_12var_{slug}_comTT_sa.csv"))
        print(f"[{conv}] painel_core_12var_{slug}_comTT_sa.csv: "
              f"{df12.index.min().date()} .. {df12.index.max().date()} ({len(df12)} trimestres; sem TT tinha {len(core)})")

        embi12 = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_12var_{slug}_sa.csv"),
                              parse_dates=["data"]).set_index("data")
        df13 = embi12.join(tt_cresc, how="inner")[ORDEM_13]
        df13.to_csv(os.path.join(bp.OUT_DIR, f"painel_core_13var_{slug}_comTT_sa.csv"))
        print(f"[{conv}] painel_core_13var_{slug}_comTT_sa.csv: "
              f"{df13.index.min().date()} .. {df13.index.max().date()} ({len(df13)} trimestres; sem TT tinha {len(embi12)})")


if __name__ == "__main__":
    main()
