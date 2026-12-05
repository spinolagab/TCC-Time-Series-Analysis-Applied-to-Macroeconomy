"""
Issue #2: acrescenta a Formacao Bruta de Capital Fixo (FBKF) ao painel, para
devolver a restricao de sinal de Investimento (Investimento/PIB >= 1, usada
so pela FRS_Sign_Narrative -- ver br_ancora.rodar(investment_idx=...)).

Diferente das outras variaveis ajustadas por STL, a FBKF tem contraparte
OFICIALMENTE dessazonalizada no Ipeadata (mesmo padrao de nome do PIB), entao
usamos ela diretamente -- sem o ajuste caseiro e sem a ressalva de "preliminar"
que vale para as demais.

Codigos conferidos no catalogo do Ipeadata:
  bruta:    SCN104_FBKFI104    (PIB - FBKF - indice real encadeado, media 1995=100)
  oficial dessazonalizada: SCN104_PIBFBKFAS104
Trimestral nativa (como PIB e Consumo) -- mesmo realinhamento de rotulo de
trimestre (Ipeadata usa o 1o mes, o painel usa o ultimo).

Gera dois paineis novos, SEM alterar nenhum existente:
  painel_core_12var_<conv>_comFBKF_sa.csv   (eq. ao 11var + FBKF, ancora Credito)
  painel_core_13var_<conv>_comFBKF_sa.csv   (eq. ao 12var EMBI + FBKF, ancora EMBI ou Credito)
FBKF entra logo depois de Cap_Utilizacao (mesma logica de posicionamento do
EMBI: variaveis reais/lentas primeiro, financeiras rapidas depois -- o
Investimento fica entre as reais, como no artigo original).

Uso:  python build_panel_fbkf.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
import requests

import build_panel as bp
from build_panel_sa import r2_trimestre

COD_BRUTA = "SCN104_FBKFI104"
COD_OFICIAL = "SCN104_PIBFBKFAS104"

ORDEM_12 = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "Investimento",
            "Selic", "M1", "M2", "Credito", "Ibovespa", "Volatilidade_VIX"]
ORDEM_13 = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "Investimento",
            "EMBI", "Selic", "M1", "M2", "Credito", "Ibovespa", "Volatilidade_VIX"]


def baixar(codigo, tentativas=5):
    url = f"http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{codigo}')"
    for i in range(tentativas):
        try:
            v = json.loads(requests.get(url, timeout=180).text)["value"]
            return pd.Series({pd.Timestamp(x["VALDATA"][:10]): x["VALVALOR"] for x in v}).dropna().sort_index()
        except (requests.exceptions.RequestException, json.JSONDecodeError, KeyError) as e:
            if i == tentativas - 1:
                raise
            print(f"  (tentativa {i + 1} falhou para {codigo}: {e!r}; tentando de novo em {5 * (i + 1)}s)")
            time.sleep(5 * (i + 1))


def main():
    bruta = baixar(COD_BRUTA)
    oficial = baixar(COD_OFICIAL)
    # realinha o rotulo do trimestre (Ipeadata: 1o mes -> painel: ultimo mes, igual ao PIB/Consumo)
    bruta.index = bruta.index.to_period("Q").asfreq("M", "end").to_timestamp()
    oficial.index = oficial.index.to_period("Q").asfreq("M", "end").to_timestamp()

    cresc_bruta = (100 * np.log(bruta).diff()).loc[lambda s: s.index >= bp.DATA_INICIO]
    cresc_oficial = (100 * np.log(oficial).diff()).loc[lambda s: s.index >= bp.DATA_INICIO]
    print(f"FBKF bruta: {bruta.index.min().date()} .. {bruta.index.max().date()} "
          f"(R2 dummies trimestre = {r2_trimestre(cresc_bruta):.3f})")
    print(f"FBKF oficial dessaz.: {oficial.index.min().date()} .. {oficial.index.max().date()} "
          f"(R2 dummies trimestre = {r2_trimestre(cresc_oficial):.3f})")
    print("-> usando a serie OFICIAL dessazonalizada diretamente como coluna 'Investimento' do painel.\n")

    for conv in bp.PASTAS:
        slug = conv.replace(" ", "_").replace("é", "e").replace("ú", "u")

        core = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}_sa.csv"),
                            parse_dates=["data"]).set_index("data")
        df12 = core.join(cresc_oficial.rename("Investimento"), how="inner")[ORDEM_12]
        df12.to_csv(os.path.join(bp.OUT_DIR, f"painel_core_12var_{slug}_comFBKF_sa.csv"))
        print(f"[{conv}] painel_core_12var_{slug}_comFBKF_sa.csv: "
              f"{df12.index.min().date()} .. {df12.index.max().date()} ({len(df12)} trimestres; "
              f"painel sem FBKF tinha {len(core)})")

        embi12 = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_12var_{slug}_sa.csv"),
                              parse_dates=["data"]).set_index("data")
        df13 = embi12.join(cresc_oficial.rename("Investimento"), how="inner")[ORDEM_13]
        df13.to_csv(os.path.join(bp.OUT_DIR, f"painel_core_13var_{slug}_comFBKF_sa.csv"))
        print(f"[{conv}] painel_core_13var_{slug}_comFBKF_sa.csv: "
              f"{df13.index.min().date()} .. {df13.index.max().date()} ({len(df13)} trimestres; "
              f"painel EMBI sem FBKF tinha {len(embi12)})")


if __name__ == "__main__":
    main()
