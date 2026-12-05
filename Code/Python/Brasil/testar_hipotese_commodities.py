"""
Testa se o boom de commodities (meados de 2002 a 2011) e um confundidor
plausivel para achados ja registrados -- em especial a queda quase
monotonica do EMBI em 2003-2008 (ver memoria do projeto, 01/10). Nao estava
em nenhuma das 23 variaveis do artigo original (os EUA nao sao exportador
liquido de commodities); nunca foi testado para o Brasil.

Serie escolhida: termos de troca do Brasil (Funcex, via Ipeadata,
FUNCEX12_TTR12 -- razao entre precos de exportacao e de importacao,
mensal, ativa). E uma medida mais direta do canal (quanto o Brasil GANHA
pelo que exporta) do que um indice generico de commodities internacional.

So analise -- NAO decide se a serie entra no painel como variavel nova.
Nao altera nenhum arquivo existente; saidas novas em Plots/Commodities/.

Uso:  python testar_hipotese_commodities.py
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

import build_panel as bp

COD_TT = "FUNCEX12_TTR12"
OUT = "Plots/Commodities"
JANELAS = {
    "amostra completa": (bp.DATA_INICIO, None),
    "2003-2008 (queda do EMBI)": ("2003-01-01", "2008-12-31"),
    "2003-2011 (boom inteiro)": ("2003-01-01", "2011-12-31"),
}


def baixar(codigo, tentativas=5):
    url = f"http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{codigo}')"
    for i in range(tentativas):
        try:
            v = json.loads(requests.get(url, timeout=120).text)["value"]
            return pd.Series({pd.Timestamp(x["VALDATA"][:10]): x["VALVALOR"] for x in v}).dropna().sort_index()
        except (requests.exceptions.RequestException, json.JSONDecodeError, KeyError) as e:
            if i == tentativas - 1:
                raise
            print(f"  (tentativa {i + 1} falhou: {e!r})")


def mensal_para_trimestral(mensal, conversao):
    if conversao == "médias trimestrais":
        fim_tri = mensal.index.to_period("Q").asfreq("M", "end").to_timestamp()
        g = mensal.groupby(fim_tri)
        return g.mean()[g.size() == 3]
    return mensal[mensal.index.month.isin([3, 6, 9, 12])]


def main():
    os.makedirs(OUT, exist_ok=True)

    tt_mensal = baixar(COD_TT)
    print(f"Termos de troca (Funcex): {tt_mensal.index.min().date()} .. {tt_mensal.index.max().date()} "
          f"({len(tt_mensal)} obs mensais)")

    resumo = []
    for conv in bp.PASTAS:
        slug = conv.replace(" ", "_").replace("é", "e").replace("ú", "u")
        painel = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_12var_{slug}_sa.csv"),
                              parse_dates=["data"]).set_index("data")

        tt_tri = mensal_para_trimestral(tt_mensal, conv)
        tt_cresc = 100 * np.log(tt_tri).diff()

        comum = painel.index.intersection(tt_tri.dropna().index)
        df = pd.DataFrame({
            "EMBI": painel.loc[comum, "EMBI"],
            "Credito": painel.loc[comum, "Credito"],
            "Ibovespa": painel.loc[comum, "Ibovespa"],
            "PIB": painel.loc[comum, "PIB"],
            "TT_nivel": tt_tri.loc[comum],
            "TT_cresc": tt_cresc.loc[comum],
        }).dropna()

        for rot, (ini, fim) in JANELAS.items():
            sub = df.loc[ini:fim] if fim else df.loc[ini:]
            if len(sub) < 4:
                continue
            resumo.append((
                conv, rot, len(sub),
                np.corrcoef(sub["TT_nivel"], sub["EMBI"])[0, 1],
                np.corrcoef(sub["TT_cresc"], sub["Credito"])[0, 1],
                np.corrcoef(sub["TT_cresc"], sub["Ibovespa"])[0, 1],
                np.corrcoef(sub["TT_cresc"], sub["PIB"])[0, 1],
            ))

        if slug == "medias_trimestrais":
            fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
            ax = axes[0]
            ax.plot(df.index, df["TT_nivel"], color="tab:brown", label="Termos de troca (Funcex, nível)")
            ax.set_ylabel("Termos de troca", color="tab:brown")
            ax2 = ax.twinx()
            ax2.plot(df.index, df["EMBI"], color="tab:blue", label="EMBI (nível, p.p.)")
            ax2.set_ylabel("EMBI (p.p.)", color="tab:blue")
            ax.axvspan(pd.Timestamp("2002-06-01"), pd.Timestamp("2011-12-31"), color="gray", alpha=0.12)
            ax.set_title("Termos de troca vs. EMBI (área sombreada: boom de commodities 2002-2011)")

            ax = axes[1]
            ax.plot(df.index, df["TT_cresc"], color="tab:brown", label="Termos de troca (cresc. %)")
            ax.plot(df.index, df["Credito"], color="tab:red", label="Crédito (cresc. %)", alpha=0.7)
            ax.plot(df.index, df["Ibovespa"], color="tab:green", label="Ibovespa (cresc. %)", alpha=0.5)
            ax.axhline(0, color="k", lw=0.8)
            ax.axvspan(pd.Timestamp("2002-06-01"), pd.Timestamp("2011-12-31"), color="gray", alpha=0.12)
            ax.legend(fontsize=8)
            ax.set_title("Crescimento: termos de troca vs. Crédito e Ibovespa")
            fig.tight_layout()
            fig.savefig(f"{OUT}/termos_de_troca_vs_series.png")
            plt.close(fig)

    print(f"\n{'conversao':20s} {'janela':28s} {'n':>3s} {'corr(TT,EMBI)':>14s} {'corr(ΔTT,ΔCred)':>16s} {'corr(ΔTT,ΔIbov)':>16s} {'corr(ΔTT,ΔPIB)':>15s}")
    for conv, rot, n, c1, c2, c3, c4 in resumo:
        print(f"{conv:20s} {rot:28s} {n:3d} {c1:+14.2f} {c2:+16.2f} {c3:+16.2f} {c4:+15.2f}")

    print(f"\nPlots gravados em {OUT}/")


if __name__ == "__main__":
    main()
