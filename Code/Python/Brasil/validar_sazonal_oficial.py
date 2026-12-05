"""
Valida o ajuste sazonal caseiro (build_panel_sa.py, STL pos-agregacao) contra
as series oficiais ja dessazonalizadas pelo IBGE, via Ipeadata:
  PIB:                  SCN104_PIBPMAS104  (contraparte de SCN104_PIBPM104, usada no painel bruto)
  Producao Industrial:  PIMPFN12_QIIGSNNAS12 (contraparte de PIMPFN12_QIIGNN12)
Ambas conferidas no catalogo de metadados do Ipeadata (mesmo nome do par bruto
usado em build_panel.py, com "dessazonalizado" adicionado, status ativa).

Nao altera nenhum arquivo existente (paineis, plots ou scripts). Grava cache
em pib_dessaz_oficial.csv / producao_industrial_dessaz_oficial.csv e plots
novos em Plots/SA_oficial/.

Uso:  python validar_sazonal_oficial.py
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

import build_panel as bp
from build_panel_sa import r2_trimestre

CODIGOS = {
    "PIB": "SCN104_PIBPMAS104",
    "Producao_Industrial": "PIMPFN12_QIIGSNNAS12",
}
PLOTS_DIR = os.path.join(bp.OUT_DIR, "Plots", "SA_oficial")


def baixar(nome, codigo):
    cache = os.path.join(bp.OUT_DIR, f"{nome.lower()}_dessaz_oficial.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["data"]).set_index("data")["valor"]
    url = f"http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{codigo}')"
    v = json.loads(requests.get(url, timeout=120).text)["value"]
    s = pd.Series({pd.Timestamp(x["VALDATA"][:10]): x["VALVALOR"] for x in v}).dropna().sort_index()
    s.rename("valor").rename_axis("data").to_csv(cache)
    return s


def mensal_para_trimestral(mensal, conversao):
    """Mesma logica de conversao mensal -> trimestral usada no resto do painel
    (ver build_panel_embi.py, para_trimestral)."""
    if conversao == "médias trimestrais":
        fim_tri = mensal.index.to_period("Q").asfreq("M", "end").to_timestamp()
        g = mensal.groupby(fim_tri)
        return g.mean()[g.size() == 3]
    return mensal[mensal.index.month.isin([3, 6, 9, 12])]


def crescimento(nivel):
    return 100 * np.log(nivel).diff()


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    pib_oficial_nivel = baixar("PIB", CODIGOS["PIB"])
    # Ipeadata rotula o trimestre pelo 1o mes (jan/abr/jul/out); o painel usa o
    # ultimo mes (mar/jun/set/dez, ver mensal_para_trimestral) -- realinha para comparar.
    pib_oficial_nivel.index = pib_oficial_nivel.index.to_period("Q").asfreq("M", "end").to_timestamp()
    pim_oficial_nivel = baixar("Producao_Industrial", CODIGOS["Producao_Industrial"])
    print(f"PIB oficial dessaz.: {pib_oficial_nivel.index.min().date()} .. {pib_oficial_nivel.index.max().date()} "
          f"({len(pib_oficial_nivel)} obs, trimestral)")
    print(f"Producao Industrial oficial dessaz.: {pim_oficial_nivel.index.min().date()} .. "
          f"{pim_oficial_nivel.index.max().date()} ({len(pim_oficial_nivel)} obs, mensal)")

    pib_oficial_cresc = crescimento(pib_oficial_nivel)
    pib_oficial_cresc = pib_oficial_cresc.loc[pib_oficial_cresc.index >= bp.DATA_INICIO]
    print(f"\nR2 de dummies de trimestre nas series OFICIAIS (devem ficar perto de 0, ja sao dessazonalizadas):")
    print(f"  PIB oficial: {r2_trimestre(pib_oficial_cresc):.3f}")

    resumo = []
    for conv in bp.PASTAS:
        slug = conv.replace(" ", "_").replace("é", "e").replace("ú", "u")
        nosso_sa = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}_sa.csv"),
                                parse_dates=["data"]).set_index("data")
        nosso_bruto = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}.csv"),
                                   parse_dates=["data"]).set_index("data")

        pim_oficial_tri_nivel = mensal_para_trimestral(pim_oficial_nivel, conv)
        pim_oficial_cresc = crescimento(pim_oficial_tri_nivel)
        pim_oficial_cresc = pim_oficial_cresc.loc[pim_oficial_cresc.index >= bp.DATA_INICIO]
        print(f"  Producao Industrial oficial ({conv}): {r2_trimestre(pim_oficial_cresc):.3f}")

        for nome, serie_oficial in [("PIB", pib_oficial_cresc), ("Producao_Industrial", pim_oficial_cresc)]:
            comum = nosso_sa.index.intersection(serie_oficial.dropna().index)
            corr_stl = np.corrcoef(nosso_sa.loc[comum, nome], serie_oficial.loc[comum])[0, 1]
            corr_bruto = np.corrcoef(nosso_bruto.loc[comum, nome], serie_oficial.loc[comum])[0, 1]
            resumo.append((conv, nome, corr_stl, corr_bruto, len(comum)))

            fig, ax = plt.subplots(figsize=(11, 4.5))
            ax.plot(nosso_bruto.index, nosso_bruto[nome], color="0.7", lw=1, label="bruto (sem ajuste)")
            ax.plot(nosso_sa.index, nosso_sa[nome], color="tab:red", label="nosso ajuste (STL)")
            ax.plot(serie_oficial.index, serie_oficial.values, color="tab:blue", ls="--",
                     label="oficial dessazonalizada (IBGE, via Ipeadata)")
            ax.axhline(0, color="k", lw=0.8)
            ax.legend(fontsize=8)
            ax.set_title(f"{nome} ({conv}): nosso ajuste vs. oficial IBGE")
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, f"{slug}_{nome}_vs_oficial.png"))
            plt.close(fig)

    print(f"\n{'conversao':22s} {'variavel':20s} {'corr(oficial,STL)':>18s} {'corr(oficial,bruto)':>20s} {'n':>4s}")
    for conv, nome, c_stl, c_bruto, n in resumo:
        print(f"{conv:22s} {nome:20s} {c_stl:+18.2f} {c_bruto:+20.2f} {n:4d}")

    print(f"\nPlots gravados em {PLOTS_DIR}")


if __name__ == "__main__":
    main()
