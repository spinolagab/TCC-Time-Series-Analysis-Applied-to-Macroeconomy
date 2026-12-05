"""
Issue #1 (extensao de validar_sazonal_oficial.py): Consumo e Utilizacao da
Capacidade TEM contraparte oficialmente dessazonalizada no catalogo do
Ipeadata; IPCA, M1, M2 e Credito foram pesquisados la (termos "dessazonalizado"
e "sazonal" combinados com o nome/conceito de cada serie, nas 3606 series do
catalogo completo) e NAO foram encontrados -- resultado negativo documentado,
nao falha de busca. Plausivel: o IBGE nao publica IPCA oficialmente
dessazonalizado (e indice de precos, nao volume real, dessazonalizar nao e
pratica padrao); M1/M2/saldo de credito tampouco tem versao oficial
dessazonalizada disponivel nessas fontes.

Codigos conferidos no catalogo (bruto -> oficial dessazonalizado, mesmo nome
+ "dessazonalizado", ambos ativos):
  Consumo:        SCN104_CFPPI104 -> SCN104_PIBCPPAS104  (codigo 1, trimestral nativo)
  Cap_Utilizacao: CNI12_NUCAP12   -> CNI12_NUCAPD12        (codigo 0, nivel/indice, mensal)

Mesma disciplina de preservacao do resto do projeto: nada existente e
alterado; cache e plots novos, na mesma pasta Plots/SA_oficial/ ja criada por
validar_sazonal_oficial.py, com nomes de arquivo novos.

Uso:  python validar_sazonal_oficial_extra.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build_panel as bp
from build_panel_sa import r2_trimestre
from validar_sazonal_oficial import PLOTS_DIR, baixar, crescimento, mensal_para_trimestral

NAO_ENCONTRADAS = ["IPCA", "M1", "M2", "Credito"]


def _plotar(nome, conv, slug, bruto, sa, oficial, tipo):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(bruto.index, bruto[nome], color="0.7", lw=1, label="bruto (sem ajuste)")
    ax.plot(sa.index, sa[nome], color="tab:red", label="nosso ajuste (STL)")
    ax.plot(oficial.index, oficial.values, color="tab:blue", ls="--",
             label="oficial dessazonalizada (IBGE/CNI, via Ipeadata)")
    if tipo == "cresc":
        ax.axhline(0, color="k", lw=0.8)
    ax.legend(fontsize=8)
    ax.set_title(f"{nome} ({conv}): nosso ajuste vs. oficial")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, f"{slug}_{nome}_vs_oficial.png"))
    plt.close(fig)


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # --- Consumo: trimestral nativo (mesmo rotulo de trimestre que o PIB: Ipeadata usa
    # o 1o mes, o painel usa o ultimo -- realinha, igual ja feito para o PIB) ---
    consumo_oficial = baixar("Consumo", "SCN104_PIBCPPAS104")
    consumo_oficial.index = consumo_oficial.index.to_period("Q").asfreq("M", "end").to_timestamp()
    consumo_oficial_cresc = crescimento(consumo_oficial)
    consumo_oficial_cresc = consumo_oficial_cresc.loc[consumo_oficial_cresc.index >= bp.DATA_INICIO]
    print(f"Consumo oficial dessaz.: {consumo_oficial.index.min().date()} .. {consumo_oficial.index.max().date()}")
    print(f"  R2 de dummies de trimestre (deve ser ~0): {r2_trimestre(consumo_oficial_cresc):.3f}")

    # --- Cap_Utilizacao: mensal, nivel/indice (sem log-diff, como entra no painel) ---
    capu_oficial_mensal = baixar("Cap_Utilizacao", "CNI12_NUCAPD12")
    print(f"Cap_Utilizacao oficial dessaz.: {capu_oficial_mensal.index.min().date()} .. "
          f"{capu_oficial_mensal.index.max().date()} (mensal)")

    resumo = []
    for conv in bp.PASTAS:
        slug = conv.replace(" ", "_").replace("é", "e").replace("ú", "u")
        nosso_sa = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}_sa.csv"),
                                parse_dates=["data"]).set_index("data")
        nosso_bruto = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}.csv"),
                                   parse_dates=["data"]).set_index("data")

        comum = nosso_sa.index.intersection(consumo_oficial_cresc.dropna().index)
        c_stl = np.corrcoef(nosso_sa.loc[comum, "Consumo"], consumo_oficial_cresc.loc[comum])[0, 1]
        c_bruto = np.corrcoef(nosso_bruto.loc[comum, "Consumo"], consumo_oficial_cresc.loc[comum])[0, 1]
        resumo.append((conv, "Consumo", c_stl, c_bruto, len(comum)))
        _plotar("Consumo", conv, slug, nosso_bruto, nosso_sa, consumo_oficial_cresc, "cresc")

        capu_oficial_tri = mensal_para_trimestral(capu_oficial_mensal, conv)
        capu_oficial_tri = capu_oficial_tri.loc[capu_oficial_tri.index >= bp.DATA_INICIO]
        comum2 = nosso_sa.index.intersection(capu_oficial_tri.dropna().index)
        c_stl2 = np.corrcoef(nosso_sa.loc[comum2, "Cap_Utilizacao"], capu_oficial_tri.loc[comum2])[0, 1]
        c_bruto2 = np.corrcoef(nosso_bruto.loc[comum2, "Cap_Utilizacao"], capu_oficial_tri.loc[comum2])[0, 1]
        resumo.append((conv, "Cap_Utilizacao", c_stl2, c_bruto2, len(comum2)))
        _plotar("Cap_Utilizacao", conv, slug, nosso_bruto, nosso_sa, capu_oficial_tri, "nivel")

    print(f"\n{'conversao':22s} {'variavel':16s} {'corr(oficial,STL)':>18s} {'corr(oficial,bruto)':>20s} {'n':>4s}")
    for conv, nome, c1, c2, n in resumo:
        print(f"{conv:22s} {nome:16s} {c1:+18.2f} {c2:+20.2f} {n:4d}")

    print(f"\nNAO encontrada contraparte oficialmente dessazonalizada no catalogo do Ipeadata "
          f"(pesquisado 'dessazonalizado'/'sazonal' + nome/conceito da serie, 3606 series no catalogo) para: "
          f"{', '.join(NAO_ENCONTRADAS)}.")
    print(f"Plots gravados em {PLOTS_DIR}")


if __name__ == "__main__":
    main()
