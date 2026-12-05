"""
Extensao de comparar_ciclos_br_eua.py: a correlacao contemporanea cheia
(+0,07/+0,14) e fraca, mas pode estar escondendo sincronizacao que so
aparece em certos periodos (ex.: crises globais). Aqui calcula-se a
correlacao em janela movel (8 e 12 trimestres) ao longo do tempo, para ver
se isso e verdade.

Reusa a mesma extracao de hiatos (BN_cycle, sem identificacao de choque) --
nao altera nem sobrescreve nada de comparar_ciclos_br_eua.py. Saidas novas
em Plots/BR_EUA/ (arquivos com nome 'rolling').

Uso:  python comparar_ciclos_br_eua_rolling.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAD_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "TraduçãoPy"))
for _d in (_TRAD_DIR, os.path.join(_TRAD_DIR, "_func")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from GenerateBasicResults_BR import GenerateBasicResults_BR  # noqa: E402
from comparar_ciclos_br_eua import JANELA, decimal_para_trimestre  # noqa: E402

OUT = "Plots/BR_EUA"
JANELAS_MOVEIS = [8, 12]
CRISES = [("2008-07-01", "2009-07-01", "2008-09"), ("2020-01-01", "2020-10-01", "COVID")]


def main():
    os.makedirs(OUT, exist_ok=True)

    _cwd = os.getcwd()
    os.chdir(_TRAD_DIR)
    try:
        r_eua = GenerateBasicResults("0", "0")
    finally:
        os.chdir(_cwd)
    hiato_eua = pd.Series(r_eua["BN_cycle"][:, 0], index=decimal_para_trimestre(r_eua["dates"]), name="hiato_eua")
    hiato_eua = hiato_eua[~hiato_eua.index.duplicated()]

    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        r_br = GenerateBasicResults_BR(conv, run_identification=False, seasonal_adjusted=True)
        hiato_br = pd.Series(r_br["BN_cycle"][:, 0], index=decimal_para_trimestre(r_br["dates"]), name="hiato_br")
        hiato_br = hiato_br[~hiato_br.index.duplicated()]

        df = pd.concat([hiato_br, hiato_eua], axis=1).dropna()
        df = df.loc[(df.index >= pd.Period(JANELA[0], freq="Q")) & (df.index <= pd.Period(JANELA[1], freq="Q"))]
        datas = df.index.to_timestamp()

        fig, ax = plt.subplots(figsize=(12, 5))
        for jan, cor in zip(JANELAS_MOVEIS, ["tab:blue", "tab:orange"]):
            roll = df["hiato_br"].rolling(jan).corr(df["hiato_eua"])
            ax.plot(datas, roll.values, label=f"janela de {jan} trimestres ({jan // 4} anos)", color=cor)
        for ini, fim, rot in CRISES:
            ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fim), color="gray", alpha=0.15)
            ax.text(pd.Timestamp(ini), 0.95, rot, fontsize=8, alpha=0.7, transform=ax.get_xaxis_transform())
        ax.axhline(0, color="k", lw=0.8)
        ax.axhline(df["hiato_br"].corr(df["hiato_eua"]), color="k", lw=0.8, ls=":",
                   label=f"correlação da amostra inteira ({df['hiato_br'].corr(df['hiato_eua']):+.2f})")
        ax.set_ylim(-1, 1)
        ax.legend(fontsize=8)
        ax.set_title(f"Correlação em janela móvel, hiato BR x EUA -- {conv.replace('_', ' ')}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/rolling_corr_{conv}.png")
        plt.close(fig)

        print(f"\n--- {conv} ---")
        for jan in JANELAS_MOVEIS:
            roll = df["hiato_br"].rolling(jan).corr(df["hiato_eua"]).dropna()
            print(f"  janela {jan} tri: min={roll.min():+.2f} ({roll.idxmin()}), "
                  f"max={roll.max():+.2f} ({roll.idxmax()}), média={roll.mean():+.2f}")
            for ini, fim, rot in CRISES:
                sub = roll.loc[(roll.index.to_timestamp() >= pd.Timestamp(ini)) & (roll.index.to_timestamp() <= pd.Timestamp(fim))]
                if len(sub):
                    print(f"    em {rot}: média da janela móvel = {sub.mean():+.2f}")

    print(f"\nPlots gravados em {OUT}/")


if __name__ == "__main__":
    main()
