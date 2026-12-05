"""
Issue #6 -- correlacao entre o hiato do produto brasileiro e o americano
(objetivo 2 do trabalho). Implementa o script que a V1 do Henrique descreveu
(comparar_ciclos_br_eua.py), mas obtendo os dois hiatos DIRETO do codigo (nao
exige abrir nenhum zip): BN_cycle e calculado pela decomposicao de
Beveridge-Nelson, que nao depende de identificacao de choque nem de ancora --
roda em ~20s para os EUA e poucos segundos para o Brasil.

IMPORTANTE: isto e PROVISORIO. O painel brasileiro "final" ainda depende da
decisao de ancora (issue #8, nao concluida); aqui usa-se o painel core de 11
variaveis, com ajuste sazonal, sem nenhuma identificacao de choque -- a
mesma base de dados que ja usamos em todos os testes anteriores. Se a
especificacao final mudar (13 variaveis, EMBI, FBKF), os numeros abaixo
precisam ser recalculados, mas a mudanca no hiato do PIB deve ser pequena
(ja vimos em testes anteriores que BN_cycle do PIB muda pouco com/sem
variaveis financeiras extras).

Alinhamento de datas: GenerateBasicResults.py (EUA) rotula o trimestre pelo
1o mes (jan/abr/jul/out); GenerateBasicResults_BR.py (Brasil) rotula pelo
ultimo mes (mar/jun/set/dez) -- ambos sao convertidos para o mesmo trimestre
calendario antes de comparar.

Janela proposta pela V1: 2003T1-2020T1 (fim da amostra americana original).

Saidas: Plots/BR_EUA/hiatos_br_eua_<conv>.png,
Plots/BR_EUA/correlacoes_defasadas_<conv>.png,
Plots/BR_EUA/correlacoes_defasadas_<conv>.csv

Uso:  python comparar_ciclos_br_eua.py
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

OUT = "Plots/BR_EUA"
JANELA = ("2003-01-01", "2020-01-01")
LAGS = range(-4, 5)


def decimal_para_trimestre(dates):
    """1973.0 / 2003.1667 etc. -> pd.Period trimestral (robusto aos dois
    jeitos de rotular o trimestre, 1o mes ou ultimo mes)."""
    anos = np.floor(dates).astype(int)
    mes = np.round((dates - anos) * 12).astype(int) + 1
    mes = np.clip(mes, 1, 12)
    return pd.PeriodIndex([pd.Period(year=a, month=m, freq="Q") for a, m in zip(anos, mes)], freq="Q")


def main():
    os.makedirs(OUT, exist_ok=True)

    print("Rodando a decomposicao de Beveridge-Nelson dos EUA (sem identificacao de choque)...")
    _cwd = os.getcwd()
    os.chdir(_TRAD_DIR)  # GenerateBasicResults.py le o xlsx por caminho relativo
    try:
        r_eua = GenerateBasicResults("0", "0")
    finally:
        os.chdir(_cwd)
    hiato_eua = pd.Series(r_eua["BN_cycle"][:, 0], index=decimal_para_trimestre(r_eua["dates"]), name="hiato_eua")
    hiato_eua = hiato_eua[~hiato_eua.index.duplicated()]

    resumo_geral = []
    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        print(f"\nRodando a decomposicao de Beveridge-Nelson do Brasil ({conv}, sem identificacao)...")
        r_br = GenerateBasicResults_BR(conv, run_identification=False, seasonal_adjusted=True)
        hiato_br = pd.Series(r_br["BN_cycle"][:, 0], index=decimal_para_trimestre(r_br["dates"]), name="hiato_br")
        hiato_br = hiato_br[~hiato_br.index.duplicated()]

        df = pd.concat([hiato_br, hiato_eua], axis=1).dropna()
        df = df.loc[(df.index >= pd.Period(JANELA[0], freq="Q")) & (df.index <= pd.Period(JANELA[1], freq="Q"))]
        print(f"  janela comum: {df.index.min()} .. {df.index.max()} ({len(df)} trimestres)")

        contemp = df["hiato_br"].corr(df["hiato_eua"])
        print(f"  correlacao contemporanea: {contemp:+.3f}")

        linhas = []
        for lag in LAGS:
            # lag positivo: hiato americano observado 'lag' trimestres ANTES do brasileiro
            c = df["hiato_br"].corr(df["hiato_eua"].shift(lag))
            n = int(pd.concat([df["hiato_br"], df["hiato_eua"].shift(lag)], axis=1).dropna().shape[0])
            linhas.append((lag, c, n))
            resumo_geral.append((conv, lag, c, n))

        tab = pd.DataFrame(linhas, columns=["defasagem", "correlacao", "n_obs"])
        tab.to_csv(f"{OUT}/correlacoes_defasadas_{conv}.csv", index=False)

        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(df.index.to_timestamp(), df["hiato_br"], label="hiato do PIB (Brasil)", color="tab:green")
        ax.plot(df.index.to_timestamp(), df["hiato_eua"], label="hiato do PIB (EUA)", color="tab:purple")
        ax.axhline(0, color="k", lw=0.8)
        ax.legend(fontsize=8)
        ax.set_title(f"Hiato do PIB: Brasil x EUA ({conv.replace('_', ' ')}) -- correlação contemporânea {contemp:+.2f}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/hiatos_br_eua_{conv}.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(tab["defasagem"], tab["correlacao"], color="tab:blue")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("defasagem (positivo = EUA adianta o Brasil)")
        ax.set_title(f"Correlação defasada, hiato BR x EUA -- {conv.replace('_', ' ')}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/correlacoes_defasadas_{conv}.png")
        plt.close(fig)

    print(f"\n{'conversao':20s} {'defasagem':>10s} {'correlacao':>11s} {'n':>4s}")
    for conv, lag, c, n in resumo_geral:
        print(f"{conv:20s} {lag:10d} {c:+11.3f} {n:4d}")

    print(f"\nPlots e tabelas gravados em {OUT}/")


if __name__ == "__main__":
    main()
