"""
Checagem externa 2015-2016 (issue #4) refeita para o artigo v5, corrigindo dois problemas da
versao original (run_br_2015_2016.py, 03/10):
  - alinhamento de datas: la, o trimestre era localizado pelo decimal do 1o mes (2016,75), mas o
    painel brasileiro rotula pelo ultimo mes (dez = 2016,917) -- cada linha "2016T4" era 2016T3;
  - especificacao: la, "11 variaveis" era o CSV de 12 variaveis sem o EMBI (amostra ate 2024T2),
    nao o painel de 11 variaveis ate 2025T4 usado como especificacao principal.

Para cada especificacao (Cholesky e penalidade, lambda = 0,05): vale do hiato do PIB entre
2015T1 e 2017T4, a parcela atribuida ao choque financeiro nesse vale e no vale datado pelo
CODACE (2016T4). Saida: Plots/Artigo_v5/checagem_2015_2016.csv

Uso:  python artigo_2015_2016.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import br_ancora as ba  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")
ESPECS = {"credito_11var": ("painel_core_11var_{}_sa.csv", "Credito"),
          "credito_12var": ("painel_core_12var_{}_sa.csv", "Credito"),
          "embi_12var": ("painel_core_12var_{}_sa.csv", "EMBI")}


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []
    for espec, (csv, anc) in ESPECS.items():
        for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
            with contextlib.redirect_stdout(io.StringIO()):
                _, var, _, dates, y = ba.preparar(csv.format(conv))
            a = var.index(anc)
            per = decimal_para_trimestre(dates)
            bn, _, sc, _, _, _ = BN_BVAR_Fshock(y, 4, 0.05, 1, np.array([0]), "Decomposition", "Choleski",
                                                financial_shock_idx=a)
            _, _, sp, _, _, _ = BN_BVAR_Fshock(y, 4, 0.05, 1, np.array([0]), "Decomposition", "Penalty_Function",
                                               financial_shock_idx=a, pf_second_idx=None)
            g = pd.Series(bn[:, 0], index=per)
            ch = pd.Series(sc["cycle"][:, a, 0], index=per)
            pf = pd.Series(sp["cycle"][:, 0, 0], index=per)
            w = g.loc[pd.Period("2015Q1", freq="Q"):pd.Period("2017Q4", freq="Q")]
            vale, q = w.idxmin(), pd.Period("2016Q4", freq="Q")
            linhas.append(dict(espec=espec, conv=conv, vale=str(vale), hiato_vale=g[vale],
                               chol_vale=ch[vale], pf_vale=pf[vale], parcela_chol_vale=ch[vale] / g[vale],
                               parcela_pf_vale=pf[vale] / g[vale], hiato_2016T4=g[q], chol_2016T4=ch[q], pf_2016T4=pf[q],
                               hiato_medio_2014T2_2016T4=g.loc[pd.Period("2014Q2", freq="Q"):q].mean()))
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(OUT, "checagem_2015_2016.csv"), index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:+.2f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
