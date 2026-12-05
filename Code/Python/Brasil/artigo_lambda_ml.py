"""
Aplicacao da regra de lambda combinada em 18/10/2026: o otimo da verossimilhanca marginal ficou fora
de [0,03; 0,15] (verossimilhanca_marginal.py), entao os resultados principais sao reportados com
lambda = 0,05 e com o otimo, lado a lado.

Mesma lista fixa de robustez_quebras.py (contrafactuais, posterior de 68%, correlacao BR x EUA,
aderencia ao CODACE, restricao de sinal, 2015-2016), com o pre-processamento atual. Cada painel usa
o proprio otimo: 11 variaveis para Cholesky/penalidade e hiato; 12 variaveis para a restricao de sinal.

Saida: Plots/Artigo_v5/lambda_ml_lado_a_lado.csv. Uso:  python artigo_lambda_ml.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import br_ancora as ba  # noqa: E402
import robustez_quebras as rq  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")


def lambda_otimo(csv):
    with contextlib.redirect_stdout(io.StringIO()):
        y = ba.preparar(csv)[4]
    return vm.otimo(*vm.montar(y))


def main():
    cwd = os.getcwd()
    os.chdir(rq._TRAD)
    try:
        r_eua = rq.silencioso(GenerateBasicResults, "0", "0")
    finally:
        os.chdir(cwd)
    eua = pd.Series(r_eua["BN_cycle"][:, 0], index=decimal_para_trimestre(r_eua["dates"]))
    eua = eua[~eua.index.duplicated()]

    linhas = []
    rng = np.random.default_rng(20261018)
    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        l11 = lambda_otimo(f"painel_core_11var_{conv}_sa.csv")
        l12 = lambda_otimo(f"painel_core_12var_{conv}_sa.csv")
        for nome, lam, lam_s in [("lambda 0,05", 0.05, 0.05), (f"lambda otimo ({l11:.3f} / sinal {l12:.3f})", l11, l12)]:
            linhas.append(rq.rodar_regra(nome, conv, None, eua, rng, lam=lam, lam_sinal=lam_s))
            print(conv, nome, "ok", flush=True)
    tab = pd.DataFrame(linhas).set_index(["conv", "regra"]).T
    tab.to_csv(os.path.join(OUT, "lambda_ml_lado_a_lado.csv"))
    with pd.option_context("display.width", 250, "display.max_rows", 100, "display.max_colwidth", 40,
                           "display.float_format", "{:+.3f}".format):
        print(tab.to_string())


if __name__ == "__main__":
    main()
