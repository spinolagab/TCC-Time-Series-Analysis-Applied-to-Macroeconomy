"""
Rodada de 05/11/2026 (comentario 98 do orientador: "talvez em parte porque, num painel menor, cada serie
pesa mais" e especulativo). Testa a hipotese nos proprios dados americanos: correlacao, em 2003T1-2020T1,
entre o hiato com as series do painel e sem as financeiras, no painel completo (23 x 18 series, como no
artigo) e no painel reduzido de 11 series analogas as brasileiras (11 x 8, sem credito, S&P 500 e VIX),
com amostra desde 1973 e desde 2003, lambda 0,05 e otimo da verossimilhanca marginal.

Saida nova em Plots/Robustez_05nov/hiato_financeiras_eua_reduzido.txt.
"""
import contextlib
import io
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import controle_eua_desenho_brasileiro as ce  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

FIN23 = ["Excess Bond Premium", "Credit", "S&P500", "VIX", "House Prices"]
FIN11 = ["Credit", "S&P500", "VIX"]


def hiato(y, lam):
    with contextlib.redirect_stdout(io.StringIO()):
        return BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]))[0][:, 0]


def main():
    y_all, d_all = ce.dados_eua()
    linhas = []
    for rot, nomes, fin in (("23 x 18 series", ce.NOMES23, FIN23), ("11 x 8 series", ce.ANALOGAS, FIN11)):
        for ini in (1973.0, 2003.0):
            y, d = ce.preparar_eua(y_all, d_all, nomes, ini)
            per = decimal_para_trimestre(d)
            idx = [nomes.index(v) for v in fin]
            for rl, lam in (("0,05", 0.05), ("otimo", float(vm.otimo(*vm.montar(y))))):
                a = pd.Series(hiato(y, lam), index=per).loc["2003Q1":"2020Q1"]
                b = pd.Series(hiato(np.delete(y, idx, axis=1), lam), index=per).loc["2003Q1":"2020Q1"]
                linhas.append(f"{rot:15s} amostra desde {int(ini)} lambda {rl:6s} ({lam:.3f}): corr {a.corr(b):.2f}")
    out = os.path.join(_THIS, "Plots", "Robustez_05nov", "hiato_financeiras_eua_reduzido.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("\n".join(linhas))


if __name__ == "__main__":
    main()
