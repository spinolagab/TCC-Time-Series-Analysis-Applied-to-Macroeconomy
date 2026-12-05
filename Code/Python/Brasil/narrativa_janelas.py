"""
Issue #13 -- sensibilidade da restricao de sinal + narrativa a janela narrativa (ancora EMBI,
painel de 12 variaveis, lambda = 0,05, 1000 rotacoes, semente 0).

Base: 2008T3-2008T4 (mesma janela do artigo original). Alternativas: 2008T2-2008T3 (mesmo
episodio, um trimestre antes), 2015T2-T3 e 2015T3-T4 (rebaixamento soberano; choque domestico,
ver ressalva no texto) e 2019T4-2020T1 / 2020T1-T2 (pandemia).

Para cada janela: variacao do EMBI no modelo (a narrativa so faz sentido se ele sobe), taxa de
aceitacao, correlacao da serie de contribuicao (media entre rotacoes) com a da janela base e os
contrafactuais 2003T1-2005T4 e 2008T2-2009T1. Saida: Plots/Artigo_v5/narrativa_janelas.csv

Uso:  python narrativa_janelas.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import br_ancora as ba  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")
JANELAS_NARR = {"2008T3-T4 (base)": ("2008-09-01", "2008-12-01"), "2008T2-T3": ("2008-06-01", "2008-09-01"),
                "2015T2-T3": ("2015-06-01", "2015-09-01"), "2015T3-T4": ("2015-09-01", "2015-12-01"),
                "2019T4-2020T1": ("2019-12-01", "2020-03-01"), "2020T1-T2": ("2020-03-01", "2020-06-01")}
JAN_CF = {"2003T1-2005T4": ("2003Q1", "2005Q4"), "2008T2-2009T1": ("2008Q2", "2009Q1")}


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []
    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        base = None
        for nome, narr in JANELAS_NARR.items():
            with contextlib.redirect_stdout(io.StringIO()):
                res = ba.rodar(f"painel_core_12var_{conv}_sa.csv", "EMBI", ["Credito", "Ibovespa"], RR12, FIN12,
                               lam_fixo=0.05, narr=narr)
            linha = dict(conv=conv, janela=nome, delta_embi=res["delta"], aceitacao=res["taxa"])
            if res["taxa"] != "inviável":
                per = decimal_para_trimestre(res["dates"])
                serie = res["sign"]["cycle"][:, 0, 0]
                if base is None:
                    base = serie
                linha["corr_com_base"] = float(np.corrcoef(serie, base)[0, 1])
                for jan, (a, b) in JAN_CF.items():
                    linha[f"cf_{jan}"] = float(serie[per.get_loc(pd.Period(b, freq="Q"))] - serie[per.get_loc(pd.Period(a, freq="Q"))])
            linhas.append(linha)
            print(linha, flush=True)
    pd.DataFrame(linhas).to_csv(os.path.join(OUT, "narrativa_janelas.csv"), index=False)


if __name__ == "__main__":
    main()
