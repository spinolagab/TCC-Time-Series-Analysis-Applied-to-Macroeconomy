"""
Rodada de 30/10/2026: checagem do erro de Monte Carlo nas contagens de bandas (nao prevista nas
regras; nao muda nenhuma regra). Ao recalcular o painel nominal com outra ordem de sorteios, duas
bandas limitrofes da amostra completa mudaram (q84 = -0,002 contra +0,02; q16 = +0,022 contra
-0,03). Aqui a especificacao principal corrigida e refeita com 5.000 sorteios e outra semente, para
saber quais contagens de resumo_decisivo_variantes.py sao estaveis.

Saida nova em Plots/Resumo_decisivo/checagem_monte_carlo.csv.  Uso:  python checagem_monte_carlo.py
"""
import multiprocessing as mp
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import resumo_decisivo_variantes as rd  # noqa: E402

N, SEMENTE = 5000, 777


def rodar(args):
    conv, linha, rot_lam = args
    csv = rd.VARIANTES["principal"].format(conv)
    kw = {}
    if linha == "ate 2019T4, mesmas quebras":
        kw = dict(fim=rd.FIM, quebras=rd.quieto(rd.ba.detectar_quebras, csv))
    elif linha == "ate 2019T4, quebras redetectadas":
        kw = dict(fim=rd.FIM)
    _, var, _, dates, y = rd.quieto(rd.ba.preparar, csv, **kw)
    per = rd.decimal_para_trimestre(dates)
    lam = 0.05 if rot_lam == "0,05" else float(rd.vm.otimo(*rd.vm.montar(y)))
    rf = rd.pc.forma_reduzida(y, lam=lam)
    d = rd.bandas(rf, var.index("Credito"), per, SEMENTE, "autores", n=N)
    out = []
    for (m, j), s in d.items():
        q16, q84 = np.quantile(s, [.16, .84])
        out.append(dict(conv=conv, linha=linha, lam_rotulo=rot_lam, metodo=m, janela=j, q16=q16, q84=q84,
                        n=len(s), ic68_exclui_zero=bool(q16 > 0 or q84 < 0)))
    return out


def main():
    linhas = ["amostra completa", "ate 2019T4, mesmas quebras", "ate 2019T4, quebras redetectadas"]
    tarefas = [(c, l, r) for c in rd.CONVS for l in linhas for r in ("0,05", "otimo ML")]
    with mp.get_context("fork").Pool(6) as pool:
        tab = pd.DataFrame([x for res in pool.map(rodar, tarefas) for x in res])
    tab.to_csv(os.path.join(rd.OUT, "checagem_monte_carlo.csv"), index=False)
    print(tab.groupby(["linha", "lam_rotulo"], sort=False).ic68_exclui_zero.sum().to_string())


if __name__ == "__main__":
    main()
