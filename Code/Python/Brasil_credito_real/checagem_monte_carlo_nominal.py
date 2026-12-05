"""
Rodada de 09/11/2026 (pedido do orientador, item 71 da revisao da v12): erro de Monte Carlo
das contagens de bandas de 68% no PAINEL NOMINAL da v12 (credito em valores correntes, IPCA em
taxa), com 5.000 sorteios e outra semente, nas variantes decisivas. Reaproveita
checagem_monte_carlo.py trocando so o painel; nao altera nenhuma saida existente.

REGRA DE LEITURA (gravada antes do calculo, 09/11/2026):
  Compara-se, por linha e lambda, a contagem de bandas de 68% que excluem zero (de 8) com 5.000
  sorteios com a da Tabela de sintese da v12 (1.000 sorteios):
    amostra completa 0 / 0; ate 2019T4 mesmas quebras 5 / 7; ate 2019T4 quebras redetectadas 0 / 1.
  (a) Se nenhuma contagem mudar mais de uma unidade, o texto da v12 oficial diz que as contagens
      sao estaveis a uma unidade e mantem a tabela, com nota.
  (b) Se alguma mudar mais de uma unidade, a tabela passa a trazer as contagens com 5.000 sorteios
      e a nota informa as de 1.000.
  A leitura da v12 sobre a variante decisiva (ate 2019T4, mesmas quebras) so se mantem se as
  contagens com 5.000 sorteios forem pelo menos 4 com 0,05 e pelo menos 6 no otimo; caso
  contrario, o texto e ajustado ao que os 5.000 sorteios mostrarem.

Saida nova em Plots/Resumo_decisivo/checagem_monte_carlo_nominal.csv.
Uso (a partir desta pasta):  python checagem_monte_carlo_nominal.py
"""
import multiprocessing as mp
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)

import pandas as pd  # noqa: E402

import checagem_monte_carlo as cm  # noqa: E402

cm.rd.VARIANTES["principal"] = cm.rd.VARIANTES["nominal"]


def main():
    linhas = ["amostra completa", "ate 2019T4, mesmas quebras", "ate 2019T4, quebras redetectadas"]
    tarefas = [(c, l, r) for c in cm.rd.CONVS for l in linhas for r in ("0,05", "otimo ML")]
    with mp.get_context("fork").Pool(6) as pool:
        tab = pd.DataFrame([x for res in pool.map(cm.rodar, tarefas) for x in res])
    saida = os.path.join(cm.rd.OUT, "checagem_monte_carlo_nominal.csv")
    if os.path.exists(saida):
        raise SystemExit(f"{saida} ja existe; nao sobrescrevo.")
    tab.to_csv(saida, index=False)
    print(tab.groupby(["linha", "lam_rotulo"], sort=False).ic68_exclui_zero.sum().to_string())


if __name__ == "__main__":
    main()
