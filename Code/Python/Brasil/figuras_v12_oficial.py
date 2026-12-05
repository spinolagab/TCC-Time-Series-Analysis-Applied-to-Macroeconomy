"""
09/11/2026: figuras da main_v12_oficial (pedido do orientador, item 81 da revisao da v12).
Refaz fig04 e fig10 da versao v10 a partir do mesmo cache (dados_figuras.npz), trocando so o
rotulo do eixo vertical de "% do produto potencial" para "% da tendencia (Beveridge-Nelson)":
no BN o hiato e o desvio em relacao a tendencia estocastica. Nao recalcula nada e grava em
arquivos novos (sufixo _v12oficial), sem sobrescrever as figuras existentes.

Uso:  python figuras_v12_oficial.py
"""
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)

import matplotlib.pyplot as plt  # noqa: E402

import figuras_artigo as fa  # noqa: E402

ROTULO = r"\% da tendência (Beveridge--Nelson)"


def main():
    os.chdir(_THIS)
    d = fa.carregar(False)
    br = fa.serie(d["br_bn"], d["br_dates"])
    eua = fa.serie(d["eua_bn"], d["eua_dates"])
    figuras = {
        "fig04_hiatos_datacao_oficial_v12oficial": lambda: fa.fig_datacao(br, eua, 3.0),
        "fig10_hiato_com_sem_financeiras_v12oficial": lambda: fa.fig_hiato_com_sem_financeiras(d, 3.0),
    }
    for nome, f in figuras.items():
        destinos = [os.path.join(fa.OUT, f"{nome}.{e}") for e in ("pdf", "png")]
        if any(os.path.exists(p) for p in destinos):
            print("Ja existe, mantido:", nome)
            continue
        fig = f()
        fig._supylabel.set_text(ROTULO)
        for p in destinos:
            fig.savefig(p)
        plt.close(fig)
        print("Gravado:", destinos[0])


if __name__ == "__main__":
    main()
