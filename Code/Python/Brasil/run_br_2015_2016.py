"""
Issue #4: checagem externa com 2015-2016. Esse periodo foi deliberadamente
EXCLUIDO da janela narrativa (recessao domestica, mistura fatores fiscais e
politicos -- ver nota (d) em GenerateBasicResults_BR.py e o .tex). Aqui NAO se
impoe nenhuma restricao nova sobre 2015-2016: so se olha o que a contribuicao
do choque financeiro ja identificado (Cholesky/PF/Sign, ancorados em 2008)
atribui a esses trimestres, sem ter sido "pedido" para isso -- se aparecer
algo reconhecivel, e evidencia indireta (nao prova) de que a identificacao
capta algo real.

Usa as mesmas configuracoes de run_br_embi.py (11var_credito, 12var_embi),
lambda=0,05 fixo, duas conversoes. Nao altera nenhum arquivo existente; saidas
novas em Plots/2015_2016/.

Uso:  python run_br_2015_2016.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import CONFIGS  # noqa: E402

OUT = "Plots/2015_2016"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAM = 0.05
ANCORAS = ["11var_credito", "12var_embi"]
# painel brasileiro rotula o trimestre pelo ultimo mes (mar/jun/set/dez)
JANELA = [ano + (mes - 1) / 12 for ano in (2015, 2016) for mes in (3, 6, 9, 12)]
ROTULOS = ["2015T1", "2015T2", "2015T3", "2015T4", "2016T1", "2016T2", "2016T3", "2016T4"]


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    dizer("=== Issue #4: contribuicao do choque financeiro em 2015-2016 (nao pedida na identificacao) ===\n")

    for conv in CONVERSOES:
        dizer(f"--- {conv} ---")
        resultados = {}
        for nome in ANCORAS:
            c = CONFIGS[nome]
            csv = f"painel_core_12var_{conv}_sa.csv"
            r = ba.rodar(csv, c["anchor"], c["targets"], c["rr"], c["fin_vars"], drop=c["drop"], lam_fixo=LAM)
            resultados[nome] = r
            ch, pf, sg = ba.contribuicoes(r, 0)
            idx = np.array([int(np.argmin(np.abs(r["dates"] - alvo))) for alvo in JANELA])

            dizer(f"\nâncora: {c['rotulo']}")
            dizer(f"{'trimestre':10s} {'hiato PIB':>10s} {'Cholesky':>9s} {'PF':>7s} {'Sinal':>7s}")
            for rot, i in zip(ROTULOS, idx):
                dizer(f"{rot:10s} {r['BN'][i, 0]:10.2f} {ch[i]:9.2f} {pf[i]:7.2f} {sg[i]:7.2f}")
            dizer(f"{'pico |.|':10s} {'':>10s} {np.abs(ch[idx]).max():9.2f} {np.abs(pf[idx]).max():7.2f} {np.abs(sg[idx]).max():7.2f}")
            dizer(f"{'media':10s} {'':>10s} {ch[idx].mean():9.2f} {pf[idx].mean():7.2f} {sg[idx].mean():7.2f}")

        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
        for ax, nome in zip(axes, ANCORAS):
            r = resultados[nome]
            ch, pf, sg = ba.contribuicoes(r, 0)
            d = r["dates"]
            ax.plot(d, r["BN"][:, 0], "-k", lw=1.5, label="hiato do PIB")
            ax.plot(d, ch, color="tab:blue", label="Cholesky")
            ax.plot(d, pf, color="tab:orange", label="Penalty Function")
            ax.plot(d, sg, color="tab:green", label="Sign Restrictions")
            ax.axvspan(2015.0, 2017.0, color="gray", alpha=0.15)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xlim(2010, 2020)
            ax.set_title(CONFIGS[nome]["rotulo"])
            if ax is axes[0]:
                ax.legend(fontsize=8)
        fig.suptitle(f"Contribuição do choque financeiro em torno de 2015-2016 (área sombreada) -- {conv.replace('_', ' ')}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/janela_2015_2016_{conv}.png")
        plt.close(fig)
        dizer("")

    with open(f"{OUT}/resumo_2015_2016.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"Plots e resumo gravados em {OUT}/")


if __name__ == "__main__":
    main()
