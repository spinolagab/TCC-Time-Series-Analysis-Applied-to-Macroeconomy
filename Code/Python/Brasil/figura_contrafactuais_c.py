"""
Figura dos contrafactuais com incerteza para a opcao C (amostra completa x pre-pandemia, lado a lado):
EUA (sorteios da replica) e Brasil na especificacao principal, medias trimestrais, quatro variantes
(amostra completa / ate 2019T4; lambda 0,05 / otimo da verossimilhanca marginal). Mediana posterior,
bandas de 68% (grossa) e 95% (fina).

Le Plots/Artigo_v5/posterior_contrafactuais.csv (EUA) e prepandemia_lista_fixa.csv (Brasil);
rodar antes posterior_contrafactuais.py e artigo_prepandemia.py. Nao altera a figura anterior.

Uso:  python figura_contrafactuais_c.py
"""
import os
import re

import matplotlib.pyplot as plt
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")
AZUL, LARANJA, TINTA, CINZA = "#2a78d6", "#eb6834", "#2b2a27", "#8a8984"
JANELAS = [("2003T1-2005T4", "Expansão 2003T1–2005T4"), ("2008T2-2009T1", "Crise 2008T2–2009T1")]
VARIANTES = [("completa, lambda 0,05", "completa, λ=0,05"), ("completa, lambda otimo", "completa, λ ótimo"),
             ("pre-pandemia, lambda 0,05", "até 2019T4, λ=0,05"), ("pre-pandemia, lambda otimo", "até 2019T4, λ ótimo")]


def ler(s):
    n = [float(x) for x in re.findall(r"[+-]\d+\.\d+", s)]
    return dict(mediana=n[0], q16=n[1], q84=n[2], q025=n[3], q975=n[4])


def main():
    eua = pd.read_csv(os.path.join(OUT, "posterior_contrafactuais.csv"))
    br = pd.read_csv(os.path.join(OUT, "prepandemia_lista_fixa.csv"), header=[0, 1], index_col=0)["medias_trimestrais"]
    linhas = [("EUA", m, f"EUA — {r}") for m, r in [("cholesky", "Cholesky"), ("penalidade", "Penalidade")]]
    linhas += [(v, m, f"Brasil, {rot} — {'Cholesky' if m == 'cholesky' else 'Penalidade'}")
               for v, rot in VARIANTES for m in ("cholesky", "penalidade")]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for ax, (jan, titulo) in zip(axes, JANELAS):
        for y, (fonte, metodo, _) in enumerate(linhas):
            if fonte == "EUA":
                r = eua[(eua.pais == "EUA") & (eua.metodo == metodo) & (eua.janela == jan)].iloc[0]
                cor = AZUL
            else:
                r = ler(br.loc[f"post_{metodo}_{jan}", fonte])
                cor = LARANJA
            ax.plot([r["q025"], r["q975"]], [y, y], color=cor, lw=1.2, solid_capstyle="round")
            ax.plot([r["q16"], r["q84"]], [y, y], color=cor, lw=4, solid_capstyle="round")
            ax.plot(r["mediana"], y, "o", ms=8, color=cor, mec="white", mew=1.5)
        for sep in (1.5, 5.5):
            ax.axhline(sep, color=CINZA, lw=0.6, ls=":")
        ax.axvline(0, color=TINTA, lw=0.9)
        ax.set_title(titulo, fontsize=11, color=TINTA, loc="left")
        ax.set_xlabel("Mudança da contribuição do choque financeiro ao hiato (p.p.)", fontsize=9, color=TINTA)
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=9, colors=TINTA, length=0)
    axes[0].set_yticks(range(len(linhas)))
    axes[0].set_yticklabels([l[2] for l in linhas], fontsize=9)
    axes[0].invert_yaxis()
    fig.text(0.01, 0.01, "Círculo: mediana posterior; traço grosso: 68%; traço fino: 95%. Brasil: Crédito como âncora, "
             "11 variáveis, médias trimestrais; λ ótimo = máximo da verossimilhança marginal de cada amostra.",
             fontsize=8, color=TINTA)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "contrafactuais_posterior_c.png"), dpi=200)
    print("Gravado:", os.path.join(OUT, "contrafactuais_posterior_c.png"))


if __name__ == "__main__":
    main()
