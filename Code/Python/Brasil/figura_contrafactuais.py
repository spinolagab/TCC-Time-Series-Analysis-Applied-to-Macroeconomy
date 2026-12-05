"""
Figura dos contrafactuais com incerteza (artigo v5): mediana posterior com bandas de 68% (traco
grosso, criterio de Berger, Richter e Wong, Fig. 7) e 95% (traco fino), EUA x Brasil.
Brasil: especificacao principal (Credito, 11 variaveis) para Cholesky e penalidade; restricao de
sinal com EMBI marcada em vazado -- dispersao entre rotacoes com parametros na moda (quantis
16/84), nao intervalo posterior.

Le Plots/Artigo_v5/posterior_contrafactuais.csv e contrafactuais_pontuais.csv
(rodar antes posterior_contrafactuais.py e artigo_contrafactuais.py).

Uso:  python figura_contrafactuais.py
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")
AZUL, LARANJA, TINTA, CINZA = "#2a78d6", "#eb6834", "#2b2a27", "#8a8984"
JANELAS = [("2003T1-2005T4", "Expansão 2003T1–2005T4"), ("2008T2-2009T1", "Crise 2008T2–2009T1")]
CONV = {"medias_trimestrais": "média", "ultimo_mes_trimestre": "último mês"}


def main():
    post = pd.read_csv(os.path.join(OUT, "posterior_contrafactuais.csv"))
    pont = pd.read_csv(os.path.join(OUT, "contrafactuais_pontuais.csv"))
    linhas = [("EUA", "baseline", "-", m, f"EUA — {r}") for m, r in
              [("cholesky", "Cholesky"), ("penalidade", "Penalidade"), ("sinal", "Sinal + narrativa")]]
    for conv, rc in CONV.items():
        linhas += [("Brasil", "credito_11var", conv, "cholesky", f"Brasil — Cholesky ({rc})"),
                   ("Brasil", "credito_11var", conv, "penalidade", f"Brasil — Penalidade ({rc})")]
    linhas += [("Brasil", "sinal", conv, "sinal", f"Brasil — Sinal + narrativa ({rc})*") for conv, rc in CONV.items()]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    for ax, (jan, titulo) in zip(axes, JANELAS):
        for y, (pais, espec, conv, metodo, _) in enumerate(linhas):
            cor = AZUL if pais == "EUA" else LARANJA
            if espec == "sinal":
                r = pont[(pont.espec == "embi_12var_sinal") & (pont.conv == conv) & (pont.janela == jan)].iloc[0]
                ax.plot([r.sinal_q16, r.sinal_q84], [y, y], color=cor, lw=4, solid_capstyle="round", alpha=0.45)
                ax.plot(r.sinal_media, y, "o", ms=8, mfc="white", mec=cor, mew=2)
                continue
            r = post[(post.pais == pais) & (post.espec == espec) & (post.conv == conv) &
                     (post.metodo == metodo) & (post.janela == jan)].iloc[0]
            ax.plot([r.q025, r.q975], [y, y], color=cor, lw=1.2, solid_capstyle="round")
            ax.plot([r.q16, r.q84], [y, y], color=cor, lw=4, solid_capstyle="round")
            ax.plot(r.mediana, y, "o", ms=8, color=cor, mec="white", mew=1.5)
        ax.axvline(0, color=TINTA, lw=0.9)
        ax.axhline(2.5, color=CINZA, lw=0.6, ls=":")
        ax.set_title(titulo, fontsize=11, color=TINTA, loc="left")
        ax.set_xlabel("Mudança da contribuição do choque financeiro ao hiato (p.p.)", fontsize=9, color=TINTA)
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=9, colors=TINTA, length=0)
    axes[0].set_yticks(range(len(linhas)))
    axes[0].set_yticklabels([l[4] for l in linhas], fontsize=9)
    axes[0].invert_yaxis()
    fig.text(0.01, 0.01, "Círculo cheio: mediana posterior; traço grosso: 68%; traço fino: 95%. "
             "*Sinal no Brasil (âncora EMBI): média e quantis 16/84 entre rotações com parâmetros na moda, "
             "não intervalo posterior.", fontsize=8, color=TINTA)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "contrafactuais_posterior.png"), dpi=200)
    print("Gravado:", os.path.join(OUT, "contrafactuais_posterior.png"))


if __name__ == "__main__":
    main()
