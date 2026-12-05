"""
Duas analises sobre o teste de ancora (ver run_br_embi.py), sempre comparando as ancoras
EMBI e Credito no MESMO VAR (12 variaveis, painel dessazonalizado, lambda fixo 0,05):

  1) Sensibilidade ao FIM da amostra: refaz tudo com a amostra terminando em 2019T4, 2021T4,
     2022T4, 2023T4 e 2024T2 e mede quanto a contribuicao do choque financeiro ao hiato do PIB
     (e a correlacao PIB x Ibovespa) muda -- a instabilidade que apareceu ao cortar 6 trimestres.
  2) Janelas da restricao narrativa: 2008T3-T4 (artigo), 2019T4-2020T1 e 2020T1-T2 (COVID).
     Cholesky e Penalty Function NAO usam a narrativa, entao so o Sign+Narrative muda com a janela.

Saidas em Plots/EMBI/ (sensibilidade_e_covid.txt e Covid_janelas_sign.png). Nada existente e alterado.

Uso:  python run_br_sensibilidade_covid.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

OUT = "Plots/EMBI"
LAM = 0.05
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
CONFIGS = {"12var_credito": dict(anchor="Credito"), "12var_embi": dict(anchor="EMBI")}
ENDS = {"2019T4": "2019-12-01", "2021T4": "2021-12-01", "2022T4": "2022-12-01",
        "2023T4": "2023-12-01", "2024T2": "2024-06-01"}
JANELAS = {"2008T3-T4": ("2008-09-01", "2008-12-01"),
           "2019T4-2020T1": ("2019-12-01", "2020-03-01"),
           "2020T1-T2": ("2020-03-01", "2020-06-01")}
PONTOS = [("2008T4", 2008 + 11 / 12), ("2009T1", 2009 + 2 / 12), ("2020T1", 2020 + 2 / 12), ("2020T2", 2020 + 5 / 12)]


def rodar(conv, cfg, **kw):
    return ba.rodar(f"painel_core_12var_{conv}_sa.csv", CONFIGS[cfg]["anchor"], ["Credito", "Ibovespa"],
                    RR12, FIN12, lam_fixo=LAM, **kw)


def em(res, serie, alvo):
    d = res["dates"]
    i = int(np.argmin(np.abs(d - alvo)))
    return serie[i] if abs(d[i] - alvo) < 0.13 else np.nan


def main():
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    # ------------------------------------------------------------ 1) fim da amostra
    S = {}
    for conv in CONVERSOES:
        for cfg in CONFIGS:
            for rot, fim in ENDS.items():
                S[(conv, cfg, rot)] = rodar(conv, cfg, fim=fim)

    dizer(f"=== 1) SENSIBILIDADE AO FIM DA AMOSTRA (lambda={LAM}) ===")
    dizer(f"{'conversao':9s} {'config':14s} {'fim':7s} {'n':>3s} {'aceit.%':>8s} {'c(C,PF)':>8s} {'PIBxIbov':>9s}   contribuicao em 2009T1 (Chol PF Sinal) / hiato")
    for conv in CONVERSOES:
        for cfg in CONFIGS:
            for rot in ENDS:
                r = S[(conv, cfg, rot)]
                ch, pf, sg = ba.contribuicoes(r, 0)
                cc = r["cc_chol"]["unconditional_contemporaneous"]
                v = [em(r, s, 2009 + 2 / 12) for s in (ch, pf, sg)]
                g = em(r, r["BN"][:, 0], 2009 + 2 / 12)
                dizer(f"{conv[:8]:9s} {cfg:14s} {rot:7s} {len(r['dates']):3d} {r['taxa']:>8s} {np.corrcoef(ch, pf)[0, 1]:+8.2f} "
                      f"{cc[0, 2]:+9.2f}   {v[0]:+5.2f} {v[1]:+5.2f} {v[2]:+5.2f} / {g:+5.2f}")

    dizer("\n--- estabilidade: correlacao da serie de contribuicao (PIB) com a da amostra completa (ate 2024T2), nas datas em comum ---")
    dizer(f"{'conversao':9s} {'config':14s} {'fim':7s} {'Cholesky':>9s} {'PF':>7s} {'Sinal':>7s} {'media':>7s}")
    for conv in CONVERSOES:
        for cfg in CONFIGS:
            ref = S[(conv, cfg, "2024T2")]
            rc = ba.contribuicoes(ref, 0)
            for rot in list(ENDS)[:-1]:
                r = S[(conv, cfg, rot)]
                cs = ba.contribuicoes(r, 0)
                n = len(r["dates"])
                c = [np.corrcoef(cs[k], rc[k][:n])[0, 1] for k in range(3)]
                dizer(f"{conv[:8]:9s} {cfg:14s} {rot:7s} {c[0]:+9.2f} {c[1]:+7.2f} {c[2]:+7.2f} {np.mean(c):+7.2f}")

    # ------------------------------------------------------------ 2) janelas narrativas
    W = {}
    for conv in CONVERSOES:
        for cfg in CONFIGS:
            for jn, narr in JANELAS.items():
                W[(conv, cfg, jn)] = rodar(conv, cfg, narr=narr)

    dizer(f"\n=== 2) JANELA DA RESTRICAO NARRATIVA (lambda={LAM}; amostra 2003T1-2024T2) ===")
    dizer("Cholesky e PF nao dependem da janela; so o Sinal muda. Colunas: variacao da ancora na janela, aceitacao, e a contribuicao do Sinal")
    dizer("ao hiato do PIB em cada trimestre (entre parenteses, o hiato).")
    dizer(f"{'conversao':9s} {'config':14s} {'janela':14s} {'d.ancora':>8s} {'aceit.%':>8s}  " + "  ".join(f"{p[0]:>15s}" for p in PONTOS) + "   corr c/ Sinal(2008)")
    for conv in CONVERSOES:
        for cfg in CONFIGS:
            base = ba.contribuicoes(W[(conv, cfg, "2008T3-T4")], 0)[2]
            for jn in JANELAS:
                r = W[(conv, cfg, jn)]
                sg = ba.contribuicoes(r, 0)[2]
                cols = "  ".join(f"{em(r, sg, p[1]):+6.2f} ({em(r, r['BN'][:, 0], p[1]):+5.2f})" for p in PONTOS)
                dizer(f"{conv[:8]:9s} {cfg:14s} {jn:14s} {r['delta']:+8.2f} {r['taxa']:>8s}  {cols}   {np.corrcoef(sg, base)[0, 1]:+.2f}")

    dizer("\nCholesky | PF (independentes da janela), mesmos trimestres:")
    for conv in CONVERSOES:
        for cfg in CONFIGS:
            r = W[(conv, cfg, "2008T3-T4")]
            ch, pf, _ = ba.contribuicoes(r, 0)
            cols = "  ".join(f"{em(r, ch, p[1]):+5.2f} {em(r, pf, p[1]):+5.2f}" for p in PONTOS)
            dizer(f"{conv[:8]:9s} {cfg:14s} {cols}   [{' | '.join(p[0] for p in PONTOS)}]")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    cores = {"2008T3-T4": "tab:red", "2019T4-2020T1": "tab:blue", "2020T1-T2": "tab:green"}
    for ax, conv in zip(axes, CONVERSOES):
        r0 = W[(conv, "12var_embi", "2008T3-T4")]
        ax.plot(r0["dates"], r0["BN"][:, 0], "-k", lw=2, label="hiato do PIB")
        for jn in JANELAS:
            r = W[(conv, "12var_embi", jn)]
            ax.plot(r["dates"], ba.contribuicoes(r, 0)[2], color=cores[jn], lw=1.6, label=f"contribuição (Sinal), narrativa {jn}")
        ax.axhline(0, color="k", lw=1)
        ax.set_title(f"Âncora EMBI, {conv.replace('_', ' ')}")
        ax.legend(fontsize=8)
    fig.suptitle("Sign+Narrative com a narrativa de 2008 versus a da COVID (Cholesky e PF não dependem da janela)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/Covid_janelas_sign.png")
    plt.close(fig)

    with open(f"{OUT}/sensibilidade_e_covid.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


if __name__ == "__main__":
    main()
