"""
Compara a identificacao COM e SEM os termos de troca no painel (ver
build_panel_tt.py), nas duas ancoras (Credito, EMBI) e conversoes, lambda=0,05
fixo. Pergunta: incluir uma variavel de controle para o boom de commodities
muda a leitura do que ja tinhamos, em especial o bloco negativo grande de
2003-2008 com a ancora EMBI (ja ligado ao boom em testar_hipotese_
commodities.py)?

Termos de troca entra SEM restricao de sinal (ver nota em build_panel_tt.py).

Nao altera nenhum arquivo existente; saidas novas em Plots/TermosDeTroca/.

Uso:  python run_br_termos_de_troca.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR11, RR12, FIN12  # noqa: E402

OUT = "Plots/TermosDeTroca"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAM = 0.05

RR12_TT = dict(RR11, Termos_de_Troca=0)
RR13_TT = dict(RR12, Termos_de_Troca=0)

CONFIGS = {
    "credito_sem_TT": dict(csv_sufixo="", anchor="Credito", targets=["Ibovespa"], rr=RR11,
                            fin_vars=["Credito", "Ibovespa", "Volatilidade_VIX"], n=11),
    "credito_com_TT": dict(csv_sufixo="_comTT", anchor="Credito", targets=["Ibovespa"], rr=RR12_TT,
                            fin_vars=["Credito", "Ibovespa", "Volatilidade_VIX"], n=12),
    "embi_sem_TT": dict(csv_sufixo="", anchor="EMBI", targets=["Credito", "Ibovespa"], rr=RR12,
                         fin_vars=FIN12, n=12),
    "embi_com_TT": dict(csv_sufixo="_comTT", anchor="EMBI", targets=["Credito", "Ibovespa"], rr=RR13_TT,
                         fin_vars=FIN12, n=13),
}


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    for conv in CONVERSOES:
        dizer(f"=== {conv} ===")
        resultados = {}
        for nome, c in CONFIGS.items():
            csv = f"painel_core_{c['n']}var_{conv}{c['csv_sufixo']}_sa.csv"
            r = ba.rodar(csv, c["anchor"], c["targets"], c["rr"], c["fin_vars"], lam_fixo=LAM)
            resultados[nome] = r

        dizer(f"{'config':16s} {'d.ancora':>8s} {'aceit.%':>8s} {'sd hiato':>8s} {'Chol':>5s} {'PF':>5s} {'Sinal':>5s} {'c(C,PF)':>7s} {'c(C,S)':>7s} {'c(PF,S)':>7s}")
        for nome in CONFIGS:
            m = ba.metricas(resultados[nome])
            dizer(f"{nome:16s} {m['delta']:+8.2f} {m['taxa']:>8s} {m['sd_hiato']:8.2f} "
                  f"{m['r_chol']:5.2f} {m['r_pf']:5.2f} {m['r_sign']:5.2f} "
                  f"{m['c_chol_pf']:+7.2f} {m['c_chol_sign']:+7.2f} {m['c_pf_sign']:+7.2f}")

        for base, comTT in [("credito_sem_TT", "credito_com_TT"), ("embi_sem_TT", "embi_com_TT")]:
            r0, r1 = resultados[base], resultados[comTT]
            ch0, pf0, sg0 = ba.contribuicoes(r0, 0)
            ch1, pf1, sg1 = ba.contribuicoes(r1, 0)
            d = r0["dates"]
            jan = (d >= 2003) & (d < 2009)
            dizer(f"\ncorrelacao SEM-vs-COM TT (serie inteira | so 2003-2008), {base.split('_')[0]}:")
            dizer(f"  Cholesky: {np.corrcoef(ch0, ch1)[0,1]:+.2f} | {np.corrcoef(ch0[jan], ch1[jan])[0,1]:+.2f}")
            dizer(f"  PF:       {np.corrcoef(pf0, pf1)[0,1]:+.2f} | {np.corrcoef(pf0[jan], pf1[jan])[0,1]:+.2f}")
            dizer(f"  Sinal:    {np.corrcoef(sg0, sg1)[0,1]:+.2f} | {np.corrcoef(sg0[jan], sg1[jan])[0,1]:+.2f}")
            dizer(f"  media |contribuicao| em 2003-2008, sem TT vs com TT: "
                  f"Chol {np.abs(ch0[jan]).mean():.2f} vs {np.abs(ch1[jan]).mean():.2f}  "
                  f"PF {np.abs(pf0[jan]).mean():.2f} vs {np.abs(pf1[jan]).mean():.2f}  "
                  f"Sinal {np.abs(sg0[jan]).mean():.2f} vs {np.abs(sg1[jan]).mean():.2f}")

            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
            for ax, nome_m, s0, s1 in zip(axes, ["Cholesky", "Penalty Function", "Sign Restrictions"],
                                            [ch0, pf0, sg0], [ch1, pf1, sg1]):
                ax.plot(d, s0, color="tab:gray", label="sem termos de troca")
                ax.plot(d, s1, color="tab:purple", ls="--", label="com termos de troca")
                ax.plot(d, r0["BN"][:, 0], "-k", lw=1, alpha=0.4, label="hiato do PIB")
                ax.axvspan(2003, 2009, color="orange", alpha=0.1)
                ax.axhline(0, color="k", lw=0.8)
                ax.set_title(nome_m)
                if ax is axes[0]:
                    ax.legend(fontsize=7)
            fig.suptitle(f"Contribuição do choque, âncora {base.split('_')[0]}, com vs. sem termos de troca -- {conv.replace('_',' ')}")
            fig.tight_layout()
            fig.savefig(f"{OUT}/comTT_vs_semTT_{base.split('_')[0]}_{conv}.png")
            plt.close(fig)
        dizer("")

    with open(f"{OUT}/resumo_termos_de_troca.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"Plots e resumo gravados em {OUT}/")


if __name__ == "__main__":
    main()
