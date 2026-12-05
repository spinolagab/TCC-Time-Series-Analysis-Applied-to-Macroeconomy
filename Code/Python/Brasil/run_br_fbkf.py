"""
Issue #2: compara a identificacao COM e SEM a restricao de Investimento
(Investimento/PIB >= 1, so lida pela FRS_Sign_Narrative -- ver nota em
br_ancora.rodar) nos paineis com FBKF (build_panel_fbkf.py), duas ancoras
(Credito, EMBI), duas conversoes, lambda=0,05 fixo.

RR11/RR12 nao precisam de uma chave "Investimento": a restricao nao e um
sinal no vetor RR, e o parametro investment_idx separado (ratio Investimento/
PIB), entao rr.get("Investimento", 0.0) ja cai em "sem restricao" por padrao
-- a diferenca entre as duas rodadas e so investment_idx=5 vs None.

Por construcao, Cholesky e Penalty_Function NAO leem investment_idx -- devem
ficar praticamente identicas entre as duas rodadas (a unica fonte de
diferenca para elas e o painel ganhar a coluna Investimento, que ja estava
presente nos dois casos aqui). So a Sign+Narrative deve mudar.

Nao altera nenhum arquivo existente; saidas novas em Plots/FBKF/.

Uso:  python run_br_fbkf.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR11, RR12, FIN12  # noqa: E402

OUT = "Plots/FBKF"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAM = 0.05
INVEST_IDX = 5

CONFIGS = {
    "credito": dict(n=12, anchor="Credito", targets=["Ibovespa"], rr=RR11,
                     fin_vars=["Credito", "Ibovespa", "Volatilidade_VIX"]),
    "embi": dict(n=13, anchor="EMBI", targets=["Credito", "Ibovespa"], rr=RR12, fin_vars=FIN12),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    for conv in CONVERSOES:
        dizer(f"=== {conv} ===")
        for nome, c in CONFIGS.items():
            csv = f"painel_core_{c['n']}var_{conv}_comFBKF_sa.csv"
            sem = ba.rodar(csv, c["anchor"], c["targets"], c["rr"], c["fin_vars"], lam_fixo=LAM, investment_idx=None)
            com = ba.rodar(csv, c["anchor"], c["targets"], c["rr"], c["fin_vars"], lam_fixo=LAM, investment_idx=INVEST_IDX)

            m0, m1 = ba.metricas(sem), ba.metricas(com)
            dizer(f"\nâncora {nome}:")
            dizer(f"{'':14s} {'d.ancora':>8s} {'aceit.%':>8s} {'sd hiato':>8s} {'Chol':>5s} {'PF':>5s} {'Sinal':>5s} {'c(C,PF)':>7s} {'c(C,S)':>7s} {'c(PF,S)':>7s}")
            for rot, m in [("sem Investimento", m0), ("com Investimento", m1)]:
                dizer(f"{rot:18s} {m['delta']:+8.2f} {m['taxa']:>8s} {m['sd_hiato']:8.2f} "
                      f"{m['r_chol']:5.2f} {m['r_pf']:5.2f} {m['r_sign']:5.2f} "
                      f"{m['c_chol_pf']:+7.2f} {m['c_chol_sign']:+7.2f} {m['c_pf_sign']:+7.2f}")

            ch0, pf0, sg0 = ba.contribuicoes(sem, 0)
            ch1, pf1, sg1 = ba.contribuicoes(com, 0)
            dizer(f"correlacao sem-vs-com restricao: Cholesky {np.corrcoef(ch0, ch1)[0,1]:+.3f} | "
                  f"PF {np.corrcoef(pf0, pf1)[0,1]:+.3f} | Sinal {np.corrcoef(sg0, sg1)[0,1]:+.3f}")

            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
            d = sem["dates"]
            for ax, nome_m, s0, s1 in zip(axes, ["Cholesky", "Penalty Function", "Sign Restrictions"],
                                            [ch0, pf0, sg0], [ch1, pf1, sg1]):
                ax.plot(d, s0, color="tab:gray", label="sem restrição de Investimento")
                ax.plot(d, s1, color="tab:green", ls="--", label="com restrição de Investimento")
                ax.plot(d, sem["BN"][:, 0], "-k", lw=1, alpha=0.4, label="hiato do PIB")
                ax.axhline(0, color="k", lw=0.8)
                ax.set_title(nome_m)
                if ax is axes[0]:
                    ax.legend(fontsize=7)
            fig.suptitle(f"Âncora {nome}, com vs. sem restrição de Investimento -- {conv.replace('_',' ')}")
            fig.tight_layout()
            fig.savefig(f"{OUT}/comInvest_vs_semInvest_{nome}_{conv}.png")
            plt.close(fig)
        dizer("")

    with open(f"{OUT}/resumo_fbkf.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"Plots e resumo gravados em {OUT}/")


if __name__ == "__main__":
    main()
