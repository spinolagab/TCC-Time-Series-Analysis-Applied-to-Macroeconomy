"""
Issue #8: comparacao final entre as ancoras do choque financeiro, em 3
especificacoes no MESMO painel/amostra (para comparacao justa) + 1 extra com
o alcance real do Credito.

  A) EMBI-so        : Cholesky, PF e Sign todos ancorados no EMBI
  B) Credito-so      : Cholesky, PF e Sign todos ancorados no Credito
                        (mesma amostra truncada em 2024T2, igual ao EMBI)
  C) Hibrido          : Cholesky e PF do Credito (B) + Sign do EMBI (A)
  D) Credito-completo : Credito como ancora, amostra INTEIRA (2003T1-2025T4,
                        painel sem EMBI) -- fora da comparacao justa, mostra
                        o alcance real do Credito (nao fica preso ao fim do EMBI)

Lambda fixo em 0,05 nas 4 (nao usa o lambda novo da issue #7, para nao
misturar duas mudancas -- ancora e lambda -- na mesma comparacao).

Nao altera nenhum arquivo existente; saidas novas em Plots/Comparacao_Final/.

Uso:  python run_br_comparacao_ancoras_final.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR11, RR12, FIN12  # noqa: E402

OUT = "Plots/Comparacao_Final"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAM = 0.05


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    for conv in CONVERSOES:
        dizer(f"\n=== {conv} ===")
        csv_12 = f"painel_core_12var_{conv}_sa.csv"
        csv_11 = f"painel_core_11var_{conv}_sa.csv"

        embi = ba.rodar(csv_12, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=LAM)
        credito_trunc = ba.rodar(csv_12, "Credito", ["Ibovespa"], RR11, ["Credito", "Ibovespa", "Volatilidade_VIX"], lam_fixo=LAM)
        credito_full = ba.rodar(csv_11, "Credito", ["Ibovespa"], RR11, ["Credito", "Ibovespa", "Volatilidade_VIX"], lam_fixo=LAM)

        ch_e, pf_e, sg_e = ba.contribuicoes(embi, 0)
        ch_c, pf_c, sg_c = ba.contribuicoes(credito_trunc, 0)
        ch_f, pf_f, sg_f = ba.contribuicoes(credito_full, 0)

        m_e, m_c, m_f = ba.metricas(embi), ba.metricas(credito_trunc), ba.metricas(credito_full)

        dizer(f"{'especificacao':28s} {'amostra':20s} {'d.ancora':>8s} {'aceit.%':>8s} {'sd hiato':>8s} "
              f"{'Chol':>5s} {'PF':>5s} {'Sinal':>5s} {'c(C,PF)':>7s} {'c(C,S)':>7s} {'c(PF,S)':>7s}")
        for rot, m, amostra in [
            ("A) EMBI-so", m_e, "2003T1-2024T2"),
            ("B) Credito-so (truncado)", m_c, "2003T1-2024T2"),
            ("D) Credito-completo", m_f, "2003T1-2025T4"),
        ]:
            dizer(f"{rot:28s} {amostra:20s} {m['delta']:+8.2f} {m['taxa']:>8s} {m['sd_hiato']:8.2f} "
                  f"{m['r_chol']:5.2f} {m['r_pf']:5.2f} {m['r_sign']:5.2f} "
                  f"{m['c_chol_pf']:+7.2f} {m['c_chol_sign']:+7.2f} {m['c_pf_sign']:+7.2f}")
        dizer("C) Hibrido: Cholesky e PF iguais a (B); Sign igual a (A) -- mesma amostra 2003T1-2024T2")

        # ---- figura comparativa: 4 linhas x 3 colunas ----
        especs = [
            ("A) EMBI-só\n2003T1-2024T2", embi["dates"], embi["BN"][:, 0], ch_e, pf_e, sg_e),
            ("B) Crédito-só (truncado)\n2003T1-2024T2", credito_trunc["dates"], credito_trunc["BN"][:, 0], ch_c, pf_c, sg_c),
            ("C) Híbrido (Chol/PF Crédito,\nSign EMBI) 2003T1-2024T2", credito_trunc["dates"], credito_trunc["BN"][:, 0], ch_c, pf_c, sg_e),
            ("D) Crédito, alcance real\n2003T1-2025T4", credito_full["dates"], credito_full["BN"][:, 0], ch_f, pf_f, sg_f),
        ]
        fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharex=False)
        for i, (rot, d, cyc, c1, c2, c3) in enumerate(especs):
            for j, (nome, s) in enumerate([("Cholesky", c1), ("Penalty Function", c2), ("Sign Restrictions", c3)]):
                ax = axes[i, j]
                ax.bar(d, s, color="r", edgecolor="r", width=0.18)
                ax.plot(d, cyc, "-k", linewidth=1.5)
                ax.axhline(0, color="k", linewidth=0.8)
                if i == 0:
                    ax.set_title(nome)
                if j == 0:
                    ax.set_ylabel(rot, fontsize=8)
        fig.suptitle(f"Comparação final de especificações -- {conv.replace('_', ' ')}, λ=0,05")
        fig.tight_layout()
        fig.savefig(f"{OUT}/comparacao_final_{conv}.png")
        plt.close(fig)

    with open(f"{OUT}/resumo_comparacao_final.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"\nPlots e resumo gravados em {OUT}/")


if __name__ == "__main__":
    main()
