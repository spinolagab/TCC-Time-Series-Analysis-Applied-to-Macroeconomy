"""
Issue #9: mesma logica de run_br_embi_2008.py, mas para o Credito como
ancora (painel sem EMBI, 11 variaveis), para comparar a sensibilidade ao
inicio da amostra entre as duas ancoras de forma justa (so testamos isso
para o EMBI ate agora).

Nao altera nenhum arquivo existente; saidas novas em Plots/Credito_2008/.

Uso:  python run_br_credito_2008.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR11  # noqa: E402

OUT = "Plots/Credito_2008"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAM = 0.05
INICIO_TRUNCADO = "2008-01-01"
FIN_VARS = ["Credito", "Ibovespa", "Volatilidade_VIX"]

# numeros do EMBI (ja documentados, 01/10) para comparar lado a lado
EMBI_REF = {
    "medias_trimestrais": dict(cyc=0.73, chol=0.09, pf=0.62, sign=0.88),
    "ultimo_mes_trimestre": dict(cyc=0.74, chol=-0.12, pf=-0.26, sign=0.81),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    dizer(f"=== Issue #9: Credito a partir de {INICIO_TRUNCADO} vs. amostra completa, lambda={LAM} fixo ===\n")

    for conv in CONVERSOES:
        csv = f"painel_core_11var_{conv}_sa.csv"
        completa = ba.rodar(csv, "Credito", ["Ibovespa"], RR11, FIN_VARS, lam_fixo=LAM)
        truncada = ba.rodar(csv, "Credito", ["Ibovespa"], RR11, FIN_VARS, lam_fixo=LAM, inicio=INICIO_TRUNCADO)

        d_tr = truncada["dates"]
        idx_comum = np.array([np.argmin(np.abs(completa["dates"] - x)) for x in d_tr])
        assert np.allclose(completa["dates"][idx_comum], d_tr), "datas da janela em comum nao bateram"

        m_completa, m_truncada = ba.metricas(completa), ba.metricas(truncada)
        dizer(f"--- {conv} ---")
        dizer(f"{'':14s} {'lambda':>7s} {'d.ancora':>8s} {'aceit.%':>8s} {'sd hiato':>8s} "
              f"{'Chol':>5s} {'PF':>5s} {'Sinal':>5s}")
        for rot, m in [("completa", m_completa), ("truncada 2008+", m_truncada)]:
            dizer(f"{rot:14s} {m['lam']:7.3f} {m['delta']:+8.2f} {m['taxa']:>8s} {m['sd_hiato']:8.2f} "
                  f"{m['r_chol']:5.2f} {m['r_pf']:5.2f} {m['r_sign']:5.2f}")

        ch_c, pf_c, sg_c = ba.contribuicoes(completa, 0)
        ch_t, pf_t, sg_t = ba.contribuicoes(truncada, 0)
        cyc_c, cyc_t = completa["BN"][idx_comum, 0], truncada["BN"][:, 0]

        c_cyc = np.corrcoef(cyc_c, cyc_t)[0, 1]
        c_chol = np.corrcoef(ch_c[idx_comum], ch_t)[0, 1]
        c_pf = np.corrcoef(pf_c[idx_comum], pf_t)[0, 1]
        c_sign = np.corrcoef(sg_c[idx_comum], sg_t)[0, 1]

        dizer("\ncorrelacao, na janela em comum (2008T1-2025T4), entre reestimar com amostra completa vs. truncada:")
        dizer(f"  hiato do PIB (BN cycle): {c_cyc:+.2f}   (EMBI: {EMBI_REF[conv]['cyc']:+.2f})")
        dizer(f"  contribuicao Cholesky:   {c_chol:+.2f}   (EMBI: {EMBI_REF[conv]['chol']:+.2f})")
        dizer(f"  contribuicao PF:         {c_pf:+.2f}   (EMBI: {EMBI_REF[conv]['pf']:+.2f})")
        dizer(f"  contribuicao Sinal:      {c_sign:+.2f}   (EMBI: {EMBI_REF[conv]['sign']:+.2f})")
        dizer("")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
        for ax, nome, sc, st in zip(axes, ["Cholesky", "Penalty Function", "Sign Restrictions"],
                                     [ch_c[idx_comum], pf_c[idx_comum], sg_c[idx_comum]], [ch_t, pf_t, sg_t]):
            ax.plot(d_tr, sc, color="tab:blue", label="estimado na amostra completa (2003+)")
            ax.plot(d_tr, st, color="tab:red", ls="--", label="estimado na amostra truncada (2008+)")
            ax.plot(d_tr, cyc_t, "-k", lw=1.2, alpha=0.5, label="hiato do PIB (truncada)")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(nome)
            if ax is axes[0]:
                ax.legend(fontsize=7)
        fig.suptitle(f"Contribuição do choque (âncora Crédito), janela em comum 2008T1-2025T4 -- {conv.replace('_', ' ')}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/comparacao_janela_comum_{conv}.png")
        plt.close(fig)

    with open(f"{OUT}/resumo_credito_2008.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"\nPlots e resumo gravados em {OUT}/")


if __name__ == "__main__":
    main()
