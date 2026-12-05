"""
Item 2 do roteiro de validacao (01/10): reestima a ancora EMBI comecando em
2008T1 em vez de 2003T1, para isolar o efeito da queda quase monotonica do
EMBI em 2003-2008 (normalizacao do risco-pais pos-2002, nao um choque) sobre
a identificacao do choque financeiro -- achado visual registrado na memoria
do projeto (ver Comparacao_evolucao_ancora.png e EMBI_serie_e_ciclo.png da
amostra completa).

Compara, na MESMA configuracao 12var_embi (lambda=0,05 fixo, como no estagio
anterior) e nas duas conversoes:
  A) amostra completa 2003T1-2024T2 (reproduz o estagio anterior)
  B) amostra truncada  2008T1-2024T2 (nova)
e mede, na JANELA EM COMUM (2008T1-2024T2), se a identificacao muda so por
reestimar o BVAR inteiro numa amostra mais curta -- separado do fato trivial
de que o bloco negativo pre-2008 deixa de existir quando esses trimestres
nem entram na amostra.

Nao altera nenhum arquivo existente (br_ancora.py so ganhou um parametro novo,
'inicio', com default None que preserva o comportamento anterior). Saidas em
Plots/EMBI_2008/ (pasta nova); Plots/EMBI/ continua intacto.

Uso:  python run_br_embi_2008.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

OUT = "Plots/EMBI_2008"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAM = 0.05
INICIO_TRUNCADO = "2008-01-01"


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    dizer(f"=== Item 2: EMBI a partir de {INICIO_TRUNCADO} vs. amostra completa (2003T1-2024T2), lambda={LAM} fixo ===\n")

    for conv in CONVERSOES:
        csv = f"painel_core_12var_{conv}_sa.csv"
        completa = ba.rodar(csv, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=LAM)
        truncada = ba.rodar(csv, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=LAM, inicio=INICIO_TRUNCADO)

        ba.figuras(completa, OUT, f"completa_{conv}", f"EMBI, amostra completa, {conv.replace('_', ' ')}, λ={LAM}")
        ba.figuras(truncada, OUT, f"truncada2008_{conv}", f"EMBI, amostra 2008T1+, {conv.replace('_', ' ')}, λ={LAM}")

        # janela em comum: datas da amostra truncada, localizadas na completa
        d_tr = truncada["dates"]
        idx_comum = np.array([np.argmin(np.abs(completa["dates"] - x)) for x in d_tr])
        assert np.allclose(completa["dates"][idx_comum], d_tr), "datas da janela em comum nao bateram"

        m_completa, m_truncada = ba.metricas(completa), ba.metricas(truncada)
        dizer(f"--- {conv} ---")
        dizer(f"{'':14s} {'lambda':>7s} {'d.ancora':>8s} {'aceit.%':>8s} {'sd hiato':>8s} "
              f"{'Chol':>5s} {'PF':>5s} {'Sinal':>5s}  {'c(C,PF)':>7s} {'c(C,S)':>7s} {'c(PF,S)':>7s}")
        for rot, m in [("completa", m_completa), ("truncada 2008+", m_truncada)]:
            dizer(f"{rot:14s} {m['lam']:7.3f} {m['delta']:+8.2f} {m['taxa']:>8s} {m['sd_hiato']:8.2f} "
                  f"{m['r_chol']:5.2f} {m['r_pf']:5.2f} {m['r_sign']:5.2f}  "
                  f"{m['c_chol_pf']:+7.2f} {m['c_chol_sign']:+7.2f} {m['c_pf_sign']:+7.2f}")

        ch_c, pf_c, sg_c = ba.contribuicoes(completa, 0)
        ch_t, pf_t, sg_t = ba.contribuicoes(truncada, 0)
        cyc_c, cyc_t = completa["BN"][idx_comum, 0], truncada["BN"][:, 0]

        dizer("\ncorrelacao, na janela em comum (2008T1-2024T2), entre reestimar com amostra completa vs. truncada:")
        dizer(f"  hiato do PIB (BN cycle): {np.corrcoef(cyc_c, cyc_t)[0, 1]:+.2f}")
        dizer(f"  contribuicao Cholesky:   {np.corrcoef(ch_c[idx_comum], ch_t)[0, 1]:+.2f}")
        dizer(f"  contribuicao PF:         {np.corrcoef(pf_c[idx_comum], pf_t)[0, 1]:+.2f}")
        dizer(f"  contribuicao Sinal:      {np.corrcoef(sg_c[idx_comum], sg_t)[0, 1]:+.2f}")
        dizer("")

        # figura de comparacao na janela em comum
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
        fig.suptitle(f"Contribuição do choque (âncora EMBI), janela em comum 2008T1-2024T2 -- {conv.replace('_', ' ')}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/comparacao_janela_comum_{conv}.png")
        plt.close(fig)

    with open(f"{OUT}/resumo_embi_2008.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"\nPlots e resumo gravados em {OUT}/")


if __name__ == "__main__":
    main()
