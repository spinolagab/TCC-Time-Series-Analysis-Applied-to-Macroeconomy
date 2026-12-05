"""
Issue #10: testa os termos de troca COM restricao de sinal negativa (em vez
de sem restricao, ja testado em run_br_termos_de_troca.py). Reaproveita os
paineis ja construidos (build_panel_tt.py). Compara contra os dois cenarios
que ja temos: sem termos de troca, e com termos de troca sem restricao.

Nao altera nenhum arquivo existente; saidas novas em Plots/TermosDeTroca/
(arquivos com sufixo '_restrito').

Uso:  python run_br_termos_de_troca_restrito.py
"""
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR11, RR12, FIN12  # noqa: E402

OUT = "Plots/TermosDeTroca"
CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAM = 0.05

RR12_TT_0 = dict(RR11, Termos_de_Troca=0)
RR13_TT_0 = dict(RR12, Termos_de_Troca=0)
RR12_TT_NEG = dict(RR11, Termos_de_Troca=-1)
RR13_TT_NEG = dict(RR12, Termos_de_Troca=-1)

CONFIGS = {
    "credito": dict(csv_sufixo="_comTT", anchor="Credito", targets=["Ibovespa"], rr0=RR12_TT_0, rr1=RR12_TT_NEG,
                     fin_vars=["Credito", "Ibovespa", "Volatilidade_VIX"], n=12),
    "embi": dict(csv_sufixo="_comTT", anchor="EMBI", targets=["Credito", "Ibovespa"], rr0=RR13_TT_0, rr1=RR13_TT_NEG,
                 fin_vars=FIN12, n=13),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    dizer(f"=== Issue #10: termos de troca com restricao de sinal negativa, lambda={LAM} fixo ===\n")

    for conv in CONVERSOES:
        dizer(f"=== {conv} ===")
        for nome, c in CONFIGS.items():
            csv = f"painel_core_{c['n']}var_{conv}{c['csv_sufixo']}_sa.csv"

            # variacao real dos termos de troca na janela narrativa 2008T3-T4 (risco de inviabilidade)
            painel_chk, var_chk, dt_chk, _, y_chk = ba.preparar(csv)
            i3 = int(painel_chk.index[dt_chk == __import__("pandas").Timestamp("2008-09-01")][0])
            i4 = i3 + 1
            idx_tt = var_chk.index("Termos_de_Troca")
            delta_tt = y_chk[i4, idx_tt] - y_chk[i3, idx_tt]
            dizer(f"\nâncora {nome}: variação dos termos de troca 2008T3->T4 = {delta_tt:+.2f} "
                  f"({'cai, restrição deve funcionar' if delta_tt < 0 else 'sobe, restrição pode ficar inviável'})")

            sem_restricao = ba.rodar(csv, c["anchor"], c["targets"], c["rr0"], c["fin_vars"], lam_fixo=LAM)
            com_restricao = ba.rodar(csv, c["anchor"], c["targets"], c["rr1"], c["fin_vars"], lam_fixo=LAM)

            m0, m1 = ba.metricas(sem_restricao), ba.metricas(com_restricao)
            dizer(f"{'':20s} {'aceit.%':>8s} {'sd hiato':>8s} {'Chol':>5s} {'PF':>5s} {'Sinal':>5s}")
            for rot, m in [("TT sem restrição", m0), ("TT com restrição", m1)]:
                dizer(f"{rot:20s} {m['taxa']:>8s} {m['sd_hiato']:8.2f} {m['r_chol']:5.2f} {m['r_pf']:5.2f} {m['r_sign']:5.2f}")

            ch0, pf0, sg0 = ba.contribuicoes(sem_restricao, 0)
            ch1, pf1, sg1 = ba.contribuicoes(com_restricao, 0)
            c_sign = np.corrcoef(sg0, sg1)[0, 1] if not np.isnan(sg1).all() else float("nan")
            dizer(f"correlação Sign+Narrative, sem-vs-com restrição: {c_sign:+.3f} "
                  f"(Cholesky e PF não leem essa restrição, não mudam)")

            fig, ax = plt.subplots(figsize=(10, 4.5))
            d = sem_restricao["dates"]
            ax.plot(d, sem_restricao["BN"][:, 0], "-k", lw=1.2, alpha=0.4, label="hiato do PIB")
            ax.plot(d, sg0, color="tab:gray", label="Sign+Narrative, TT sem restrição")
            ax.plot(d, sg1, color="tab:purple", ls="--", label="Sign+Narrative, TT com restrição")
            ax.axhline(0, color="k", lw=0.8)
            ax.legend(fontsize=7)
            ax.set_title(f"Âncora {nome}: termos de troca com vs. sem restrição de sinal -- {conv.replace('_', ' ')}")
            fig.tight_layout()
            fig.savefig(f"{OUT}/TT_restrito_vs_irrestrito_{nome}_{conv}.png")
            plt.close(fig)
        dizer("")

    with open(f"{OUT}/resumo_tt_restrito.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"Plots e resumo gravados em {OUT}/")


if __name__ == "__main__":
    main()
