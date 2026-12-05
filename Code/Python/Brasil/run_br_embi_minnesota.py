"""
Testa a tese de que a instabilidade de Cholesky/Penalty Function entre a
amostra completa (2003T1+) e a truncada (2008T1+, ver run_br_embi_2008.py) e
efeito do prior de Minnesota interagindo com o tamanho da amostra: se apertar
lambda (mais shrinkage) aproxima as duas estimacoes SEM o hiato desaparecer,
sustenta a tese; se so aproxima a custa do hiato colapsar (VAR degenerado),
a tese nao se sustenta como explicacao principal.

Reusa br_ancora.rodar (mesmo 'inicio' de run_br_embi_2008.py). Nao altera
nenhum arquivo existente; saida so em Plots/EMBI_2008/minnesota_lambda.txt
e no console.

Uso:  python run_br_embi_minnesota.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

CONVERSOES = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAMBDAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
INICIO_TRUNCADO = "2008-01-01"


def main():
    linhas = []

    def dizer(t=""):
        print(t)
        linhas.append(t)

    dizer("=== Teste do prior de Minnesota: lambda estabiliza Cholesky/PF entre amostra completa e truncada (2008+)? ===\n")

    for conv in CONVERSOES:
        csv = f"painel_core_12var_{conv}_sa.csv"
        dizer(f"--- {conv} ---")
        dizer(f"{'lambda':>7s} {'sd hiato (compl.)':>18s} {'sd hiato (trunc.)':>18s} {'corr Chol':>10s} {'corr PF':>8s} {'corr Sinal':>11s}")
        for lam in LAMBDAS:
            completa = ba.rodar(csv, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=lam)
            truncada = ba.rodar(csv, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=lam, inicio=INICIO_TRUNCADO)

            d_tr = truncada["dates"]
            idx_comum = np.array([np.argmin(np.abs(completa["dates"] - x)) for x in d_tr])

            ch_c, pf_c, sg_c = ba.contribuicoes(completa, 0)
            ch_t, pf_t, sg_t = ba.contribuicoes(truncada, 0)
            sd_c, sd_t = completa["BN"][:, 0].std(), truncada["BN"][:, 0].std()

            c_chol = np.corrcoef(ch_c[idx_comum], ch_t)[0, 1]
            c_pf = np.corrcoef(pf_c[idx_comum], pf_t)[0, 1]
            c_sign = np.corrcoef(sg_c[idx_comum], sg_t)[0, 1]
            dizer(f"{lam:7.2f} {sd_c:18.3f} {sd_t:18.3f} {c_chol:+10.2f} {c_pf:+8.2f} {c_sign:+11.2f}")
        dizer("")

    with open("Plots/EMBI_2008/minnesota_lambda.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("Resumo gravado em Plots/EMBI_2008/minnesota_lambda.txt")


if __name__ == "__main__":
    main()
