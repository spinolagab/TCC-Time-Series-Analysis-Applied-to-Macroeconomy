"""
Roda o pipeline brasileiro (Beveridge-Nelson + Cholesky + Penalty Function +
Sign/Narrative) com as series dessazonalizadas (painel_core_11var_<variante>_sa.csv,
gerado por build_panel_sa.py), nas duas conversoes trimestrais, e compara
com os resultados anteriores (sem ajuste sazonal). Saidas em Plots/SA/ com o
prefixo BR_sa_<variante>_ ; nao mexe nos arquivos ja existentes em Plots/.

Uso:  python run_br_sa.py
"""
import contextlib
import io
import os
import re
import shutil
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from GenerateBasicResults_BR import GenerateBasicResults_BR  # noqa: E402
from generate_plots_BR import generate_plots_BR, print_table1_BR  # noqa: E402
import FSR_financial_shock_sign_restriction_narrative_change as fsr  # noqa: E402

OUT = "Plots/SA"
VARIANTES = ["medias_trimestrais", "ultimo_mes_trimestre"]
NOMES_BLOCOS = ["incond contemp", "incond lag4", "Cholesky cond", "PF cond", "Sign % neg"]

_hd = {}
_orig_hd = fsr.Historical_decomposition


def _captura_hd(*a, **k):
    out = _orig_hd(*a, **k)
    _hd["HD"] = out[0]
    return out


fsr.Historical_decomposition = _captura_hd


def numeros(path):
    vals = []
    for linha in open(path, encoding="utf-8"):
        if linha.strip().startswith("["):
            vals += [float(x) for x in re.findall(r"-?\d+\.\d+|-?\d+\.", linha)]
    v = np.array(vals)
    return [v[i * 4:(i + 1) * 4] for i in range(len(v) // 4)]


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    def dizer(txt=""):
        print(txt)
        linhas.append(txt)

    # ---- referencia: ciclo BN do PIB SEM ajuste sazonal (so BN, rapido) ----
    ciclo_antes = {}
    for v in VARIANTES:
        r = GenerateBasicResults_BR(v, run_identification=False)
        ciclo_antes[v] = r["BN_cycle"][:, 0]
    dates = r["dates"]

    # ---- pipeline completo COM ajuste sazonal ----
    ciclo_depois, r2_lag4, diag = {}, {}, {}
    for v in VARIANTES:
        tag = f"BR_sa_{v}"
        tmp = os.path.join(OUT, f"_tmp_{v}")
        os.makedirs(tmp, exist_ok=True)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = GenerateBasicResults_BR(v, run_identification=True, n_sign_draws=1000,
                                        sign_seed=0, seasonal_adjusted=True)
        log = buf.getvalue()
        taxa = re.findall(r"taxa de aceitacao ~([\d.]+)%", log)
        q3 = int(np.where(np.isclose(r["dates"], 2008 + 8 / 12))[0][0])
        tv = _hd["HD"].sum(axis=0)
        diag[v] = dict(taxa=taxa[-1] if taxa else "?", lam=r["lambda"],
                       mudanca_credito=tv[q3 + 1, 8] - tv[q3, 8])
        ciclo_depois[v] = r["BN_cycle"][:, 0]

        generate_plots_BR(r, output_dir=tmp)
        print_table1_BR(r, output_dir=tmp)
        for f in os.listdir(tmp):
            shutil.copy(os.path.join(tmp, f), os.path.join(OUT, f"{tag}_{f}"))
        shutil.rmtree(tmp)

    # ---- comparacao ----
    dizer("=== Ciclo BN do PIB: correlacao entre as duas conversoes ===")
    dizer(f"  sem ajuste sazonal : {np.corrcoef(ciclo_antes[VARIANTES[0]], ciclo_antes[VARIANTES[1]])[0, 1]:+.2f}")
    dizer(f"  com ajuste sazonal : {np.corrcoef(ciclo_depois[VARIANTES[0]], ciclo_depois[VARIANTES[1]])[0, 1]:+.2f}")

    dizer("\n=== Tabela 1 (BR): diferenca maxima |media - ultimo mes| por bloco ===")
    dizer(f"  {'bloco':16s} {'sem ajuste':>11s} {'com ajuste':>11s}")
    a_m = numeros("Plots/BR_medias_trimestrais_Tabela1_BR.txt")
    a_u = numeros("Plots/BR_ultimo_mes_trimestre_Tabela1_BR.txt")
    d_m = numeros(f"{OUT}/BR_sa_medias_trimestrais_Tabela1_BR.txt")
    d_u = numeros(f"{OUT}/BR_sa_ultimo_mes_trimestre_Tabela1_BR.txt")
    for i, n in enumerate(NOMES_BLOCOS):
        dizer(f"  {n:16s} {np.abs(a_m[i] - a_u[i]).max():11.3f} {np.abs(d_m[i] - d_u[i]).max():11.3f}")
    dizer(f"  (referencia EUA, ultimo mes vs oficial: incond <= 0,07 ; Cholesky cond <= 0,14 ; Sign % <= 5,9)")
    dizer(f"\n  autocorr 4 trimestres do hiato do PIB: sem ajuste media={a_m[1][0]:+.2f} ultimo={a_u[1][0]:+.2f}"
          f" | com ajuste media={d_m[1][0]:+.2f} ultimo={d_u[1][0]:+.2f}")
    dizer(f"  corr contemporanea PIB x Ibovespa    : sem ajuste media={a_m[0][1]:+.2f} ultimo={a_u[0][1]:+.2f}"
          f" | com ajuste media={d_m[0][1]:+.2f} ultimo={d_u[0][1]:+.2f}")

    dizer("\n=== Restricao narrativa (Credito, 2008T3 -> 2008T4), com ajuste sazonal ===")
    for v in VARIANTES:
        d = diag[v]
        dizer(f"  {v:22s} lambda={d['lam']:.3f}  mudanca do Credito={d['mudanca_credito']:+.3f}  aceitacao={d['taxa']}%")

    dizer("\n=== Ciclo BN do PIB (com ajuste): 3 menores e 3 maiores valores ===")
    for v in VARIANTES:
        c = ciclo_depois[v]
        idx_min, idx_max = np.argsort(c)[:3], np.argsort(c)[::-1][:3]
        f = lambda i: f"{dates[i]:.2f}:{c[i]:+.1f}"  # noqa: E731
        dizer(f"  {v:22s} min {[f(i) for i in idx_min]}  max {[f(i) for i in idx_max]}")

    # ---- grafico antes/depois ----
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for ax, titulo, c in [(axes[0], "Sem ajuste sazonal", ciclo_antes),
                          (axes[1], "Com ajuste sazonal (STL)", ciclo_depois)]:
        ax.plot(dates, c[VARIANTES[0]], "-r", lw=2, label="média trimestral")
        ax.plot(dates, c[VARIANTES[1]], "-.b", lw=1.5, label="último mês do trimestre")
        ax.axhline(0, color="k", lw=1)
        ax.set_title(f"Ciclo BN do PIB (BR) - {titulo}")
        ax.set_ylabel("Ciclo")
        ax.legend(loc="lower left")
    axes[1].set_xlabel("Ano")
    fig.tight_layout()
    fig.savefig(f"{OUT}/Comparacao_BN_PIB_antes_depois_sazonal.png")
    plt.close(fig)

    with open(f"{OUT}/resumo_sazonal.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


if __name__ == "__main__":
    main()
