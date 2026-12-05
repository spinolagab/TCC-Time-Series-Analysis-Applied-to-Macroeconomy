"""
Reproduz o conteudo da Figura 7 do artigo: quanto o choque financeiro
contribuiu para a MUDANCA do hiato do produto entre 2002Q1 e 2005Q4,
segundo os 3 metodos de identificacao, usando toda a distribuicao a
posteriori (nao so o ponto estimado).

Nao reaproveita Plotting_scripts/Figure_7.py e Table_1.py -- esses dois
scripts legados (parte do material "TraduçãoPy" ainda nao revisado) usam
`shares_PF` onde deveriam usar `shares_sign` em alguns trechos, e limitam a
Tabela 1 aos 3 primeiros alvos em vez dos 4 usados aqui. Em vez de herdar
esses problemas, este arquivo reimplementa a logica do zero, corretamente.

O artigo distingue DOIS pontos por metodo (legenda da Figura 7):
  - "Point Estimate" (preto)  -> Cholesky/Penalty: moda posterior (sem
    incerteza dos parametros); Sign: media das 1000 rotacoes admissiveis
    calculada NA moda posterior (o mesmo que Figuras 6/8 usam).
  - "Point Estimate Under Absolute Loss" (vermelho) -> toda a distribuicao
    a posteriori (parametros + identificacao), sorteio que minimiza a perda
    absoluta de Inoue & Kilian (2021) sobre a IRF do choque financeiro.
Os dois exigem fontes diferentes: o primeiro nao precisa dos sorteios
posteriores completos (so BN_BVAR_Fshock na moda); o segundo precisa de
generate_posterior_IRF_shares.

IMPORTANTE (definir ANTES de importar numpy/scipy): as variaveis de
ambiente abaixo limitam o BLAS a 1 thread por processo, para que o
paralelismo entre processos (n_workers>1) nao dispute nucleos com threads
internas do BLAS.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_func"))
from generate_posterior_IRF_shares import generate_posterior_IRF_shares  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from absolute_loss import absolute_loss  # noqa: E402
from plot_bounds import plot_bounds  # noqa: E402

from GenerateBasicResults import GenerateBasicResults  # noqa: E402

_TARGETS = np.array([0, 14, 20, 21])  # PIB, House Prices, Credit, S&P500 (mesma ordem do resto do projeto)


def _build_y_and_lambda():
    """Reaproveita GenerateBasicResults so para montar y e o lambda otimo,
    sem rodar de novo Choleski/PF/Cross-Correlations (que nao sao usados
    aqui)."""
    r = GenerateBasicResults("0", "0")
    return r["y"], r["lambda"], r["dates"]


def _mode_point_estimates(y, p, lambda_opt, i_start, i_end, n_sign_draws, sign_seed):
    """'Point Estimate' (ponto preto) do artigo: na moda posterior, sem
    incerteza dos parametros -- so a incerteza de identificacao entra
    (via a media das rotacoes Sign+Narrative)."""
    out = {}

    for nome, metodo in [("chol", "Choleski"), ("pf", "Penalty_Function")]:
        _, _, _, _, _, _ = (None,) * 6
        _, shares_mode_helper = generate_posterior_IRF_shares(
            y, p, lambda_opt, 1, 20, metodo, seed=0, verbose=False,
        )
        mode = shares_mode_helper["mode"]
        out[nome] = float(mode[i_end] - mode[i_start])

    A0_MT, Info_decom, shock_decom, IRF, FEVD, Cross_Correl = (None,) * 6
    _, _, shock_decom_sign, _, _, _ = BN_BVAR_Fshock(
        y, p, lambda_opt, 1, _TARGETS, "Decomposition", "FRS_Sign_Narrative",
        n_sign_draws=n_sign_draws, sign_seed=sign_seed,
    )
    cycle_mean = shock_decom_sign["cycle"][:, 0, 0, :].mean(axis=1)  # media sobre as rotacoes
    out["sign"] = float(cycle_mean[i_end] - cycle_mean[i_start])
    return out


def run_figure7(y, p, lambda_opt, dates, output_dir="Plots",
                 n_posterior_draws=1000, nhor=40, n_reweight=1000, seed=0,
                 n_workers=1, n_sign_draws_mode=1000):
    os.makedirs(output_dir, exist_ok=True)
    dates = np.asarray(dates)

    ind_start, ind_end = 2002.0, 2005.75
    i_start = int(np.where(dates == ind_start)[0][0])
    i_end = int(np.where(dates == ind_end)[0][0])

    print("[Figura 7] calculando 'Point Estimate' na moda posterior "
          "(Cholesky/PF: moda; Sign: media das rotacoes na moda)...")
    t0 = time.time()
    ponto_moda = _mode_point_estimates(
        y, p, lambda_opt, i_start, i_end,
        n_sign_draws=n_sign_draws_mode, sign_seed=seed,
    )
    print(f"[Figura 7] Point Estimate (moda) pronto em {time.time()-t0:.1f}s: "
          f"{ {k: round(v, 3) for k, v in ponto_moda.items()} }")

    resultados = {}
    for nome, metodo in [("chol", "Choleski"), ("pf", "Penalty_Function"), ("sign", "FRS_Sign_Narrative")]:
        t0 = time.time()
        IRF, shares = generate_posterior_IRF_shares(
            y, p, lambda_opt, n_posterior_draws, nhor, metodo,
            seed=seed, n_reweight=n_reweight, verbose=True, n_workers=n_workers,
        )
        print(f"[Figura 7] {metodo}: {n_posterior_draws} sorteios em {time.time()-t0:.1f}s"
              f"{f' ({n_workers} processos)' if n_workers > 1 else ''}")
        resultados[nome] = {"IRF": IRF, "shares": shares}

        # Cacheia os sorteios brutos: essa e a parte cara (horas de CPU) e o
        # resto da analise (perda absoluta, quantis, grafico) e barato.
        np.savez(
            os.path.join(output_dir, f"posterior_{nome}_{n_posterior_draws}.npz"),
            irf_posterior=IRF["posterior"],
            shares_posterior=shares["posterior"],
        )

    # "Point Estimate Under Absolute Loss" (ponto vermelho): perda absoluta
    # sobre a IRF do choque financeiro (nota de rodape 20 do artigo), usando
    # toda a distribuicao a posteriori.
    for nome in ("chol", "pf", "sign"):
        irf = resultados[nome]["IRF"]
        shares = resultados[nome]["shares"]
        shares["optimal"], shares["cred_set_68"] = absolute_loss(irf["posterior"], 0.16)
        _, shares["cred_set_95"] = absolute_loss(irf["posterior"], 0.05)

    pointwise_q = {}
    ponto_perda_absoluta = {}
    ik_68 = {}
    ik_95 = {}

    for nome in ("chol", "pf", "sign"):
        post = resultados[nome]["shares"]["posterior"]                  # (T, n_draws)
        diff_draws = post[i_end, :] - post[i_start, :]
        pointwise_q[nome] = np.quantile(diff_draws, [0.16, 0.84])

        opt = resultados[nome]["shares"]["optimal"] - 1                 # absolute_loss devolve indice 1-based
        opt = np.atleast_1d(opt)[0]
        ponto_perda_absoluta[nome] = float(diff_draws[opt])

        cs68 = np.atleast_1d(resultados[nome]["shares"]["cred_set_68"]) - 1
        cs95 = np.atleast_1d(resultados[nome]["shares"]["cred_set_95"]) - 1
        ik_68[nome] = diff_draws[cs68]
        ik_95[nome] = diff_draws[cs95]

    fig, ax = plt.subplots(figsize=(9, 6))
    nomes_eixo = {"chol": "Cholesky", "pf": "Penalty Function", "sign": "Sign Restrictions"}
    for pos, nome in enumerate(["chol", "pf", "sign"], start=1):
        plot_bounds(pointwise_q[nome], pos, ax=ax)
        ax.scatter([pos] * len(ik_95[nome]), ik_95[nome], s=80, c="b", marker="x")
        ax.scatter([pos] * len(ik_68[nome]), ik_68[nome], s=80, c="r", marker="x")
        ax.scatter(pos, ponto_moda[nome], s=150, c="k",
                   label="Point Estimate (moda)" if pos == 1 else None)
        ax.scatter(pos, ponto_perda_absoluta[nome], s=150, c="r", marker="D",
                   label="Point Estimate Under Absolute Loss" if pos == 1 else None)

    ax.axhline(0.0, color="k", linewidth=1)
    ax.set_xlim(0.5, 3.5)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([nomes_eixo[n] for n in ["chol", "pf", "sign"]])
    ax.set_ylabel("Pontos percentuais")
    ax.set_title("Contribuição do choque financeiro para a mudança do hiato\n"
                  "do produto entre 2002Q1 e 2005Q4")
    ax.legend(["Intervalo 68% pontual (linha)", "Fora do conjunto 95%",
               "Dentro do conjunto 95% (68%)", "Point Estimate (moda)",
               "Point Estimate Under Absolute Loss"], loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "Figura7_choque_financeiro_2002_2005.png"))
    plt.close(fig)

    print("\n[Figura 7] mudança na participação do choque financeiro, 2002Q1 -> 2005Q4:")
    for nome in ("chol", "pf", "sign"):
        print(f"  {nomes_eixo[nome]:18s} moda={ponto_moda[nome]:+.2f}pp  "
              f"perda_absoluta={ponto_perda_absoluta[nome]:+.2f}pp  "
              f"IC68%={np.round(pointwise_q[nome], 2)}")

    return resultados, ponto_moda, ponto_perda_absoluta


if __name__ == "__main__":
    n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    n_rw = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    y, lambda_opt, dates = _build_y_and_lambda()
    run_figure7(y, 4, lambda_opt, dates, n_posterior_draws=n_draws, n_reweight=n_rw,
                n_workers=n_workers)
