"""
Plots para o painel brasileiro. Cobre dois modos de uso de
GenerateBasicResults_BR:
  - run_identification=False: so series + ciclos BN (sem identificacao)
  - run_identification=True:  tambem a decomposicao do choque financeiro
    (equivalente a Figura 6 do artigo) e a Tabela 1 (incondicional +
    condicional aos 3 metodos), usando as decisoes de design documentadas
    em GenerateBasicResults_BR.py (Credito como ancora, sem Investment,
    janela narrativa 2008Q3-Q4).
"""
import os

import numpy as np
import matplotlib.pyplot as plt

def safe_filename(name):
    return str(name).replace(" ", "_").replace("/", "_")


def generate_plots_BR(results, output_dir="Plots"):
    os.makedirs(output_dir, exist_ok=True)

    dates = np.asarray(results["dates"])
    y = results["y"]
    variables = results["Variables"]
    BN_cycle = results["BN_cycle"]
    BN_cycle_no_finance = results.get("BN_cycle_no_finance")

    for i, var in enumerate(variables):
        plt.figure(figsize=(10, 4))
        plt.plot(dates, y[:, i])
        plt.title(f"Série temporal (BR) - {var}")
        plt.xlabel("Ano")
        plt.ylabel(var)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"serie_{i + 1}_{safe_filename(var)}.png"))
        plt.close()

    for i, var in enumerate(variables):
        plt.figure(figsize=(10, 5))
        plt.plot(dates, BN_cycle[:, i], "-r", linewidth=2, label="BVAR 11 variáveis")
        if i == 0 and BN_cycle_no_finance is not None:
            plt.plot(dates, BN_cycle_no_finance[:, 0], "-.b", linewidth=1.5,
                     label="BVAR sem variáveis financeiras")
            plt.legend()
        plt.axhline(0.0, color="k", linewidth=1)
        plt.title(f"Ciclo BN (BR) - {var}")
        plt.xlabel("Ano")
        plt.ylabel("Ciclo")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"BN_Cycle_{safe_filename(var)}.png"))
        plt.close()

    # ======================================================
    # Contribuição do choque financeiro para o hiato do PIB
    # (equivalente à Figura 6 do artigo) -- só quando
    # GenerateBasicResults_BR rodou com run_identification=True.
    # ======================================================
    shock_decom_cholesky = results.get("shock_decom_cholesky")
    shock_decom_PF = results.get("shock_decom_PF")
    shock_decom_sign = results.get("shock_decom_sign")

    if shock_decom_cholesky and shock_decom_PF and shock_decom_sign:
        financial_shock_idx = 8  # Credito -- ver GenerateBasicResults_BR.py nota (a)
        series_gdp = {
            "Cholesky": shock_decom_cholesky["cycle"][:, financial_shock_idx, 0],
            "Penalty Function": shock_decom_PF["cycle"][:, 0, 0],
            "Sign Restrictions": shock_decom_sign["cycle"][:, 0, 0],
        }

        # Sem sombreado de recessao (NBERbc usa datas do NBER americano,
        # 1945-2009 -- nao serve pro Brasil; nao temos ainda uma lista de
        # datas de recessao brasileira, ex. CODACE/FGV, para substituir)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
        for ax, (nome, serie) in zip(axes, series_gdp.items()):
            ax.bar(dates, serie, color="r", edgecolor="r", width=0.18)
            ax.plot(dates, BN_cycle[:, 0], "-k", linewidth=2)
            ax.axhline(0.0, color="k", linewidth=1)
            ax.set_xlim(dates.min(), dates.max())
            ax.set_title(nome)
        fig.suptitle("Contribuição do choque financeiro (ancorado no Crédito) "
                      "para o hiato do PIB (BR)")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "Figura6_BR_choque_financeiro_PIB.png"))
        plt.close(fig)

        # alvo adicional: Ibovespa (posicao 1 na lista de alvos [PIB, Ibovespa])
        pos_var = 9
        series_ibov = {
            "Cholesky": shock_decom_cholesky["cycle"][:, financial_shock_idx, 1],
            "Penalty Function": shock_decom_PF["cycle"][:, 0, 1],
            "Sign Restrictions": shock_decom_sign["cycle"][:, 0, 1],
        }
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
        for ax, (nome, serie) in zip(axes, series_ibov.items()):
            ax.bar(dates, serie, color="r", edgecolor="r", width=0.18)
            ax.plot(dates, BN_cycle[:, pos_var], "-k", linewidth=2)
            ax.axhline(0.0, color="k", linewidth=1)
            ax.set_xlim(dates.min(), dates.max())
            ax.set_title(nome)
        fig.suptitle("Contribuição do choque financeiro (ancorado no Crédito) "
                      "para o ciclo do Ibovespa (BR)")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "Figura8_BR_choque_financeiro_Ibovespa.png"))
        plt.close(fig)

    print(f"Gráficos salvos na pasta: {output_dir}")


def print_unconditional_correlations(results, output_dir="Plots"):
    """Usa GenerateBasicResults_BR(..., run_identification=False)."""
    variables = results["Variables"]
    fin_pos = np.atleast_1d(results["fin_target_variable_pos"]).astype(int)
    nomes_alvo = ["PIB"] + [variables[i] for i in fin_pos]

    cc = results["cross_correlation"]

    linhas = []
    linhas.append("CORRELACOES INCONDICIONAIS (BR) - PIB x variaveis financeiras")
    linhas.append("Alvos: " + ", ".join(nomes_alvo))
    linhas.append("")
    linhas.append("Contemporanea:")
    linhas.append(str(np.round(cc["unconditional_contemporaneous"], 3)))
    linhas.append("Com 4 trimestres de defasagem:")
    linhas.append(str(np.round(cc["lag_4_unconditional_Xcorrel"], 3)))

    texto = "\n".join(linhas)
    print(texto)
    with open(os.path.join(output_dir, "Correlacoes_incondicionais.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")


def print_table1_BR(results, output_dir="Plots"):
    """Usa GenerateBasicResults_BR(..., run_identification=True)."""
    variables = results["Variables"]
    fin_pos = np.atleast_1d(results["fin_target_variable_pos"]).astype(int)
    nomes_alvo = ["PIB"] + [variables[i] for i in fin_pos]

    cc_chol = results["cross_correlation_cholesky"]
    cc_pf = results["cross_correlation_PF"]
    sda = results["shock_decom_sign_all"]["cycle"]
    n_targets = sda.shape[2]
    n_draws = sda.shape[3]

    linhas = []
    linhas.append("TABELA 1 (BR) - Correlacoes cruzadas do ciclo (PIB x variaveis financeiras)")
    linhas.append("Ancora do choque financeiro: Credito. Sem restricao de Investment. "
                   "Janela narrativa: 2008Q3-2008Q4.")
    linhas.append("Alvos: " + ", ".join(nomes_alvo))
    linhas.append("")
    linhas.append("Correlacoes incondicionais (nao dependem do metodo de identificacao)")
    linhas.append("  Contemporanea:")
    linhas.append(str(np.round(cc_chol["unconditional_contemporaneous"], 3)))
    linhas.append("  Com 4 trimestres de defasagem:")
    linhas.append(str(np.round(cc_chol["lag_4_unconditional_Xcorrel"], 3)))
    linhas.append("")
    linhas.append("Correlacoes condicionais ao choque financeiro identificado (4 defasagens)")
    linhas.append("  Cholesky:")
    linhas.append(str(np.round(cc_chol["lag_4_conditional_Xcorrel"], 3)))
    linhas.append("  Penalty Function:")
    linhas.append(str(np.round(cc_pf["lag_4_conditional_Xcorrel"], 3)))
    linhas.append("")
    linhas.append(f"Sign Restrictions - % dos {n_draws} sorteios com correlacao NEGATIVA "
                   "entre o ciclo (t) e o ciclo com 4 trimestres de defasagem (t-4)")

    pct_negativo = np.full((n_targets, n_targets), np.nan)
    for ii in range(n_targets):
        for kk in range(n_targets):
            corr_por_sorteio = np.empty(n_draws)
            for jj in range(n_draws):
                x = sda[4:, 0, ii, jj]
                y_ = sda[:-4, 0, kk, jj]
                corr_por_sorteio[jj] = np.corrcoef(x, y_)[0, 1]
            pct_negativo[kk, ii] = 100 * np.mean(corr_por_sorteio < 0)

    linhas.append("  linhas = variavel em t-4, colunas = variavel em t; alvos: " + ", ".join(nomes_alvo))
    linhas.append(str(np.round(pct_negativo, 1)))

    texto = "\n".join(linhas)
    print(texto)
    with open(os.path.join(output_dir, "Tabela1_BR.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")
