import os
import sys

import numpy as np
import matplotlib.pyplot as plt

_FUNC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_func")
if _FUNC_DIR not in sys.path:
    sys.path.insert(0, _FUNC_DIR)
from NBERbc import NBERbc  # noqa: E402  (sombreado das recessoes do NBER)


def safe_filename(name):
    return (
        str(name)
        .replace(" ", "_")
        .replace("&", "and")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("%", "pct")
    )


def generate_plots(results, output_dir="Plots"):
    os.makedirs(output_dir, exist_ok=True)

    # dates ja vem alinhado 1-para-1 com as linhas de y / BN_cycle (189 obs)
    dates = np.asarray(results["dates"])
    y = results["y"]
    variables = results["Variables"]
    IRF = results["IRF"]
    FEVD_chol = results["FEVD_chol"]
    FEVD_PF = results["FEVD_PF"]
    BN_cycle = results["BN_cycle"]
    BN_cycle_no_finance = results.get("BN_cycle_no_finance")
    fin_pos = results.get("fin_target_variable_pos", [])

    # ======================================================
    # 1. Séries econômicas
    # ======================================================
    for i, var in enumerate(variables):
        plt.figure(figsize=(10, 4))
        plt.plot(dates, y[:, i])
        plt.title(f"Série temporal - {var}")
        plt.xlabel("Ano")
        plt.ylabel(var)
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"serie_{i + 1}_{safe_filename(var)}.png")
        )
        plt.close()

    # ======================================================
    # 2. IRF - Cholesky
    # ======================================================
    if 1 in IRF:
        plt.figure(figsize=(10, 5))
        plt.plot(IRF[1].T)
        plt.title("Funções de Resposta ao Impulso - Cholesky")
        plt.xlabel("Horizonte")
        plt.ylabel("Resposta")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "IRF_Cholesky.png"))
        plt.close()

    # ======================================================
    # 3. IRF - Penalty Function
    # ======================================================
    if 2 in IRF:
        plt.figure(figsize=(10, 5))
        plt.plot(IRF[2].T)
        plt.title("Funções de Resposta ao Impulso - Penalty Function")
        plt.xlabel("Horizonte")
        plt.ylabel("Resposta")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "IRF_Penalty_Function.png"))
        plt.close()

    # ======================================================
    # 4. FEVD - Cholesky
    # ======================================================
    plt.figure(figsize=(10, 5))
    plt.plot(FEVD_chol.T)
    plt.title("FEVD - Cholesky")
    plt.xlabel("Horizonte")
    plt.ylabel("Percentual da variância explicada")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "FEVD_Cholesky.png"))
    plt.close()

    # ======================================================
    # 5. FEVD - Penalty Function
    # ======================================================
    plt.figure(figsize=(10, 5))
    plt.plot(FEVD_PF.T)
    plt.title("FEVD - Penalty Function")
    plt.xlabel("Horizonte")
    plt.ylabel("Percentual da variância explicada")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "FEVD_Penalty_Function.png"))
    plt.close()

    # ======================================================
    # 6. Ciclo BN - Real GDP (output gap)
    # ======================================================
    plt.figure(figsize=(10, 5))
    plt.plot(dates, BN_cycle[:, 0], "-r", linewidth=2, label="BVAR 23 variáveis")
    if BN_cycle_no_finance is not None:
        plt.plot(dates, BN_cycle_no_finance[:, 0], "-.b", linewidth=1.5,
                 label="BVAR sem variáveis financeiras")
        plt.legend()
    plt.axhline(0.0, color="k", linewidth=1)
    plt.title("Ciclo BN - Real GDP (hiato do produto)")
    plt.xlabel("Ano")
    plt.ylabel("Ciclo")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "BN_Cycle_Real_GDP.png"))
    plt.close()

    # ======================================================
    # 7. Ciclos BN das variáveis financeiras alvo
    # ======================================================
    for pos in np.atleast_1d(fin_pos):
        pos = int(pos)
        nome = variables[pos] if pos < len(variables) else f"var {pos}"
        plt.figure(figsize=(10, 5))
        plt.plot(dates, BN_cycle[:, pos], "-r", linewidth=2)
        plt.axhline(0.0, color="k", linewidth=1)
        plt.title(f"Ciclo BN - {nome}")
        plt.xlabel("Ano")
        plt.ylabel("Ciclo")
        plt.tight_layout()
        plt.savefig(os.path.join(
            output_dir, f"BN_Cycle_{safe_filename(nome)}.png"))
        plt.close()

    # ======================================================
    # 8-9. Contribuição do choque financeiro (Figuras 6 e 8 do artigo) --
    # so quando structural_decomposition='1' foi usado em GenerateBasicResults
    # ======================================================
    shock_decom_cholesky = results.get("shock_decom_cholesky")
    shock_decom_PF = results.get("shock_decom_PF")
    shock_decom_sign = results.get("shock_decom_sign")

    if shock_decom_cholesky and shock_decom_PF and shock_decom_sign:
        # shock de cada metodo que representa o "choque financeiro":
        #   Cholesky -> indice 15 (EBP, na ordem das variaveis/choques)
        #   Penalty Function e Sign+Narrative -> indice 0 (por construcao)
        series_gdp = {
            "Cholesky": shock_decom_cholesky["cycle"][:, 15, 0],
            "Penalty Function": shock_decom_PF["cycle"][:, 0, 0],
            "Sign Restrictions": shock_decom_sign["cycle"][:, 0, 0],
        }

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
        for ax, (nome, serie) in zip(axes, series_gdp.items()):
            NBERbc(dates, BN_cycle[:, 0], ["-"], [2], ["k"], ax=ax)
            ax.bar(dates, serie, color="r", edgecolor="r", width=0.18)
            ax.plot(dates, BN_cycle[:, 0], "-k", linewidth=2)
            ax.axhline(0.0, color="k", linewidth=1)
            ax.set_title(nome)
        fig.suptitle("Contribuição do choque financeiro para o hiato do produto")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "Figura6_choque_financeiro_GDP.png"))
        plt.close(fig)

        # target 1 = house prices, target 2 = credit (posicoes de
        # fin_target_variable_pos em GenerateBasicResults.py)
        for alvo_idx, alvo_nome in [(1, "House_Prices"), (2, "Credit")]:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
            pos_var = int(np.atleast_1d(fin_pos)[alvo_idx - 1])
            series = {
                "Cholesky": shock_decom_cholesky["cycle"][:, 15, alvo_idx],
                "Penalty Function": shock_decom_PF["cycle"][:, 0, alvo_idx],
                "Sign Restrictions": shock_decom_sign["cycle"][:, 0, alvo_idx],
            }
            for ax, (nome, serie) in zip(axes, series.items()):
                NBERbc(dates, BN_cycle[:, pos_var], ["-"], [2], ["k"], ax=ax)
                ax.bar(dates, serie, color="r", edgecolor="r", width=0.18)
                ax.plot(dates, BN_cycle[:, pos_var], "-k", linewidth=2)
                ax.axhline(0.0, color="k", linewidth=1)
                ax.set_title(nome)
            fig.suptitle(f"Contribuição do choque financeiro para o ciclo — {alvo_nome}")
            fig.tight_layout()
            fig.savefig(os.path.join(output_dir, f"Figura8_choque_financeiro_{alvo_nome}.png"))
            plt.close(fig)

    print(f"Gráficos salvos na pasta: {output_dir}")


def print_table1(results, output_dir="Plots"):
    """
    Reproduz o conteudo numerico da Tabela 1 do artigo: correlacoes cruzadas
    (contemporanea e com 4 defasagens) condicionais e incondicionais entre o
    hiato do produto e os ciclos das 3 variaveis financeiras-alvo, para os 3
    metodos de identificacao. So funciona com structural_decomposition='1'.

    Reescrita aqui (em vez de usar Plotting_scripts/Table_1.py) porque esse
    script legado so olha os 3 primeiros alvos com indices fixos -- aqui
    usamos os 4 alvos (PIB + 3 financeiras) e os nomes de fato.
    """
    if "shock_decom_sign_all" not in results:
        print("print_table1: rode com structural_decomposition='1' para ter esses dados.")
        return

    variables = results["Variables"]
    fin_pos = np.atleast_1d(results["fin_target_variable_pos"]).astype(int)
    nomes_alvo = ["Real GDP"] + [variables[i] for i in fin_pos]

    cc_chol = results["cross_correlation_cholesky"]
    cc_pf = results["cross_correlation_PF"]
    sda = results["shock_decom_sign_all"]["cycle"]     # (T, N, n_targets, n_draws)
    n_targets = sda.shape[2]
    n_draws = sda.shape[3]

    linhas = []
    linhas.append("TABELA 1 - Correlacoes cruzadas do ciclo (PIB x variaveis financeiras)")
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
                y = sda[:-4, 0, kk, jj]
                corr_por_sorteio[jj] = np.corrcoef(x, y)[0, 1]
            pct_negativo[kk, ii] = 100 * np.mean(corr_por_sorteio < 0)

    linhas.append("  linhas = variavel em t-4, colunas = variavel em t; alvos: " + ", ".join(nomes_alvo))
    linhas.append(str(np.round(pct_negativo, 1)))

    texto = "\n".join(linhas)
    print(texto)
    with open(os.path.join(output_dir, "Tabela1.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")