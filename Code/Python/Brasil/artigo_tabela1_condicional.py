"""
Analogo brasileiro da Tabela 1 de Berger, Richter e Wong (2022): correlacao entre o ciclo de credito
defasado em quatro trimestres e o hiato do PIB, incondicional e condicional ao choque financeiro.

BRW (EUA): incondicional contemporanea 0,32; incondicional credito(t-4) x hiato(t) 0,01; condicional
Cholesky -0,69; penalidade -0,72; restricao de sinal: 82,3% das rotacoes com correlacao negativa.

Mesmo calculo do codigo original:
  - Cholesky e penalidade: correlacoes implicitas no BVAR (opcao 'Cross_Correlations' de BN_BVAR_Fshock),
    incondicionais e condicionais ao choque identificado;
  - restricao de sinal: % das rotacoes admissiveis em que a correlacao entre a contribuicao do choque ao
    ciclo de credito em t-4 e ao hiato em t e negativa (como em generate_plots.print_table1).

Especificacoes: principal (Credito como ancora, 11 variaveis -- aqui o credito e a propria ancora) e
EMBI+ como ancora (12 variaveis, o analogo mais limpo do EBP, com o credito como variavel separada);
amostra completa e ate 2019T4 (mesmas quebras da principal); lambda 0,05 e o otimo da verossimilhanca
marginal de cada painel e amostra.

Saida nova: Plots/Artigo_v5/tabela1_condicional.csv.  Uso:  python artigo_tabela1_condicional.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import br_ancora as ba  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")
FIM = "2019-12-01"


def quieto(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def pct_sinal_negativo(sign_all, i_hiato=0, i_cred=1):
    """% das rotacoes com corr(contribuicao ao credito em t-4, contribuicao ao hiato em t) < 0."""
    c = np.asarray(sign_all["cycle"])  # (T, choque, alvo, rotacao)
    r = [np.corrcoef(c[4:, 0, i_hiato, j], c[:-4, 0, i_cred, j])[0, 1] for j in range(c.shape[3])]
    r = np.asarray(r)
    r = r[np.isfinite(r)]
    return 100 * np.mean(r < 0), len(r)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    linhas = []
    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        csv11, csv12 = f"painel_core_11var_{conv}_sa.csv", f"painel_core_12var_{conv}_sa.csv"
        q = ba.detectar_quebras(csv11)
        for amostra, kw in [("completa", {}), ("ate 2019T4", dict(quebras=q, fim=FIM))]:
            # especificacao principal: Credito e ancora e variavel de credito ao mesmo tempo
            _, var, _, _, y = quieto(ba.preparar, csv11, **kw)
            a = c = var.index("Credito")
            for lam in (0.05, vm.otimo(*vm.montar(y))):
                ch = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0, c]), "Decomposition", "Cross_Correlations", "Choleski",
                                    financial_shock_idx=a)[5]
                pf = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0, c]), "Decomposition", "Cross_Correlations",
                                    "Penalty_Function", financial_shock_idx=a, pf_second_idx=None)[5]
                linhas.append(dict(conv=conv, amostra=amostra, ancora="Credito (11 var.)", lam=lam,
                                   incond_contemp=ch["unconditional_contemporaneous"][1, 0],
                                   incond_lag4=ch["lag_4_unconditional_Xcorrel"][1, 0],
                                   cond_cholesky=ch["lag_4_conditional_Xcorrel"][1, 0],
                                   cond_penalidade=pf["lag_4_conditional_Xcorrel"][1, 0],
                                   sinal_pct_neg=np.nan, sinal_n=np.nan))
                print(linhas[-1], flush=True)
            # EMBI+ como ancora: credito e alvo separado (tg = PIB, Credito, Ibovespa)
            _, var12, _, _, y12 = quieto(ba.preparar, csv12, **kw)
            for lam in (0.05, vm.otimo(*vm.montar(y12))):
                res = quieto(ba.rodar, csv12, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=lam, **kw)
                pneg, n = (np.nan, 0) if res["taxa"] == "inviável" else pct_sinal_negativo(res["sign_all"])
                linhas.append(dict(conv=conv, amostra=amostra, ancora="EMBI+ (12 var.)", lam=lam,
                                   incond_contemp=res["cc_chol"]["unconditional_contemporaneous"][1, 0],
                                   incond_lag4=res["cc_chol"]["lag_4_unconditional_Xcorrel"][1, 0],
                                   cond_cholesky=res["cc_chol"]["lag_4_conditional_Xcorrel"][1, 0],
                                   cond_penalidade=res["cc_pf"]["lag_4_conditional_Xcorrel"][1, 0],
                                   sinal_pct_neg=pneg, sinal_n=n, sinal_aceitacao=res["taxa"]))
                print(linhas[-1], flush=True)
    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(OUT, "tabela1_condicional.csv"), index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:+.2f}".format):
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
