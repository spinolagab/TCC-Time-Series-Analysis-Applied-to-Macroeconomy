"""
Robustez ao ajuste de quebra de media (decisao de 18/10/2026, combinada antes de rodar).

Entre as amostras ate 2024T2 e ate 2025T4, so PIB e M1 mudam de decisao de quebra. Em vez de
deixar cada amostra decidir (versao "atual"), fixa-se o conjunto completo de quebras (variaveis e
datas) e aplica-se igual a todas as especificacoes:
  regra A -- quebras detectadas na amostra completa (2003T1-2025T4): PIB sem ajuste, M1 em 2021T1
  regra B -- quebras detectadas na amostra ate 2024T2: PIB em 2020T3, M1 sem ajuste

Lista fixa do que se compara (definida antes de rodar):
  1. direcao dos contrafactuais pontuais da especificacao principal (Credito, 11 var., lambda 0,05)
  2. intervalos de 68% do posterior (amostrador dos autores, 1000 sorteios)
  3. correlacao Brasil x EUA (contemporanea, defasagens +1 e -4), lambda 0,05
  4. aderencia ao CODACE (concordancia de fase, hiato medio e vale em 2014-2016)
  5. restricao de sinal + narrativa (EMBI, 12 var.)
  6. checagem 2015-2016 (parcela do choque no vale do hiato)

Saidas novas em Plots/Robustez_quebras/. Uso:  python robustez_quebras.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import invwishart  # noqa: E402

import br_ancora as ba  # noqa: E402
import posterior_contrafactuais as pc  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from concordancia_br_eua import concordancia, em_recessao, REC_BR, JANELA, _TRAD  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Robustez_quebras")
LAM = 0.05
JAN = {"2003T1-2005T4": ("2003Q1", "2005Q4"), "2008T2-2009T1": ("2008Q2", "2009Q1"),
       "2003T3-2008T3": ("2003Q3", "2008Q3")}
SINAL_EUA = {"2003T1-2005T4": 1, "2008T2-2009T1": -1}


def silencioso(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def delta(serie, per, jan):
    a, b = JAN[jan]
    return float(serie[per.get_loc(pd.Period(b, freq="Q"))] - serie[per.get_loc(pd.Period(a, freq="Q"))])


def rodar_regra(nome, conv, quebras, eua, rng, lam=LAM, lam_sinal=None, fim=None):
    csv11, csv12 = f"painel_core_11var_{conv}_sa.csv", f"painel_core_12var_{conv}_sa.csv"
    lam_sinal = lam if lam_sinal is None else lam_sinal
    r = dict(regra=nome, conv=conv, lam=lam, lam_sinal=lam_sinal)
    _, var, _, dates, y = silencioso(ba.preparar, csv11, fim=fim, quebras=quebras)
    per = decimal_para_trimestre(dates)
    a = var.index("Credito")
    bn, _, sc, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Choleski", financial_shock_idx=a)
    _, _, sp, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Penalty_Function",
                                       financial_shock_idx=a, pf_second_idx=None)
    ch, pf, gap = sc["cycle"][:, a, 0], sp["cycle"][:, 0, 0], pd.Series(bn[:, 0], index=per)

    acertos = 0
    for jan in JAN:
        r[f"chol_{jan}"], r[f"pf_{jan}"] = delta(ch, per, jan), delta(pf, per, jan)
        if jan in SINAL_EUA:
            acertos += sum(np.sign(r[f"{m}_{jan}"]) == SINAL_EUA[jan] for m in ("chol", "pf"))
    r["direcao_igual_EUA_de_4"] = int(acertos)

    rf = pc.forma_reduzida(y, lam=lam)
    LV, LS = np.linalg.cholesky(rf["V"]), np.linalg.cholesky(rf["Sigma"])
    sorteios = {(m, j): [] for m in ("cholesky", "penalidade") for j in SINAL_EUA}
    for _ in range(1000):
        B = rf["B"] + LV @ rng.standard_normal((rf["K"], rf["N"])) @ LS.T
        Sig = invwishart.rvs(df=rf["M"] - rf["K"] - 1, scale=rf["S"], random_state=rng)
        for m in ("cholesky", "penalidade"):
            try:
                c = pc.contribuicao(rf, B, Sig, a, m)
            except (ValueError, np.linalg.LinAlgError):
                continue
            for j in SINAL_EUA:
                sorteios[(m, j)].append(delta(c, per, j))
    excluem = 0
    for (m, j), d in sorteios.items():
        q025, q16, q50, q84, q975 = np.quantile(d, [.025, .16, .5, .84, .975])
        r[f"post_{m}_{j}"] = (f"{q50:+.2f} [{q16:+.2f}; {q84:+.2f}] 95%[{q025:+.2f}; {q975:+.2f}] "
                              f"P>0={np.mean(np.array(d) > 0):.1%}")
        excluem += int(q16 > 0 or q84 < 0)
    r["ic68_excluem_zero_de_4"] = excluem

    df = pd.concat([gap.rename("br"), eua.rename("eua")], axis=1).dropna()
    df = df[(df.index >= JANELA[0]) & (df.index <= JANELA[1])]
    for lag in (0, 1, -4):
        p = pd.concat([df["br"], df["eua"].shift(lag)], axis=1).dropna()
        r[f"corr_BRxEUA_lag{lag:+d}"] = float(p.iloc[:, 0].corr(p.iloc[:, 1]))
        z = (p - p.mean()) / p.std()
        fit = sm.OLS(z.iloc[:, 0], sm.add_constant(z.iloc[:, 1])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        r[f"p_HAC_BRxEUA_lag{lag:+d}"] = float(fit.pvalues.iloc[1])

    d = gap.diff().dropna()
    c = concordancia((d > 0).values, (~em_recessao(d.index, REC_BR)).values)
    r["codace_rho_fase"], r["codace_p"] = c["rho_S"], c["p_HAC"]
    r["hiato_medio_2014T2_2016T4"] = float(gap.loc[pd.Period("2014Q2", freq="Q"):pd.Period("2016Q4", freq="Q")].mean())
    w = gap.loc[pd.Period("2015Q1", freq="Q"):pd.Period("2017Q4", freq="Q")]
    vale = w.idxmin()
    r["vale_2015_2017"] = f"{vale} ({w.min():+.2f})"
    r["parcela_chol_vale"] = float(pd.Series(ch, index=per)[vale] / w.min())
    r["parcela_pf_vale"] = float(pd.Series(pf, index=per)[vale] / w.min())

    res = silencioso(ba.rodar, csv12, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=lam_sinal, quebras=quebras, fim=fim)
    per12 = decimal_para_trimestre(res["dates"])
    rot = np.asarray(res["sign_all"]["cycle"])[:, 0, 0, :]
    r["sinal_aceitacao"] = res["taxa"]
    for j in SINAL_EUA:
        dd = np.array([delta(rot[:, k], per12, j) for k in range(rot.shape[1])])
        r[f"sinal_{j}"] = f"{dd.mean():+.2f} [{np.quantile(dd, .16):+.2f}; {np.quantile(dd, .84):+.2f}]"
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(_TRAD)
    try:
        r_eua = silencioso(GenerateBasicResults, "0", "0")
    finally:
        os.chdir(cwd)
    eua = pd.Series(r_eua["BN_cycle"][:, 0], index=decimal_para_trimestre(r_eua["dates"]))
    eua = eua[~eua.index.duplicated()]

    linhas, regras_usadas = [], []
    rng = np.random.default_rng(20261018)
    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        regras = {"atual": None,
                  "A (amostra completa)": ba.detectar_quebras(f"painel_core_11var_{conv}_sa.csv"),
                  "B (ate 2024T2)": ba.detectar_quebras(f"painel_core_12var_{conv}_sa.csv", ("EMBI",))}
        for nome, q in regras.items():
            if q is not None:
                regras_usadas.append(f"{conv} | {nome}: {', '.join(f'{k} {v:.2f}' for k, v in q.items())}")
            linhas.append(rodar_regra(nome, conv, q, eua, rng))
            print(f"{conv} | {nome}: ok", flush=True)

    tab = pd.DataFrame(linhas).set_index(["conv", "regra"]).T
    tab.to_csv(os.path.join(OUT, "robustez_quebras.csv"))
    with open(os.path.join(OUT, "regras_aplicadas.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(regras_usadas) + "\n")
    print("\n".join(regras_usadas))
    with pd.option_context("display.width", 250, "display.max_rows", 100, "display.max_colwidth", 40,
                           "display.float_format", "{:+.3f}".format):
        print(tab.to_string())


if __name__ == "__main__":
    main()
