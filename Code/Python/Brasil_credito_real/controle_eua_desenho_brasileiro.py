"""
Rodada de 30/10/2026, R6 de REGRAS_PRE_REGISTRADAS_30out.md: controle americano com o desenho
brasileiro. Com os dados do BRW (1973T1-2020T1), estima:

  U0  23 variaveis, EBP como ancora, 1973-2020          (reproducao, referencia)
  U1  23 variaveis, EBP, 2003T1-2020T1                  (efeito da amostra)
  U2  12 variaveis: as 11 analogas as brasileiras + EBP na posicao do EMBI+, EBP, 1973-2020 (painel)
  U3  11 analogas, Credito como ancora, 1973-2020       (ancora)
  U4  11 analogas, Credito, 2003T1-2020T1               (o mais proximo do desenho brasileiro)

Pre-processamento dos autores em cada amostra (teste t + sup-F por serie e a quebra fixa do credito em
2008, como em TraduçãoPy/GenerateBasicResults.py). Cholesky e penalidade, lambda = 0,05 e o otimo da
verossimilhanca marginal de cada especificacao, 1.000 sorteios do amostrador dos autores (o mesmo de
posterior_contrafactuais.py), janelas 2003T1-2005T4 e 2008T2-2009T1. Tambem a correlacao entre o
hiato brasileiro principal e o de cada especificacao em 2003T1-2020T1.

Conferencia: U0 com o lambda do criterio original dos autores reproduz as variacoes da reproducao
americana usadas no artigo (+1,60 e +2,67 na expansao; -0,76 e -1,39 na crise).

Saidas novas em Plots/Controle_EUA/.  Uso:  python controle_eua_desenho_brasileiro.py [n_sorteios]
"""
import contextlib
import io
import multiprocessing as mp
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_THIS = os.path.dirname(os.path.abspath(__file__))
_TRAD = os.path.normpath(os.path.join(_THIS, "..", "TraduçãoPy"))
for _d in (_THIS, _TRAD, os.path.join(_TRAD, "_func"), os.path.join(_TRAD, "_func", "Identification")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import fmin  # noqa: E402
from scipy.stats import invwishart, ttest_ind  # noqa: E402

import br_ancora as ba  # noqa: E402
import posterior_contrafactuais as pc  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from BN_BVAR_oos_RMSE import BN_BVAR_oos_RMSE  # noqa: E402
from supFadjustment import supFadjustment  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

OUT = os.path.join(_THIS, "Plots", "Controle_EUA")
P = 4
JANELAS = {"2003T1-2005T4": ("2003Q1", "2005Q4"), "2008T2-2009T1": ("2008Q2", "2009Q1")}
SINAL_EUA = {"2003T1-2005T4": 1, "2008T2-2009T1": -1}
NOMES23 = ["Real GDP", "CPI", "Employees", "Consumption", "Industrial Production", "Capacity Utilization",
           "Unemployment", "Housing Starts", "PPI", "Hours Worked", "Productivity", "Income", "Investment",
           "Real Energy Prices", "House Prices", "Excess Bond Premium", "Federal Funds Rate", "10 year Rate",
           "M1", "M2", "Credit", "S&P500", "VIX"]
# analogas, na ordem do painel brasileiro (PIB, Consumo, IPCA, PI, NUCI, Selic, M1, M2, Credito, Ibov, Vol)
ANALOGAS = ["Real GDP", "Consumption", "CPI", "Industrial Production", "Capacity Utilization",
            "Federal Funds Rate", "M1", "M2", "Credit", "S&P500", "VIX"]
COM_EBP = ANALOGAS[:5] + ["Excess Bond Premium"] + ANALOGAS[5:]   # EBP onde o EMBI+ fica no painel de 12
ESPECS = {"U0": (NOMES23, "Excess Bond Premium", 1973.0),
          "U1": (NOMES23, "Excess Bond Premium", 2003.0),
          "U2": (COM_EBP, "Excess Bond Premium", 1973.0),
          "U3": (ANALOGAS, "Credit", 1973.0),
          "U4": (ANALOGAS, "Credit", 2003.0)}


def dados_eua():
    """Mesma leitura, transformacao e reordenacao de GenerateBasicResults.py (variante baseline)."""
    xl = os.path.join(_TRAD, "BRW_dataset_baseline_variables.xlsx")
    fred = pd.read_excel(xl, sheet_name="FRED_data", header=None, usecols="B:R", skiprows=6, nrows=190).values
    mine = pd.read_excel(xl, sheet_name="my_data", header=None, usecols="B:G", skiprows=1, nrows=190).values
    tc = pd.read_excel(xl, sheet_name="Data_transformation", header=None, usecols="C").values.ravel()
    data = np.hstack([fred, mine]).astype(float)
    for j in range(tc.shape[0]):
        if tc[j] == 1:
            data[:, j] = np.concatenate([[np.nan], 100 * np.diff(np.log(data[:, j]))])
        elif tc[j] == 2:
            data[:, j] = 100 * np.log(data[:, j])
    y = np.column_stack([data[:, 0:13], data[:, [20, 22]], data[:, 18], data[:, 13:18], data[:, [19, 21]]])[1:, :]
    dates = np.arange(1973, 2020 + 0.25, 0.25)
    return y, dates


def preparar_eua(y_all, dates_all, nomes, inicio):
    """Recorta colunas e amostra; aplica o ajuste de estacionariedade dos autores nessa amostra."""
    cols = [NOMES23.index(n) for n in nomes]
    m = dates_all >= inicio
    y, dates = y_all[m][:, cols].copy(), dates_all[m]
    T, N = y.shape
    t = int(np.floor(T / 2 + 0.5))
    with contextlib.redirect_stdout(io.StringIO()):
        for j in range(N):
            if ttest_ind(y[:t, j], y[t:, j], equal_var=True, nan_policy="omit")[1] < 0.1:
                y[:, j] = supFadjustment(y[:, j], dates, nomes[j])
    if "Credit" in nomes:   # quebra fixa do credito em 2008, como no codigo dos autores
        j, k = nomes.index("Credit"), int(np.where(dates == 2008)[0][0])
        y[:k + 1, j] -= y[:k + 1, j].mean()
        y[k + 1:, j] -= y[k + 1:, j].mean()
    return y, dates


def lambda_criterio_original(y):
    return float(fmin(lambda x: BN_BVAR_oos_RMSE(y, P, x[0], 1, 0), x0=np.array([0.0]),
                      disp=False, xtol=1e-8, ftol=1e-4)[0])


def estimar(args):
    esp, rot_lam, lam, y, dates, idx, n, seed = args
    per = decimal_para_trimestre(dates)
    rf = pc.forma_reduzida(y, lam=lam)
    pos = {j: (per.get_loc(pd.Period(a, freq="Q")), per.get_loc(pd.Period(b, freq="Q"))) for j, (a, b) in JANELAS.items()}
    linhas = []
    moda = {m: pc.contribuicao(rf, rf["B"], rf["Sigma"], idx, m) for m in ("cholesky", "penalidade")}
    rng = np.random.default_rng(seed)
    LV, LS = np.linalg.cholesky(rf["V"]), np.linalg.cholesky(rf["Sigma"])
    sorteios = {m: {j: [] for j in JANELAS} for m in moda}
    falhas = {m: 0 for m in moda}
    for _ in range(n):
        B = rf["B"] + LV @ rng.standard_normal((rf["K"], rf["N"])) @ LS.T
        Sig = invwishart.rvs(df=rf["M"] - rf["K"] - 1, scale=rf["S"], random_state=rng)
        for m in moda:
            try:
                c = pc.contribuicao(rf, B, Sig, idx, m)
            except (ValueError, np.linalg.LinAlgError):
                falhas[m] += 1
                continue
            for j, (a, b) in pos.items():
                sorteios[m][j].append(c[b] - c[a])
    for m in moda:
        for j, (a, b) in pos.items():
            d = np.array(sorteios[m][j])
            q16, q50, q84 = np.quantile(d, [.16, .5, .84])
            q025, q975 = np.quantile(d, [.025, .975])
            ponto = moda[m][b] - moda[m][a]
            linhas.append(dict(espec=esp, lam_rotulo=rot_lam, lam=lam, metodo=m, janela=j, ponto=ponto,
                               mediana=q50, q16=q16, q84=q84, q025=q025, q975=q975,
                               prob_pos=float((d > 0).mean()), n=len(d), falhas=falhas[m],
                               direcao_eua=bool(np.sign(ponto) == SINAL_EUA[j]),
                               ic68_exclui_zero=bool(q16 > 0 or q84 < 0)))
    return linhas


def hiato(y, lam):
    with contextlib.redirect_stdout(io.StringIO()):
        return BN_BVAR_Fshock(y, P, lam, 1, np.array([0]))[0][:, 0]


def main(n=1000):
    os.makedirs(OUT, exist_ok=True)
    y_all, d_all = dados_eua()
    prep = {e: preparar_eua(y_all, d_all, nomes, ini) for e, (nomes, _anc, ini) in ESPECS.items()}

    # conferencia: U0 com o lambda do criterio original reproduz a reproducao americana do artigo
    y0, d0 = prep["U0"]
    lam_brw = lambda_criterio_original(y0)
    rf = pc.forma_reduzida(y0, lam=lam_brw)
    per = decimal_para_trimestre(d0)
    conf = []
    for m in ("cholesky", "penalidade"):
        c = pc.contribuicao(rf, rf["B"], rf["Sigma"], NOMES23.index("Excess Bond Premium"), m)
        for j, (a, b) in JANELAS.items():
            conf.append(f"U0, lambda {lam_brw:.4f}, {m}, {j}: "
                        f"{c[per.get_loc(pd.Period(b, freq='Q'))] - c[per.get_loc(pd.Period(a, freq='Q'))]:+.2f}")
    print("\n".join(conf), flush=True)

    tarefas, lams = [], {}
    for k, (e, (nomes, anc, _ini)) in enumerate(ESPECS.items()):
        y, d = prep[e]
        lam_ml = float(vm.otimo(*vm.montar(y)))
        lams[e] = lam_ml
        for rot, lam in (("0,05", 0.05), ("otimo ML", lam_ml)):
            tarefas.append((e, rot, lam, y, d, nomes.index(anc), n, 20261030 + k))
    with mp.get_context("fork").Pool(min(5, len(tarefas))) as pool:
        linhas = [l for res in pool.map(estimar, tarefas) for l in res]
    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(OUT, "controle_eua.csv"), index=False)

    # correlacao entre os hiatos (2003T1-2020T1): Brasil principal x cada especificacao americana
    cor = []
    for conv in ("medias_trimestrais", "ultimo_mes_trimestre"):
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, _, db, yb = ba.preparar(f"painel_core_11var_{conv}_sa.csv")
        lam_br = float(vm.otimo(*vm.montar(yb)))
        for rot, lb in (("0,05", 0.05), ("otimo ML", lam_br)):
            br = pd.Series(hiato(yb, lb), index=decimal_para_trimestre(db))
            for e in ESPECS:
                y, d = prep[e]
                le = 0.05 if rot == "0,05" else lams[e]
                us = pd.Series(hiato(y, le), index=decimal_para_trimestre(d))
                j = pd.concat([br.rename("br"), us.rename("us")], axis=1, join="inner")
                j = j.loc[pd.Period("2003Q1", freq="Q"):pd.Period("2020Q1", freq="Q")]
                cor.append(dict(conv=conv, lam=rot, espec=e, n=len(j), corr=float(j.corr().iloc[0, 1])))
    cor = pd.DataFrame(cor)
    cor.to_csv(os.path.join(OUT, "correlacao_hiatos_br_controle.csv"), index=False)

    texto = ["Controle americano (R6)", *conf, "", "lambda otimo (verossimilhanca marginal): " +
             ", ".join(f"{e}={v:.3f}" for e, v in lams.items()), ""]
    for (e, rot), g in tab.groupby(["espec", "lam_rotulo"], sort=False):
        dirc = g[g.metodo == "cholesky"]["direcao_eua"].sum()
        texto.append(f"{e} lambda {rot}: direcao EUA (Cholesky) {dirc}/2 janelas; "
                     f"bandas de 68% que excluem zero {int(g.ic68_exclui_zero.sum())}/4")
        for _, r in g.iterrows():
            texto.append(f"    {r.metodo:10s} {r.janela}: ponto {r.ponto:+.2f}  mediana {r.mediana:+.2f}  "
                         f"[{r.q16:+.2f}; {r.q84:+.2f}]  P(>0)={r.prob_pos:.2f}")
    u4 = tab[tab.espec == "U4"]
    dir_ok = all(u4[(u4.metodo == "cholesky") & (u4.lam_rotulo == r)]["direcao_eua"].all() for r in ("0,05", "otimo ML"))
    excl = {r: int(u4[u4.lam_rotulo == r].ic68_exclui_zero.sum()) for r in ("0,05", "otimo ML")}
    if any(u4[(u4.metodo == "cholesky") & (u4.lam_rotulo == r)]["direcao_eua"].all() and excl[r] >= 3 for r in excl):
        leitura = "o desenho brasileiro recupera o resultado nos EUA"
    elif all(v <= 1 for v in excl.values()):
        leitura = "o desenho brasileiro tambem produz imprecisao nos EUA"
    else:
        leitura = "parcial"
    texto += ["", f"Leitura R6 (U4): direcao Cholesky nos dois lambdas = {dir_ok}; bandas {excl} -> {leitura}", "",
              "Correlacao entre hiatos (2003T1-2020T1), Brasil principal x especificacao americana:",
              cor.pivot_table(index=["conv", "lam"], columns="espec", values="corr").round(2).to_string()]
    with open(os.path.join(OUT, "resumo_R6.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texto) + "\n")
    print("\n".join(texto))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
