"""
Verificacao das bases do artigo v5 depois da adocao do lambda otimo (verossimilhanca marginal).
Varias bases foram estabelecidas so com lambda = 0,05; aqui cada uma e refeita no otimo.

  V1. estabilidade ao inicio da amostra (2003 x 2008), Credito x EMBI -- base da decisao hibrida (#9)
  V2. composicao do painel x hiato (EMBI, FBKF, termos de troca) -- base do painel de 11 variaveis (#6)
  V3. checagem 2015-2016 com o EMBI (a do Credito ja esta em artigo_lambda_ml.py)
  V4. significancia das correlacoes Brasil x EUA (erro-padrao HAC)
  V5. estimacao so ate 2019T4 (sem pandemia): direcao dos contrafactuais da especificacao principal
  V6. janelas narrativas alternativas (#13) no lambda otimo do painel de 12 variaveis

Saida: Plots/Verificacao/verificacao_bases.txt. Uso:  python verificacao_bases.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

import br_ancora as ba  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from concordancia_br_eua import JANELA, _TRAD  # noqa: E402
from narrativa_janelas import JANELAS_NARR  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Verificacao")
CONV = ["medias_trimestrais", "ultimo_mes_trimestre"]
P11, P12 = "painel_core_11var_{}_sa.csv", "painel_core_12var_{}_sa.csv"
linhas = []


def dizer(t=""):
    print(t, flush=True)
    linhas.append(t)


def quieto(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def lam_ml(csv, **kw):
    return vm.otimo(*vm.montar(quieto(ba.preparar, csv, **kw)[4]))


def contribs(csv, anchor, lam, **kw):
    _, var, _, dates, y = quieto(ba.preparar, csv, **kw)
    a = var.index(anchor)
    bn, _, sc, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Choleski", financial_shock_idx=a)
    _, _, sp, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Penalty_Function",
                                       financial_shock_idx=a, pf_second_idx=None)
    per = decimal_para_trimestre(dates)
    return (pd.Series(bn[:, 0], index=per), pd.Series(sc["cycle"][:, a, 0], index=per),
            pd.Series(sp["cycle"][:, 0, 0], index=per))


def corr_comum(s1, s2):
    df = pd.concat([s1, s2], axis=1).dropna()
    return float(df.iloc[:, 0].corr(df.iloc[:, 1]))


def delta(s, a, b):
    return float(s[pd.Period(b, freq="Q")] - s[pd.Period(a, freq="Q")])


def main():
    os.makedirs(OUT, exist_ok=True)
    lam = {c: (lam_ml(P11.format(c)), lam_ml(P12.format(c))) for c in CONV}
    dizer(f"lambda otimo (11var, 12var): {lam}")

    dizer("\nV1. Estabilidade ao inicio da amostra: corr. das contribuicoes (estimacao desde 2003 x desde 2008) na janela comum")
    for c in CONV:
        for rot, csv, anc, li in [("Credito 11var", P11.format(c), "Credito", 0), ("EMBI 12var", P12.format(c), "EMBI", 1)]:
            for nome, l in [("0,05", 0.05), ("otimo", lam[c][li])]:
                _, ch1, pf1 = contribs(csv, anc, l)
                _, ch2, pf2 = contribs(csv, anc, l, inicio="2008-01-01")
                dizer(f"  {c[:6]} {rot:13s} lambda {nome:5s} ({l:.3f}): Cholesky {corr_comum(ch1, ch2):+.2f}  penalidade {corr_comum(pf1, pf2):+.2f}")

    dizer("\nV2. Composicao do painel: corr. do hiato do PIB com o do painel de 11 variaveis, 2003T1-2020T1")
    for c in CONV:
        for nome, l in [("0,05", 0.05), ("otimo", lam[c][0])]:
            base = contribs(P11.format(c), "Credito", l)[0]
            out = []
            for rot, csv in [("+EMBI", P12.format(c)), ("+FBKF", f"painel_core_12var_{c}_comFBKF_sa.csv"),
                             ("+TT", f"painel_core_12var_{c}_comTT_sa.csv")]:
                g = contribs(csv, "Credito", l)[0]
                w = lambda s: s[(s.index >= JANELA[0]) & (s.index <= JANELA[1])]
                out.append(f"{rot} {corr_comum(w(base), w(g)):+.3f} (sd {w(g).std() / w(base).std():.2f}x)")
            dizer(f"  {c[:6]} lambda {nome:5s}: " + " | ".join(out))

    dizer("\nV3. 2015-2016 com EMBI (12var): parcela do choque no vale do hiato entre 2015T1 e 2017T4")
    for c in CONV:
        for nome, l in [("0,05", 0.05), ("otimo", lam[c][1])]:
            g, ch, pf = contribs(P12.format(c), "EMBI", l)
            w = g.loc[pd.Period("2015Q1", freq="Q"):pd.Period("2017Q4", freq="Q")]
            v = w.idxmin()
            dizer(f"  {c[:6]} lambda {nome:5s}: vale {v} ({w.min():+.2f}); Cholesky {ch[v] / w.min():.0%}, penalidade {pf[v] / w.min():.0%}")

    dizer("\nV4. Significancia das correlacoes Brasil x EUA (regressao padronizada, HAC com 4 defasagens)")
    cwd = os.getcwd()
    os.chdir(_TRAD)
    try:
        r = quieto(GenerateBasicResults, "0", "0")
    finally:
        os.chdir(cwd)
    eua = pd.Series(r["BN_cycle"][:, 0], index=decimal_para_trimestre(r["dates"]))
    eua = eua[~eua.index.duplicated()]
    for c in CONV:
        for nome, l in [("0,05", 0.05), ("otimo", lam[c][0])]:
            g = contribs(P11.format(c), "Credito", l)[0]
            df = pd.concat([g.rename("br"), eua.rename("eua")], axis=1).dropna()
            df = df[(df.index >= JANELA[0]) & (df.index <= JANELA[1])]
            res = []
            for lag in (0, 1, -4):
                p = pd.concat([df["br"], df["eua"].shift(lag)], axis=1).dropna()
                z = (p - p.mean()) / p.std()
                fit = sm.OLS(z.iloc[:, 0], sm.add_constant(z.iloc[:, 1])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
                res.append(f"lag {lag:+d}: r={p.iloc[:, 0].corr(p.iloc[:, 1]):+.2f} p={fit.pvalues.iloc[1]:.3f}")
            dizer(f"  {c[:6]} lambda {nome:5s}: " + " | ".join(res))

    dizer("\nV5. Estimacao so ate 2019T4 (sem pandemia), especificacao principal: contrafactuais")
    for c in CONV:
        lp = lam_ml(P11.format(c), fim="2019-12-01")
        for nome, l in [("0,05", 0.05), (f"otimo pre-pandemia {lp:.3f}", lp)]:
            _, ch, pf = contribs(P11.format(c), "Credito", l, fim="2019-12-01")
            dizer(f"  {c[:6]} lambda {nome:24s}: Cholesky exp {delta(ch, '2003Q1', '2005Q4'):+.2f} crise {delta(ch, '2008Q2', '2009Q1'):+.2f}"
                  f" | penalidade exp {delta(pf, '2003Q1', '2005Q4'):+.2f} crise {delta(pf, '2008Q2', '2009Q1'):+.2f}")

    dizer("\nV6. Janelas narrativas (EMBI, 12var) no lambda otimo: corr. com a janela base e contribuicao na crise")
    for c in CONV:
        base = None
        for nome, narr in JANELAS_NARR.items():
            res = quieto(ba.rodar, P12.format(c), "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=lam[c][1], narr=narr)
            if res["taxa"] == "inviável":
                dizer(f"  {c[:6]} {nome:18s} inviavel")
                continue
            per = decimal_para_trimestre(res["dates"])
            s = pd.Series(res["sign"]["cycle"][:, 0, 0], index=per)
            base = s if base is None else base
            dizer(f"  {c[:6]} {nome:18s} delta EMBI {res['delta']:+.2f} aceit {res['taxa']:>6s}% corr base {corr_comum(s, base):+.2f}"
                  f" crise {delta(s, '2008Q2', '2009Q1'):+.2f} exp {delta(s, '2003Q1', '2005Q4'):+.2f}")

    with open(os.path.join(OUT, "verificacao_bases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


if __name__ == "__main__":
    main()
