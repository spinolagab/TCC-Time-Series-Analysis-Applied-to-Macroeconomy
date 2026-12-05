"""
Issue #14 -- metrica de referencia externa para a sincronizacao BR x EUA.

1. Indice de concordancia de Harding e Pagan (2002) entre estados binarios dos dois paises,
   com o teste de Harding e Pagan (2006): correlacao entre estados, erro-padrao HAC (Newey-West).
   Tres definicoes de estado, na janela comum 2003T1-2020T1:
     - oficial: expansao/recessao pela datacao do CODACE (Brasil) e do NBER (EUA) -- independe do modelo;
     - nivel:   hiato estimado acima de zero;
     - fase:    hiato estimado subindo (variacao trimestral positiva).
2. Validacao externa de cada hiato contra a propria datacao oficial: concordancia entre
   "hiato subindo" e "expansao oficial", e variacao media do hiato em recessao x expansao.

Datacoes (trimestres de recessao, do trimestre seguinte ao pico ate o vale):
  CODACE, comunicado de 29/06/2020: 2003T1-2003T2, 2008T4-2009T1, 2014T2-2016T4, 2020T1 em diante
  (vale de 2020 datado no 2o trimestre em comunicado posterior).
  NBER (mesmas datas de _func/NBERbc.py): pico 2007T4, vale 2009T2; pico 2019T4.

Tambem recalcula, com precisao total, os numeros da secao BR x EUA (correlacoes por defasagem e
janela movel). Saidas novas em Plots/Artigo_v5/.

Uso:  python concordancia_br_eua.py
"""
import contextlib
import io
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_THIS = os.path.dirname(os.path.abspath(__file__))
_TRAD = os.path.normpath(os.path.join(_THIS, "..", "TraduçãoPy"))
for _d in (_TRAD, os.path.join(_TRAD, "_func")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from GenerateBasicResults_BR import GenerateBasicResults_BR  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

OUT = os.path.join(_THIS, "Plots", "Artigo_v5")
JANELA = (pd.Period("2003Q1", freq="Q"), pd.Period("2020Q1", freq="Q"))
REC_BR = [("2003Q1", "2003Q2"), ("2008Q4", "2009Q1"), ("2014Q2", "2016Q4"), ("2020Q1", "2020Q2")]
REC_EUA = [("2008Q1", "2009Q2"), ("2020Q1", "2020Q2")]
COR = {"Brasil": "#eb6834", "EUA": "#2a78d6"}


def silencioso(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def em_recessao(idx, rec):
    s = pd.Series(False, index=idx)
    for a, b in rec:
        s[(idx >= pd.Period(a, freq="Q")) & (idx <= pd.Period(b, freq="Q"))] = True
    return s


def concordancia(sx, sy):
    sx, sy = sx.astype(float), sy.astype(float)
    i = float(np.mean(sx * sy + (1 - sx) * (1 - sy)))
    px, py = sx.mean(), sy.mean()
    esperado = px * py + (1 - px) * (1 - py)
    rho = float(np.corrcoef(sx, sy)[0, 1]) if sx.std() > 0 and sy.std() > 0 else np.nan
    zx, zy = (sx - px) / sx.std(), (sy - py) / sy.std()
    fit = sm.OLS(zy, sm.add_constant(zx)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return dict(I=i, I_independencia=esperado, rho_S=rho, t_HAC=float(fit.tvalues[1]), p_HAC=float(fit.pvalues[1]))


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

    linhas, texto = [], []
    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        r_br = silencioso(GenerateBasicResults_BR, conv, run_identification=False, seasonal_adjusted=True)
        br_full = pd.Series(r_br["BN_cycle"][:, 0], index=decimal_para_trimestre(r_br["dates"]))
        br_full = br_full[~br_full.index.duplicated()]
        df = pd.concat([br_full.rename("br"), eua.rename("eua")], axis=1).dropna()
        df = df[(df.index >= JANELA[0]) & (df.index <= JANELA[1])]

        for lag in range(-4, 5):
            par = pd.concat([df["br"], df["eua"].shift(lag)], axis=1).dropna()
            texto.append(f"{conv} defasagem {lag:+d}: corr={par.iloc[:, 0].corr(par.iloc[:, 1]):+.4f} n={len(par)}")
        for jan in [8, 12]:
            roll = df["br"].rolling(jan).corr(df["eua"]).dropna()
            covid = roll[roll.index >= pd.Period("2020Q1", freq="Q")]
            pos = roll[(roll.index >= pd.Period("2009Q2", freq="Q")) & (roll.index <= pd.Period("2011Q4", freq="Q"))]
            texto.append(f"{conv} movel {jan}: min={roll.min():+.3f} ({roll.idxmin()}) max={roll.max():+.3f} ({roll.idxmax()}) "
                         f"2009T2-2011T4: {pos.min():+.3f} a {pos.max():+.3f}; 2020T1: {covid.round(3).tolist()}")

        dbr, deua = df["br"].diff(), df["eua"].diff()
        estados = {
            "oficial (CODACE x NBER)": (~em_recessao(df.index, REC_BR), ~em_recessao(df.index, REC_EUA)),
            "nivel (hiato > 0)": (df["br"] > 0, df["eua"] > 0),
            "fase (hiato subindo)": ((dbr > 0)[1:], (deua > 0)[1:]),
        }
        for nome, (sb, se) in estados.items():
            linhas.append(dict(conv=conv, comparacao="BR x EUA", estado=nome, **concordancia(sb.values, se.values)))

        br_ext = br_full[(br_full.index >= JANELA[0])]
        dbr_ext = br_ext.diff().dropna()
        exp_br = ~em_recessao(dbr_ext.index, REC_BR)
        linhas.append(dict(conv=conv, comparacao="hiato BR x CODACE", estado="fase x oficial (2003T2-2025T4)",
                           **concordancia((dbr_ext > 0).values, exp_br.values),
                           dhiato_recessao=float(dbr_ext[~exp_br].mean()), dhiato_expansao=float(dbr_ext[exp_br].mean())))
        if conv == "medias_trimestrais":
            de = deua[1:]
            exp_eua = ~em_recessao(de.index, REC_EUA)
            linhas.append(dict(conv="-", comparacao="hiato EUA x NBER", estado="fase x oficial (2003T2-2020T1)",
                               **concordancia((de > 0).values, exp_eua.values),
                               dhiato_recessao=float(de[~exp_eua].mean()), dhiato_expansao=float(de[exp_eua].mean())))
            fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
            for ax, (pais, serie, rec, fonte) in zip(axes, [
                    ("Brasil", br_ext, REC_BR, "CODACE"), ("EUA", eua[eua.index >= JANELA[0]], REC_EUA, "NBER")]):
                for a, b in rec:
                    ax.axvspan(pd.Period(a, freq="Q").start_time, pd.Period(b, freq="Q").end_time,
                               color="#d9d9d6", lw=0)
                ax.plot(serie.index.to_timestamp(), serie.values, color=COR[pais], lw=2)
                ax.axhline(0, color="#5f5e5a", lw=0.8)
                ax.set_title(f"Hiato do PIB estimado, {pais} — faixas cinza: recessões datadas pelo {fonte}",
                             fontsize=10, loc="left")
                ax.set_ylabel("% do produto potencial", fontsize=9)
                for s in ["top", "right"]:
                    ax.spines[s].set_visible(False)
                ax.tick_params(labelsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, "hiatos_datacao_oficial.png"), dpi=200)
            plt.close(fig)

    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(OUT, "concordancia_br_eua.csv"), index=False)
    with open(os.path.join(OUT, "br_eua_precisao_total.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texto) + "\n")
    print("\n".join(texto))
    with pd.option_context("display.width", 220, "display.float_format", "{:+.3f}".format):
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
