"""
Contrafactuais do artigo (versao v5): mudanca da contribuicao do choque financeiro ao
hiato do PIB entre o inicio e o fim de cada janela (Figura 7 de Berger, Richter e Wong).

Corrige a especificacao usada na versao do Henrique (EMBI como ancora tambem de Cholesky e
penalidade) para a decisao hibrida registrada no texto (issue #8): Credito para Cholesky e
penalidade, EMBI para sinal + narrativa.

Especificacoes brasileiras (Cholesky e penalidade):
  credito_11var -- principal: Credito, painel de 11 variaveis, 2003T1-2025T4 (mesmo painel da secao BR x EUA)
  credito_12var -- robustez: Credito, painel com EMBI, 2003T1-2024T2 (mesmo painel da restricao de sinal)
  embi_12var    -- robustez: EMBI, painel com EMBI (especificacao da versao anterior do artigo)
Restricao de sinal + narrativa: EMBI, painel de 12 variaveis (media entre 1000 rotacoes, como no artigo).

Inclui a grade de lambda da issue #11 (0,05; 0,10; 0,30; 0,50) e a correlacao da serie de
contribuicao com a de lambda = 0,05.

EUA: moda (Cholesky e penalidade) recalculada com GenerateBasicResults; nenhum arquivo existente
e alterado. Saidas em Plots/Artigo_v5/.

Uso:  python artigo_contrafactuais.py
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

import br_ancora as ba  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

OUT = os.path.join(_THIS, "Plots", "Artigo_v5")
CONV = ["medias_trimestrais", "ultimo_mes_trimestre"]
LAMS = [0.05, 0.10, 0.30, 0.50]
JANELAS = {"2003T1-2005T4": ("2003Q1", "2005Q4"), "2008T2-2009T1": ("2008Q2", "2009Q1"),
           "2002T1-2005T4": ("2002Q1", "2005Q4"), "2003T3-2008T3": ("2003Q3", "2008Q3")}
JANELAS_BR = ["2003T1-2005T4", "2008T2-2009T1", "2003T3-2008T3"]
ESPECS = {"credito_11var": ("painel_core_11var_{}_sa.csv", "Credito"),
          "credito_12var": ("painel_core_12var_{}_sa.csv", "Credito"),
          "embi_12var": ("painel_core_12var_{}_sa.csv", "EMBI")}


def silencioso(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def delta(serie, periodos, janela):
    i0, i1 = (periodos.get_loc(pd.Period(x, freq="Q")) for x in JANELAS[janela])
    return float(serie[i1] - serie[i0])


def contribuicoes_br(csv, anchor, lam):
    painel, var, dt, dates, y = silencioso(ba.preparar, csv)
    a = var.index(anchor)
    _, _, sc, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Choleski",
                                       financial_shock_idx=a)
    _, _, sp, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Penalty_Function",
                                       financial_shock_idx=a, pf_second_idx=None)
    return decimal_para_trimestre(dates), sc["cycle"][:, a, 0], sp["cycle"][:, 0, 0]


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas = []

    cwd = os.getcwd()
    os.chdir(_TRAD)
    try:
        r = silencioso(GenerateBasicResults, "0", "0")
    finally:
        os.chdir(cwd)
    per_eua = decimal_para_trimestre(r["dates"])
    ch_eua = r["shock_decom_cholesky"]["cycle"][:, 15, 0]
    pf_eua = r["shock_decom_PF"]["cycle"][:, 0, 0]
    for jan in JANELAS:
        linhas.append(dict(pais="EUA", espec="baseline", conv="-", lam=round(r["lambda"], 4), janela=jan,
                           cholesky=delta(ch_eua, per_eua, jan), penalidade=delta(pf_eua, per_eua, jan)))

    for conv in CONV:
        for espec, (csv, anc) in ESPECS.items():
            base = None
            for lam in LAMS:
                per, ch, pf = contribuicoes_br(csv.format(conv), anc, lam)
                if base is None:
                    base = (ch, pf)
                for jan in JANELAS_BR:
                    linhas.append(dict(pais="Brasil", espec=espec, conv=conv, lam=lam, janela=jan,
                                       cholesky=delta(ch, per, jan), penalidade=delta(pf, per, jan),
                                       corr_chol_vs_lam005=float(np.corrcoef(ch, base[0])[0, 1]),
                                       corr_pf_vs_lam005=float(np.corrcoef(pf, base[1])[0, 1])))

        res = silencioso(ba.rodar, f"painel_core_12var_{conv}_sa.csv", "EMBI", ["Credito", "Ibovespa"],
                         RR12, FIN12, lam_fixo=0.05)
        per = decimal_para_trimestre(res["dates"])
        rot = np.asarray(res["sign_all"]["cycle"])[:, 0, 0, :]
        for jan in JANELAS_BR:
            d = np.array([delta(rot[:, k], per, jan) for k in range(rot.shape[1])])
            linhas.append(dict(pais="Brasil", espec="embi_12var_sinal", conv=conv, lam=0.05, janela=jan,
                               sinal_media=float(d.mean()), sinal_q16=float(np.quantile(d, .16)),
                               sinal_q84=float(np.quantile(d, .84)), aceitacao=res["taxa"]))

    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(OUT, "contrafactuais_pontuais.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.float_format", "{:+.3f}".format):
        print(df.to_string(index=False))
    print(f"\nGravado em {OUT}/contrafactuais_pontuais.csv")


if __name__ == "__main__":
    main()
