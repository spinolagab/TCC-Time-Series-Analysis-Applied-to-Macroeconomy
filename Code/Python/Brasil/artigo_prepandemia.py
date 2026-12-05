"""
Opcao C (decisao de 18/10/2026): especificacao principal estimada com e sem a pandemia, lado a lado.

Definicao fixada antes de rodar:
  pre-pandemia -- estimacao 2003T1-2019T4, MESMO conjunto de quebras de media da especificacao
                  principal (detectado na amostra completa; o M1, com quebra em 2021T1, fica sem
                  ajuste por cair fora da amostra); mesmas ancoras; lambda 0,05 e o otimo da
                  verossimilhanca marginal da propria amostra.
  robustez     -- mesma amostra com as quebras redetectadas nela (procedimento original).

Lista fixa: a de robustez_quebras.py (contrafactuais, posterior 68/95%, BR x EUA com significancia,
CODACE, restricao de sinal, 2015-2016) e, para a pre-pandemia, as bases: estabilidade das ancoras
ao inicio da amostra, especificacoes de robustez, janelas narrativas e composicao do painel.

Saidas novas em Plots/Artigo_v5/: prepandemia_lista_fixa.csv e prepandemia_bases.txt.
Uso:  python artigo_prepandemia.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import br_ancora as ba  # noqa: E402
import robustez_quebras as rq  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from narrativa_janelas import JANELAS_NARR  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402
from verificacao_bases import contribs, corr_comum, delta  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")
FIM = "2019-12-01"
P11, P12 = "painel_core_11var_{}_sa.csv", "painel_core_12var_{}_sa.csv"
linhas_txt = []


def dizer(t=""):
    print(t, flush=True)
    linhas_txt.append(t)


def quieto(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def lam_ml(csv, **kw):
    return vm.otimo(*vm.montar(quieto(ba.preparar, csv, **kw)[4]))


def main():
    os.makedirs(OUT, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(rq._TRAD)
    try:
        r_eua = quieto(GenerateBasicResults, "0", "0")
    finally:
        os.chdir(cwd)
    eua = pd.Series(r_eua["BN_cycle"][:, 0], index=decimal_para_trimestre(r_eua["dates"]))
    eua = eua[~eua.index.duplicated()]

    rng = np.random.default_rng(20261018)
    linhas, lams = [], {}
    for c in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        q = ba.detectar_quebras(P11.format(c))
        L = dict(comp11=lam_ml(P11.format(c)), comp12=lam_ml(P12.format(c)),
                 pre11=lam_ml(P11.format(c), fim=FIM, quebras=q), pre12=lam_ml(P12.format(c), fim=FIM, quebras=q),
                 pro11=lam_ml(P11.format(c), fim=FIM), pro12=lam_ml(P12.format(c), fim=FIM))
        lams[c] = (q, L)
        dizer(f"{c}: lambda otimo {', '.join(f'{k}={v:.3f}' for k, v in L.items())}")
        for nome, kw in [("completa, lambda 0,05", dict(quebras=None)),
                         ("completa, lambda otimo", dict(quebras=None, lam=L["comp11"], lam_sinal=L["comp12"])),
                         ("pre-pandemia, lambda 0,05", dict(quebras=q, fim=FIM)),
                         ("pre-pandemia, lambda otimo", dict(quebras=q, fim=FIM, lam=L["pre11"], lam_sinal=L["pre12"])),
                         ("pre-pandemia quebras proprias, lambda 0,05", dict(quebras=None, fim=FIM)),
                         ("pre-pandemia quebras proprias, lambda otimo", dict(quebras=None, fim=FIM, lam=L["pro11"], lam_sinal=L["pro12"]))]:
            linhas.append(rq.rodar_regra(nome, c, eua=eua, rng=rng, **kw))
            print(c, nome, "ok", flush=True)
    tab = pd.DataFrame(linhas).set_index(["conv", "regra"]).T
    tab.to_csv(os.path.join(OUT, "prepandemia_lista_fixa.csv"))
    with pd.option_context("display.width", 300, "display.max_rows", 100, "display.max_colwidth", 46,
                           "display.float_format", "{:+.3f}".format):
        print(tab.to_string())

    dizer("\nBASES NA PRE-PANDEMIA (mesmas quebras da especificacao principal)")
    for c, (q, L) in lams.items():
        kw = dict(fim=FIM, quebras=q)
        dizer(f"\n== {c}")
        dizer("  Estabilidade ao inicio da amostra (desde 2003 x desde 2008), corr. na janela comum:")
        for rot, csv, anc, lk in [("Credito 11var", P11.format(c), "Credito", "pre11"), ("EMBI 12var", P12.format(c), "EMBI", "pre12")]:
            for nome, l in [("0,05", 0.05), ("otimo", L[lk])]:
                _, ch1, pf1 = contribs(csv, anc, l, **kw)
                _, ch2, pf2 = contribs(csv, anc, l, inicio="2008-01-01", **kw)
                dizer(f"    {rot:13s} lambda {nome:5s}: Cholesky {corr_comum(ch1, ch2):+.2f}  penalidade {corr_comum(pf1, pf2):+.2f}")
        dizer("  Especificacoes de robustez (contrafactuais pontuais: expansao 2003T1-05T4 / crise 2008T2-09T1 / CODACE 2003T3-08T3):")
        for rot, csv, anc, lk in [("Credito 12var", P12.format(c), "Credito", "pre12"), ("EMBI 12var", P12.format(c), "EMBI", "pre12")]:
            for nome, l in [("0,05", 0.05), ("otimo", L[lk])]:
                _, ch, pf = contribs(csv, anc, l, **kw)
                dizer(f"    {rot:13s} lambda {nome:5s}: Cholesky {delta(ch, '2003Q1', '2005Q4'):+.2f} / {delta(ch, '2008Q2', '2009Q1'):+.2f} / {delta(ch, '2003Q3', '2008Q3'):+.2f}"
                      f" | penalidade {delta(pf, '2003Q1', '2005Q4'):+.2f} / {delta(pf, '2008Q2', '2009Q1'):+.2f} / {delta(pf, '2003Q3', '2008Q3'):+.2f}")
        dizer("  Composicao do painel: corr. do hiato com o de 11 variaveis (2003T1-2019T4):")
        for nome, l in [("0,05", 0.05), ("otimo", L["pre11"])]:
            base = contribs(P11.format(c), "Credito", l, **kw)[0]
            out = [f"{rot} {corr_comum(base, contribs(csv, 'Credito', l, **kw)[0]):+.3f}" for rot, csv in
                   [("+EMBI", P12.format(c)), ("+FBKF", f"painel_core_12var_{c}_comFBKF_sa.csv"), ("+TT", f"painel_core_12var_{c}_comTT_sa.csv")]]
            dizer(f"    lambda {nome:5s}: " + " | ".join(out))
        dizer("  Janelas narrativas (EMBI, 12var): delta EMBI, aceitacao, corr. com a base, crise, expansao:")
        for nome_l, l in [("0,05", 0.05), ("otimo", L["pre12"])]:
            base = None
            for nome, narr in list(JANELAS_NARR.items())[:4]:
                res = quieto(ba.rodar, P12.format(c), "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=l, narr=narr, **kw)
                if res["taxa"] == "inviável":
                    dizer(f"    lambda {nome_l:5s} {nome:18s} inviavel")
                    continue
                s = pd.Series(res["sign"]["cycle"][:, 0, 0], index=decimal_para_trimestre(res["dates"]))
                base = s if base is None else base
                dizer(f"    lambda {nome_l:5s} {nome:18s} delta {res['delta']:+.2f} aceit {res['taxa']:>6s}% corr {corr_comum(s, base):+.2f}"
                      f" crise {delta(s, '2008Q2', '2009Q1'):+.2f} exp {delta(s, '2003Q1', '2005Q4'):+.2f}")
    with open(os.path.join(OUT, "prepandemia_bases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_txt) + "\n")


if __name__ == "__main__":
    main()
