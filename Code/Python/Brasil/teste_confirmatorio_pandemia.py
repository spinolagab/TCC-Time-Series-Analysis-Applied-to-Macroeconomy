"""
Testes do ponto mais fragil do artigo (resultado sem a pandemia), aprovados em 21/10/2026 com as regras
fixadas ANTES de rodar (gravadas em Plots/Teste_confirmatorio/regras_pre_registradas.txt na primeira execucao).

Teste 1 (confirmatorio): amostra completa 2003T1-2025T4, mesmo conjunto de quebras da especificacao
principal, com as equacoes de 2020T1-2021T4 fora da estimacao dos coeficientes e de Sigma (seguem no ciclo
e nas decomposicoes) -- a exclusao que Lenza e Primiceri (2022) aceitam para estimar parametros. Se a
distorcao vem das observacoes da pandemia, como diz o artigo, esta variante reproduz o resultado sem a
pandemia; se vem de encerrar a amostra em 2019T4, fica parecida com a amostra completa.

Teste 2 (diagnostico): amostra ate 2019T4; troca, uma por vez, a quebra de cada serie entre o conjunto da
especificacao principal (A, detectado na amostra completa) e o redetectado ate 2019T4 (B), nos dois
sentidos, para achar a quebra que decide a precisao.

Nao altera nenhum resultado anterior: saidas novas em Plots/Teste_confirmatorio/ e o script se recusa a
sobrescrever arquivos existentes.  Uso:  python teste_confirmatorio_pandemia.py
"""
import contextlib
import datetime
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
import robustez_quebras as rq  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from concordancia_br_eua import JANELA, REC_BR, concordancia, em_recessao  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

_THIS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_THIS, "Plots", "Teste_confirmatorio")
FIM = "2019-12-01"
EXCLUIR = ("2020Q1", "2021Q4")
SEED = 20261021
CONVS = ["medias_trimestrais", "ultimo_mes_trimestre"]

REGRAS = """REGRAS FIXADAS ANTES DE RODAR (aprovadas pelo usuario em 21/10/2026)

Teste 1 -- confirmatorio
  Especificacao: principal (Credito, 11 variaveis) e restricao de sinal com o EMBI+ (12 variaveis); amostra
  2003T1-2025T4; mesmo conjunto de quebras da especificacao principal (detectado na amostra completa);
  equacoes de 2020T1-2021T4 fora da estimacao dos coeficientes e de Sigma, mas dentro do ciclo e das
  decomposicoes; media e escalas do prior calculadas com a amostra inteira (mesma convencao do calculo da
  verossimilhanca marginal). lambda = 0,05 e o otimo da verossimilhanca marginal com essa exclusao.
  Resultados: a mesma lista fixa de robustez_quebras.py / artigo_prepandemia.py.
  Regra de leitura (lambda otimo; Cholesky e penalidade; 2 janelas x 2 conversoes = 8 casos):
    - direcao americana em 8 de 8 e bandas de 68% que excluem zero em pelo menos 6 de 8 -> confirma que a
      distorcao vem das observacoes da pandemia (o texto passa a afirma-lo com mais forca);
    - bandas de 68% que excluem zero em no maximo 2 de 8 -> o resultado sem a pandemia depende de encerrar a
      amostra em 2019T4 (o texto passa a dize-lo);
    - qualquer outro caso -> inconclusivo, reportado como tal.
  O resultado e reportado no artigo qualquer que seja.

Teste 2 -- dependencia das quebras
  Amostra ate 2019T4, especificacao principal, lambda otimo da verossimilhanca marginal de cada variante.
  Conjunto A = quebras da especificacao principal; conjunto B = quebras redetectadas ate 2019T4. Para cada
  serie em que A e B diferem, troca-se so a quebra dessa serie (A->B e B->A), medindo direcao e bandas de
  68% (Cholesky e penalidade, 2 janelas). Quebra decisiva: aquela cuja troca, sozinha, muda em 2 ou mais o
  numero de bandas que excluem zero numa conversao, em qualquer dos sentidos. A quebra decisiva e depois
  confrontada com evidencia economica externa; o resultado entra no artigo qualquer que seja.

Mesma semente para todas as variantes de cada teste (numeros aleatorios comuns), 1.000 sorteios.
"""


def gravar(nome, conteudo=None, df=None):
    caminho = os.path.join(OUT, nome)
    if os.path.exists(caminho):
        raise FileExistsError(f"{caminho} ja existe -- nao sobrescrevo resultados anteriores")
    if df is not None:
        df.to_csv(caminho, index=False)
    else:
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(conteudo)
    print("Gravado:", caminho, flush=True)


def quieto(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def linhas_sem(per, excluir):
    if excluir is None:
        return None
    a, b = pd.Period(excluir[0], freq="Q"), pd.Period(excluir[1], freq="Q")
    return np.where(~((per >= a) & (per <= b)))[0]


def posterior(rf, a, per, seed, n=1000):
    rng = np.random.default_rng(seed)
    LV, LS = np.linalg.cholesky(rf["V"]), np.linalg.cholesky(rf["Sigma"])
    sorteios = {(m, j): [] for m in ("cholesky", "penalidade") for j in rq.SINAL_EUA}
    for _ in range(n):
        B = rf["B"] + LV @ rng.standard_normal((rf["K"], rf["N"])) @ LS.T
        Sig = invwishart.rvs(df=rf["M"] - rf["K"] - 1, scale=rf["S"], random_state=rng)
        for m in ("cholesky", "penalidade"):
            try:
                c = pc.contribuicao(rf, B, Sig, a, m)
            except (ValueError, np.linalg.LinAlgError):
                continue
            for j in rq.SINAL_EUA:
                sorteios[(m, j)].append(rq.delta(c, per, j))
    r, excluem = {}, 0
    for (m, j), d in sorteios.items():
        q025, q16, q50, q84, q975 = np.quantile(d, [.025, .16, .5, .84, .975])
        r[f"post_{m}_{j}"] = (f"{q50:+.2f} [{q16:+.2f}; {q84:+.2f}] 95%[{q025:+.2f}; {q975:+.2f}] "
                              f"P>0={np.mean(np.array(d) > 0):.1%} n={len(d)}")
        excluem += int(q16 > 0 or q84 < 0)
    r["ic68_excluem_zero_de_4"] = excluem
    return r


def direcao(rf, a, per):
    r, acertos = {}, 0
    for m, rot in (("cholesky", "chol"), ("penalidade", "pf")):
        c = pc.contribuicao(rf, rf["B"], rf["Sigma"], a, m)
        for j in rq.JAN:
            r[f"{rot}_{j}"] = rq.delta(c, per, j)
            if j in rq.SINAL_EUA:
                acertos += int(np.sign(r[f"{rot}_{j}"]) == rq.SINAL_EUA[j])
    r["direcao_igual_EUA_de_4"] = acertos
    return r


def variante_completa(nome, conv, eua, lam, lam_sinal, quebras=None, fim=None, excluir=None):
    """Mesma lista fixa de robustez_quebras.rodar_regra, com a opcao de excluir equacoes da estimacao."""
    csv11, csv12 = f"painel_core_11var_{conv}_sa.csv", f"painel_core_12var_{conv}_sa.csv"
    r = dict(variante=nome, conv=conv, lam=lam, lam_sinal=lam_sinal)
    _, var, _, dates, y = quieto(ba.preparar, csv11, fim=fim, quebras=quebras)
    per = decimal_para_trimestre(dates)
    li = linhas_sem(per, excluir)
    a = var.index("Credito")
    bn, _, sc, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Choleski",
                                        financial_shock_idx=a, linhas_estimacao=li)
    _, _, sp, _, _, _ = BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]), "Decomposition", "Penalty_Function",
                                       financial_shock_idx=a, pf_second_idx=None, linhas_estimacao=li)
    rf = pc.forma_reduzida(y, lam=lam, linhas=li)
    erro = max(np.max(np.abs(sc["cycle"][:, a, 0] - pc.contribuicao(rf, rf["B"], rf["Sigma"], a, "cholesky"))),
               np.max(np.abs(sp["cycle"][:, 0, 0] - pc.contribuicao(rf, rf["B"], rf["Sigma"], a, "penalidade"))))
    assert erro < 1e-10, f"amostrador e BN_BVAR_Fshock divergem na moda ({erro})"
    r["erro_moda"] = erro
    r.update(direcao(rf, a, per))
    r.update(posterior(rf, a, per, SEED))

    gap = pd.Series(bn[:, 0], index=per)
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

    res = quieto(ba.rodar, csv12, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=lam_sinal,
                 quebras=quebras, fim=fim, excluir_estimacao=excluir)
    per12 = decimal_para_trimestre(res["dates"])
    rot = np.asarray(res["sign_all"]["cycle"])[:, 0, 0, :]
    r["sinal_aceitacao"] = res["taxa"]
    for j in rq.SINAL_EUA:
        dd = np.array([rq.delta(rot[:, k], per12, j) for k in range(rot.shape[1])])
        r[f"sinal_{j}"] = f"{dd.mean():+.2f} [{np.quantile(dd, .16):+.2f}; {np.quantile(dd, .84):+.2f}]"
    return r


def so_bandas(conv, quebras, fim=FIM):
    _, var, _, dates, y = quieto(ba.preparar, f"painel_core_11var_{conv}_sa.csv", fim=fim, quebras=quebras)
    per = decimal_para_trimestre(dates)
    lam = vm.otimo(*vm.montar(y))
    a = var.index("Credito")
    rf = pc.forma_reduzida(y, lam=lam)
    r = dict(lam=lam)
    r.update(direcao(rf, a, per))
    r.update(posterior(rf, a, per, SEED))
    return r


def teste1(eua):
    linhas = []
    for conv in CONVS:
        csv11, csv12 = f"painel_core_11var_{conv}_sa.csv", f"painel_core_12var_{conv}_sa.csv"
        _, _, _, d11, y11 = quieto(ba.preparar, csv11)
        _, _, _, d12, y12 = quieto(ba.preparar, csv12)
        l11 = vm.otimo(*vm.montar(y11), linhas=linhas_sem(decimal_para_trimestre(d11), EXCLUIR))
        l12 = vm.otimo(*vm.montar(y12), linhas=linhas_sem(decimal_para_trimestre(d12), EXCLUIR))
        print(f"{conv}: lambda otimo sem 2020T1-2021T4 = {l11:.4f} (11 var.), {l12:.4f} (12 var.)", flush=True)
        for nome, lam, lam_s in [("sem 2020T1-2021T4, lambda 0,05", 0.05, 0.05),
                                 ("sem 2020T1-2021T4, lambda otimo", l11, l12)]:
            linhas.append(variante_completa(nome, conv, eua, lam, lam_s, excluir=EXCLUIR))
            print("  ok:", nome, linhas[-1]["direcao_igual_EUA_de_4"], linhas[-1]["ic68_excluem_zero_de_4"], flush=True)
    tab = pd.DataFrame(linhas)
    otimo = tab[tab.variante.str.contains("otimo")]
    dir8, ic8 = int(otimo["direcao_igual_EUA_de_4"].sum()), int(otimo["ic68_excluem_zero_de_4"].sum())
    if dir8 == 8 and ic8 >= 6:
        leitura = "CONFIRMA: a distorcao vem das observacoes da pandemia"
    elif ic8 <= 2:
        leitura = "ENFRAQUECE: o resultado sem a pandemia depende de encerrar a amostra em 2019T4"
    else:
        leitura = "INCONCLUSIVO"
    return tab, f"Teste 1, lambda otimo: direcao {dir8}/8, bandas de 68% excluindo zero {ic8}/8 -> {leitura}"


def teste2():
    linhas = []
    for conv in CONVS:
        csv11 = f"painel_core_11var_{conv}_sa.csv"
        A, B = quieto(ba.detectar_quebras, csv11), quieto(ba.detectar_quebras, csv11, fim=FIM)
        efetiva = lambda d: {k: v for k, v in d.items() if v <= 2019.92}  # quebras fora da amostra nao agem
        A, B = efetiva(A), efetiva(B)
        series = sorted(s for s in set(A) | set(B) if A.get(s) != B.get(s))
        base = {"A (principal)": A, "B (redetectado ate 2019T4)": B}
        for nome, q in base.items():
            linhas.append(dict(conv=conv, variante=nome, serie="-", de="-", para="-", **so_bandas(conv, q)))
            print(conv, nome, linhas[-1]["ic68_excluem_zero_de_4"], flush=True)
        for s in series:
            for sentido, (orig, dest) in [("A->B", (A, B)), ("B->A", (B, A))]:
                q = dict(orig)
                if dest.get(s) is None:
                    q.pop(s, None)
                else:
                    q[s] = dest[s]
                linhas.append(dict(conv=conv, variante=sentido, serie=s, de=orig.get(s), para=dest.get(s),
                                   **so_bandas(conv, q)))
                print(conv, sentido, s, linhas[-1]["ic68_excluem_zero_de_4"], flush=True)
    tab = pd.DataFrame(linhas)
    texto = []
    for conv in CONVS:
        t = tab[tab.conv == conv]
        ia = int(t[t.variante == "A (principal)"]["ic68_excluem_zero_de_4"].iloc[0])
        ib = int(t[t.variante == "B (redetectado ate 2019T4)"]["ic68_excluem_zero_de_4"].iloc[0])
        texto.append(f"Teste 2, {conv}: bandas que excluem zero com A = {ia}/4, com B = {ib}/4")
        for _, r in t[t.serie != "-"].iterrows():
            ref = ia if r.variante == "A->B" else ib
            mud = int(r.ic68_excluem_zero_de_4) - ref
            marca = "  <- DECISIVA" if abs(mud) >= 2 else ""
            texto.append(f"   {r.variante} {r.serie:20s} {r.de} -> {r.para}: {int(r.ic68_excluem_zero_de_4)}/4 "
                         f"(variacao {mud:+d}){marca}")
    return tab, "\n".join(texto)


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(os.path.join(OUT, "regras_pre_registradas.txt")):
        gravar("regras_pre_registradas.txt", REGRAS + f"\nGravado em {datetime.datetime.now():%Y-%m-%d %H:%M}, antes do calculo.\n")
    for f in ("teste1_pandemia_excluida.csv", "teste2_quebras_uma_a_uma.csv", "resumo_testes.txt"):
        if os.path.exists(os.path.join(OUT, f)):
            raise FileExistsError(f"{f} ja existe -- nao sobrescrevo resultados anteriores")
    cwd = os.getcwd()
    os.chdir(rq._TRAD)
    try:
        r_eua = quieto(GenerateBasicResults, "0", "0")
    finally:
        os.chdir(cwd)
    eua = pd.Series(r_eua["BN_cycle"][:, 0], index=decimal_para_trimestre(r_eua["dates"]))
    eua = eua[~eua.index.duplicated()]

    t1, leitura1 = teste1(eua)
    gravar("teste1_pandemia_excluida.csv", df=t1)
    print(leitura1, flush=True)
    t2, leitura2 = teste2()
    gravar("teste2_quebras_uma_a_uma.csv", df=t2)
    print(leitura2, flush=True)
    gravar("resumo_testes.txt", leitura1 + "\n\n" + leitura2 + "\n")


if __name__ == "__main__":
    os.chdir(_THIS)
    main()
