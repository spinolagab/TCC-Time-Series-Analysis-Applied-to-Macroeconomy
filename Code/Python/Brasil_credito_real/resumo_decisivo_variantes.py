"""
Rodada de 30/10/2026, R5 e R7 de REGRAS_PRE_REGISTRADAS_30out.md: resumo decisivo (linhas da
Tabela de sintese do artigo) para cada versao do painel, com o mesmo metodo e as mesmas sementes:

  nominal            paineis de Code/Python/Brasil (credito nominal, IPCA taxa) -- o que esta na v13
  principal          credito real SFN + IPCA indice (especificacao principal corrigida)
  credreal_ipcataxa  so o credito real (separa o efeito de cada correcao)
  bis                credito real do BIS + IPCA indice (cobertura)

Linhas: amostra completa; ate 2019T4 com as quebras da amostra completa; ate 2019T4 com quebras
redetectadas. lambda = 0,05 e o otimo da verossimilhanca marginal de cada linha. Para cada uma:
direcao (estimativa pontual, Cholesky e penalidade, duas janelas, duas conversoes) e bandas de 68%
(1.000 sorteios). Na versao principal, as bandas saem tambem do amostrador conjugado (R7):
Sigma ~ IW e B | Sigma ~ MN(B_moda, (X*'X*)^-1, Sigma).

Saidas novas em Plots/Resumo_decisivo/.  Uso:  python resumo_decisivo_variantes.py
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
from scipy.stats import invwishart  # noqa: E402

import br_ancora as ba  # noqa: E402
import posterior_contrafactuais as pc  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

OUT = os.path.join(_THIS, "Plots", "Resumo_decisivo")
FIM = "2019-12-01"
SEED = 20261030
CONVS = ["medias_trimestrais", "ultimo_mes_trimestre"]
JANELAS = {"2003T1-2005T4": ("2003Q1", "2005Q4"), "2008T2-2009T1": ("2008Q2", "2009Q1")}
SINAL = {"2003T1-2005T4": 1, "2008T2-2009T1": -1}
NOMINAL = os.path.relpath(os.path.join(_THIS, "..", "Brasil"), _THIS)
VARIANTES = {"nominal": os.path.join(NOMINAL, "painel_core_11var_{}_sa.csv"),
             "principal": "painel_core_11var_{}_sa.csv",
             "credreal_ipcataxa": "painel_core_11var_{}_sa__credreal_ipcataxa.csv",
             "bis": "painel_core_11var_{}_sa__bis.csv"}


def quieto(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def delta(c, per, j):
    a, b = JANELAS[j]
    return c[per.get_loc(pd.Period(b, freq="Q"))] - c[per.get_loc(pd.Period(a, freq="Q"))]


def bandas(rf, a, per, seed, amostrador, n=1000):
    rng = np.random.default_rng(seed)
    LV, LS = np.linalg.cholesky(rf["V"]), np.linalg.cholesky(rf["Sigma"])
    d = {(m, j): [] for m in ("cholesky", "penalidade") for j in JANELAS}
    for _ in range(n):
        Sig = invwishart.rvs(df=rf["M"] - rf["K"] - 1, scale=rf["S"], random_state=rng)
        Lb = LS if amostrador == "autores" else np.linalg.cholesky(Sig)
        B = rf["B"] + LV @ rng.standard_normal((rf["K"], rf["N"])) @ Lb.T
        for m in ("cholesky", "penalidade"):
            try:
                c = pc.contribuicao(rf, B, Sig, a, m)
            except (ValueError, np.linalg.LinAlgError):
                continue
            for j in JANELAS:
                d[(m, j)].append(delta(c, per, j))
    return d


def rodar(args):
    var_nome, padrao, conv, linha, rot_lam, amostrador = args
    csv = padrao.format(conv)
    kw = {}
    if linha == "ate 2019T4, mesmas quebras":
        kw = dict(fim=FIM, quebras=quieto(ba.detectar_quebras, csv))
    elif linha == "ate 2019T4, quebras redetectadas":
        kw = dict(fim=FIM)
    _, var, _, dates, y = quieto(ba.preparar, csv, **kw)
    per = decimal_para_trimestre(dates)
    lam = 0.05 if rot_lam == "0,05" else float(vm.otimo(*vm.montar(y)))
    a = var.index("Credito")
    rf = pc.forma_reduzida(y, lam=lam)
    out = []
    sort = bandas(rf, a, per, SEED, amostrador)
    for m in ("cholesky", "penalidade"):
        c = pc.contribuicao(rf, rf["B"], rf["Sigma"], a, m)
        for j in JANELAS:
            s = np.array(sort[(m, j)])
            q025, q16, q50, q84, q975 = np.quantile(s, [.025, .16, .5, .84, .975])
            ponto = delta(c, per, j)
            out.append(dict(variante=var_nome, linha=linha, conv=conv, lam_rotulo=rot_lam, lam=lam,
                            amostrador=amostrador, metodo=m, janela=j, ponto=ponto, mediana=q50, q16=q16,
                            q84=q84, q025=q025, q975=q975, prob_pos=float((s > 0).mean()), n=len(s),
                            direcao_eua=bool(np.sign(ponto) == SINAL[j]), ic68_exclui_zero=bool(q16 > 0 or q84 < 0)))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas_tab = ["amostra completa", "ate 2019T4, mesmas quebras", "ate 2019T4, quebras redetectadas"]
    tarefas = [(v, p, c, l, r, "autores") for v, p in VARIANTES.items() for c in CONVS for l in linhas_tab
               for r in ("0,05", "otimo ML")]
    tarefas += [("principal", VARIANTES["principal"], c, l, r, "conjugado") for c in CONVS for l in linhas_tab
                for r in ("0,05", "otimo ML")]
    with mp.get_context("fork").Pool(6) as pool:
        det = pd.DataFrame([x for res in pool.map(rodar, tarefas) for x in res])
    det.to_csv(os.path.join(OUT, "resumo_decisivo_detalhe.csv"), index=False)

    res = []
    for (v, amos, l), g in det.groupby(["variante", "amostrador", "linha"], sort=False):
        lin = dict(variante=v, amostrador=amos, linha=l)
        for r in ("0,05", "otimo ML"):
            h = g[g.lam_rotulo == r]
            lin[f"chol_dir_{r}"] = int(h[h.metodo == "cholesky"].direcao_eua.sum())
            lin[f"pf_dir_{r}"] = int(h[h.metodo == "penalidade"].direcao_eua.sum())
            lin[f"bandas_{r}"] = int(h.ic68_exclui_zero.sum())
            lin[f"lam_{r}"] = "/".join(f"{x:.3f}" for x in h.groupby("conv").lam.first())
        res.append(lin)
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(OUT, "resumo_decisivo.csv"), index=False)

    texto = ["Resumo decisivo (Cholesky/penalidade na direcao dos EUA, de 4; bandas de 68% que excluem zero, de 8)",
             res.to_string(index=False), ""]
    # R5(c): cobertura -- diferenca de bandas BIS x principal por bloco de 4 (metodo x janela), por conversao e lambda
    p = det[(det.variante == "principal") & (det.amostrador == "autores")]
    b = det[det.variante == "bis"]
    blocos = []
    for (l, c, r), g in p.groupby(["linha", "conv", "lam_rotulo"]):
        gb = b[(b.linha == l) & (b.conv == c) & (b.lam_rotulo == r)]
        blocos.append(abs(int(g.ic68_exclui_zero.sum()) - int(gb.ic68_exclui_zero.sum())))
    texto.append(f"R5(c) BIS x principal: maior diferenca de bandas num bloco de 4 = {max(blocos)} "
                 f"-> {'cobertura entra como limitacao' if max(blocos) > 1 else 'sem diferenca material'}")
    # R7: amostrador -- blocos de 8 (metodo x janela x conversao), por linha e lambda
    q = det[(det.variante == "principal") & (det.amostrador == "conjugado")]
    difs = []
    for (l, r), g in p.groupby(["linha", "lam_rotulo"]):
        gq = q[(q.linha == l) & (q.lam_rotulo == r)]
        difs.append(abs(int(g.ic68_exclui_zero.sum()) - int(gq.ic68_exclui_zero.sum())))
    texto.append(f"R7 amostrador conjugado x autores: maior diferenca num bloco de 8 = {max(difs)} "
                 f"-> {'imaterial' if max(difs) <= 1 else 'reportar os dois e usar a leitura mais conservadora'}")
    with open(os.path.join(OUT, "resumo_R5_R7.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texto) + "\n")
    print("\n".join(texto))


if __name__ == "__main__":
    main()
