"""
09/11/2026: itens 55 (painel misto) e 56 (limiar de 20%) da revisao da v12, no PAINEL NOMINAL da
v12 (credito em valores correntes, IPCA em taxa). Mesmo desenho da rodada de 05/11
(REGRAS_PRE_REGISTRADAS_05nov.md, V1 e V2), trocando so o painel. Os paineis vem de
../Brasil/paineis_limiar_misto_nominal.py. Nao altera nenhuma saida existente.

REGRAS DE LEITURA (gravadas antes do calculo, 09/11/2026). As variantes sao de robustez e nao
substituem a especificacao principal qualquer que seja o resultado.
  Resumo decisivo de cada variante: amostra completa; ate 2019T4 com as mesmas quebras e com as
  redetectadas; lambda 0,05 e otimo; 1.000 sorteios, mesma semente do resumo de 30/10.
  Referencia (nominal, resumo de 30/10, Cholesky dir. / penalidade dir. / bandas, de 4/4/8):
    completa 4/3/0 | 4/0/2 ; ate 2019T4 mesmas 4/4/5 | 4/4/7 ; ate 2019T4 redetectadas 4/4/0 | 4/4/2
  V1 limiar20: maior diferenca, em qualquer contagem, em relacao a referencia <= 1 -> "robusto";
     > 1 -> reportado como sensibilidade, com as contagens.
  V2 misto (uma conversao; contagens de 2/2/4): a leitura da v12 se mantem se
     (a) amostra completa: Cholesky na direcao americana em 2 de 2 com 0,05 e no otimo, e no maximo
         1 banda (de 4) excluindo zero em cada lambda; e
     (b) ate 2019T4 com as mesmas quebras: pelo menos 2 bandas (de 4) com 0,05 e 3 no otimo.
     Caso contrario, reporta-se como sensibilidade, dizendo o que muda.
  Tambem para o misto: correlacao contemporanea entre o hiato e o americano, 2003T1-2020T1
  (lambda 0,05 e otimo), sem regra (descritiva).

Saidas novas em Plots/Robustez_09nov_nominal/.  Uso (desta pasta):  python robustez_limiar_agregacao_nominal.py
"""
import contextlib
import io
import multiprocessing as mp
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)
os.chdir(_THIS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import resumo_decisivo_variantes as rd  # noqa: E402

OUT = os.path.join(_THIS, "Plots", "Robustez_09nov_nominal")
NOM = os.path.relpath(os.path.join(_THIS, "..", "Brasil"), _THIS)
REF = {("amostra completa", "0,05"): (4, 3, 0), ("amostra completa", "otimo ML"): (4, 0, 2),
       ("ate 2019T4, mesmas quebras", "0,05"): (4, 4, 5), ("ate 2019T4, mesmas quebras", "otimo ML"): (4, 4, 7),
       ("ate 2019T4, quebras redetectadas", "0,05"): (4, 4, 0),
       ("ate 2019T4, quebras redetectadas", "otimo ML"): (4, 4, 2)}


def contagens(h):
    return (int(h[h.metodo == "cholesky"].direcao_eua.sum()), int(h[h.metodo == "penalidade"].direcao_eua.sum()),
            int(h.ic68_exclui_zero.sum()))


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} ja existe -- nao sobrescrevo")
    if not os.path.exists(os.path.join(NOM, "painel_core_11var_misto_sa.csv")):
        subprocess.run([sys.executable, os.path.join(NOM, "paineis_limiar_misto_nominal.py")], check=True)
    os.makedirs(OUT)
    variantes = {"limiar20": os.path.join(NOM, "painel_core_11var_{}_sa__limiar20.csv"),
                 "misto": os.path.join(NOM, "painel_core_11var_misto_sa.csv")}
    linhas = ["amostra completa", "ate 2019T4, mesmas quebras", "ate 2019T4, quebras redetectadas"]
    tarefas = []
    for v, padrao in variantes.items():
        for c in (["misto"] if v == "misto" else rd.CONVS):
            for l in linhas:
                for r in ("0,05", "otimo ML"):
                    tarefas.append((v, padrao, c, l, r, "autores"))
    with mp.get_context("fork").Pool(6) as pool:
        det = pd.DataFrame([x for res in pool.map(rd.rodar, tarefas) for x in res])
    det.to_csv(os.path.join(OUT, "robustez_detalhe.csv"), index=False)

    texto = ["Resumo (Cholesky dir. / penalidade dir. / bandas), lambda 0,05 | otimo:"]
    for (v, l), g in det.groupby(["variante", "linha"], sort=False):
        partes = [("%d/%d/%d" % contagens(g[g.lam_rotulo == r])) for r in ("0,05", "otimo ML")]
        lams = "/".join(f"{x:.3f}" for x in g[g.lam_rotulo == "otimo ML"].drop_duplicates("conv").lam)
        texto.append(f"  {v:9s} {l:34s} {partes[0]:8s} | {partes[1]:8s} (otimo {lams})")

    q = det[det.variante == "limiar20"]
    difs = [abs(a - b) for (l, r), ref in REF.items()
            for a, b in zip(contagens(q[(q.linha == l) & (q.lam_rotulo == r)]), ref)]
    texto.append(f"Leitura limiar20: maior diferenca = {max(difs)} -> "
                 f"{'robusto' if max(difs) <= 1 else 'reportar como sensibilidade'}")

    m = det[det.variante == "misto"]
    ca = [contagens(m[(m.linha == "amostra completa") & (m.lam_rotulo == r)]) for r in ("0,05", "otimo ML")]
    cb = [contagens(m[(m.linha == "ate 2019T4, mesmas quebras") & (m.lam_rotulo == r)]) for r in ("0,05", "otimo ML")]
    ok_a = all(c[0] == 2 and c[2] <= 1 for c in ca)
    ok_b = cb[0][2] >= 2 and cb[1][2] >= 3
    texto.append(f"Leitura misto: (a) {'ok' if ok_a else 'falha'} {ca}; (b) {'ok' if ok_b else 'falha'} {cb} -> "
                 f"{'leitura da v12 se mantem' if ok_a and ok_b else 'reportar como sensibilidade'}")

    from BN_BVAR_Fshock import BN_BVAR_Fshock
    import verossimilhanca_marginal as vm
    from comparar_ciclos_br_eua import decimal_para_trimestre
    d = np.load(os.path.join(_THIS, "Plots", "Artigo_v5", "figuras", "dados_figuras.npz"))
    eua = pd.Series(d["eua_bn"], index=decimal_para_trimestre(d["eua_dates"]))
    eua = eua[~eua.index.duplicated()]
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, _, dates, y = rd.ba.preparar(variantes["misto"])
    for rot, lam in (("0,05", 0.05), ("otimo", float(vm.otimo(*vm.montar(y))))):
        with contextlib.redirect_stdout(io.StringIO()):
            g = pd.Series(BN_BVAR_Fshock(y, 4, lam, 1, np.array([0]))[0][:, 0], index=decimal_para_trimestre(dates))
        j = pd.concat([g.rename("br"), eua.rename("eua")], axis=1, join="inner").loc["2003Q1":"2020Q1"]
        texto.append(f"misto: correlacao hiato BR x EUA (2003T1-2020T1), lambda {rot} ({lam:.3f}): {j.corr().iloc[0, 1]:+.3f}")
    with open(os.path.join(OUT, "resumo_09nov_nominal.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(texto) + "\n")
    print("\n".join(texto))


if __name__ == "__main__":
    main()
