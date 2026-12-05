"""
Diagnostico EXPLORATORIO posterior ao Teste 1 (teste_confirmatorio_pandemia.py), decidido em 21/10/2026 depois
de ver o resultado dele -- por isso nao altera a leitura do Teste 1 e e reportado como diagnostico.

Pergunta: o Teste 1 nao reproduziu o resultado sem a pandemia porque a media e as escalas do prior de Minnesota
(variancias de AR(p) por serie) ainda eram calculadas com os trimestres de 2020T1-2021T4? Aqui esses trimestres
saem tambem da media e das escalas do prior, alem da estimacao dos coeficientes e de Sigma. Mesmo conjunto de
quebras da especificacao principal, lambda otimo da verossimilhanca marginal nesta convencao, Cholesky e
penalidade, mesma semente do Teste 1. Nao altera nenhuma rotina existente.

Saidas novas em Plots/Teste_confirmatorio/ (recusa sobrescrever).  Uso:  python diagnostico_escalas_prior.py
"""
import contextlib
import datetime
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import br_ancora as ba  # noqa: E402
import posterior_contrafactuais as pc  # noqa: E402
import teste_confirmatorio_pandemia as tc  # noqa: E402
import verossimilhanca_marginal as vm  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402

P = 4
DEFINICAO = """DIAGNOSTICO EXPLORATORIO (definido em 21/10/2026, depois de ver o Teste 1, antes de calcular este diagnostico)
Igual ao Teste 1, mas a media e as escalas do prior (variancias de AR(4) sem constante, divisor n - p) tambem
excluem 2020T1-2021T4. lambda = otimo da verossimilhanca marginal nesta convencao. Cholesky e penalidade,
2 janelas x 2 conversoes, mesma semente. Reporta-se direcao e bandas de 68% qualquer que seja o resultado.
Leitura: serve apenas para indicar se a falha do Teste 1 vem das escalas do prior; NAO altera a leitura
pre-registrada do Teste 1 (ENFRAQUECE).
"""


def montar(y, linhas=None, linhas_prior=None, p=P):
    """Como verossimilhanca_marginal.montar, com media e escalas do prior calculadas so com linhas_prior."""
    T, N = y.shape
    mu = y.mean(axis=0) if linhas_prior is None else y[linhas_prior].mean(axis=0)
    yb = np.vstack([np.zeros((p, N)), y - mu])
    Y = yb[p:, :]
    X = np.hstack([yb[p - i:yb.shape[0] - i, :] for i in range(1, p + 1)])
    s2 = np.empty(N)
    for i in range(N):
        Yi = Y[:, i]
        Xi = np.column_stack([yb[p - k:yb.shape[0] - k, i] for k in range(1, p + 1)])
        if linhas_prior is not None:
            Yi, Xi = Yi[linhas_prior], Xi[linhas_prior]
        a = np.linalg.solve(Xi.T @ Xi, Xi.T @ Yi)
        u = Yi - Xi @ a
        s2[i] = u @ u / (len(Yi) - p)
    return Y, X, s2


def forma_reduzida(Y, X, s2, lam, linhas=None, p=P):
    """Mesmas contas de posterior_contrafactuais.forma_reduzida, a partir de Y, X e s2 ja montados."""
    T, N = Y.shape
    K = N * p
    Yd, Xd = vm.dummies(s2, lam, N, p)
    Ys = np.vstack([Y if linhas is None else Y[linhas], Yd])
    Xs = np.vstack([X if linhas is None else X[linhas], Xd])
    V = np.linalg.inv(Xs.T @ Xs)
    B = V @ Xs.T @ Ys
    S = (Ys - Xs @ B).T @ (Ys - Xs @ B)
    return dict(T=T, N=N, K=K, Y=Y, X=X, B=B, V=V, S=S, M=Ys.shape[0], Sigma=S / (Ys.shape[0] - K))


def main():
    os.makedirs(tc.OUT, exist_ok=True)
    for f in ("diagnostico_definicao.txt", "diagnostico_escalas_prior.csv"):
        if os.path.exists(os.path.join(tc.OUT, f)):
            raise FileExistsError(f"{f} ja existe -- nao sobrescrevo resultados anteriores")
    tc.gravar("diagnostico_definicao.txt", DEFINICAO + f"Gravado em {datetime.datetime.now():%Y-%m-%d %H:%M}, antes do calculo.\n")
    linhas_out = []
    for conv in tc.CONVS:
        with contextlib.redirect_stdout(io.StringIO()):
            _, var, _, dates, y = ba.preparar(f"painel_core_11var_{conv}_sa.csv")
        per = decimal_para_trimestre(dates)
        li = tc.linhas_sem(per, tc.EXCLUIR)
        a = var.index("Credito")

        # checagens: sem exclusao reproduz o amostrador atual; exclusao so na estimacao reproduz o Teste 1
        Y0, X0, s0 = montar(y)
        ref = pc.forma_reduzida(y, lam=0.2)
        assert np.allclose(forma_reduzida(Y0, X0, s0, 0.2)["B"], ref["B"], atol=1e-12, rtol=0)
        ref1 = pc.forma_reduzida(y, lam=0.2, linhas=li)
        assert np.allclose(forma_reduzida(Y0, X0, s0, 0.2, linhas=li)["B"], ref1["B"], atol=1e-12, rtol=0)
        lam_t1 = vm.otimo(Y0, X0, s0, linhas=li)

        Y, X, s2 = montar(y, linhas_prior=li)
        lam = vm.otimo(Y, X, s2, linhas=li)
        rf = forma_reduzida(Y, X, s2, lam, linhas=li)
        r = dict(conv=conv, variante="sem 2020T1-2021T4 tambem na media e nas escalas do prior",
                 lam=lam, lam_teste1=lam_t1, razao_escalas=" ".join(f"{v}:{x:.2f}" for v, x in zip(var, s2 / s0)))
        r.update(tc.direcao(rf, a, per))
        r.update(tc.posterior(rf, a, per, tc.SEED))
        linhas_out.append(r)
        print(conv, f"lambda {lam:.3f} (Teste 1: {lam_t1:.3f})", "direcao", r["direcao_igual_EUA_de_4"],
              "bandas", r["ic68_excluem_zero_de_4"], flush=True)
    tab = pd.DataFrame(linhas_out)
    tc.gravar("diagnostico_escalas_prior.csv", df=tab)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(tab.T.to_string())


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
