"""
Escolha de lambda pela verossimilhanca marginal (Giannone, Lenza e Primiceri, 2015), como criterio
de desempate entre o preditivo (0,3-0,5) e o de estabilidade da identificacao (0,05-0,10).

Regra combinada ANTES de calcular (18/10/2026), aplicada ao painel principal (11 variaveis), amostra
inteira:
  - otimo dentro de [0,03; 0,15] nas duas conversoes -> mantem lambda = 0,05;
  - otimo fora dessa faixa (para qualquer lado) em alguma conversao -> a tabela principal de
    contrafactuais passa a mostrar 0,05 e o otimo lado a lado.
O calculo sem 2020T1-2021T4 e o painel de 12 variaveis sao reportados so como sensibilidade.

O prior e o mesmo de BN_BVAR_Fshock (observacoes artificiais de Minnesota + N linhas para Sigma).
Com a base |Sigma|^-(N+1)/2, o prior e a posterior sao Normal-Wishart inversa e a verossimilhanca
marginal tem forma fechada (razao das constantes de normalizacao, dados reais + artificiais sobre so
artificiais). A implementacao e conferida pela soma das densidades preditivas t de um passo a frente.

Uso:  python verossimilhanca_marginal.py
"""
import contextlib
import io
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import gammaln, multigammaln  # noqa: E402

import br_ancora as ba  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from olsvar import olsvar  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Plots", "Artigo_v5")
P = 4
GRADE = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0]
FAIXA = (0.03, 0.15)


def montar(y, p=P):
    y = np.asarray(y, float)
    T, N = y.shape
    yb = np.vstack([np.zeros((p, N)), y - y.mean(axis=0)])
    s2 = np.array([np.asarray(olsvar(yb[:, i], p, 1)[1]).item() for i in range(N)])
    Y = yb[p:, :]
    X = np.hstack([yb[p - i:yb.shape[0] - i, :] for i in range(1, p + 1)])
    return Y, X, s2


def dummies(s2, lam, N, p=P):
    K = N * p
    Yd = np.vstack([np.zeros((K, N)), np.diag(np.sqrt(s2))])
    Xd = np.vstack([np.kron(np.diag(np.arange(1, p + 1)), np.diag(np.sqrt(s2) / lam)), np.zeros((N, K))])
    return Yd, Xd


def _const(Y, X):
    T, N = Y.shape
    K = X.shape[1]
    B = np.linalg.solve(X.T @ X, X.T @ Y)
    S = (Y - X @ B).T @ (Y - X @ B)
    nu = T - K
    return (-0.5 * N * T * np.log(2 * np.pi) + 0.5 * N * K * np.log(2 * np.pi)
            - 0.5 * N * np.linalg.slogdet(X.T @ X)[1] + 0.5 * N * nu * np.log(2)
            + multigammaln(nu / 2, N) - 0.5 * nu * np.linalg.slogdet(S)[1])


def log_ml(Y, X, s2, lam, linhas=None):
    N = Y.shape[1]
    Yd, Xd = dummies(s2, lam, N)
    if linhas is not None:
        Y, X = Y[linhas], X[linhas]
    return _const(np.vstack([Y, Yd]), np.vstack([X, Xd])) - _const(Yd, Xd)


def log_ml_sequencial(Y, X, s2, lam):
    N = Y.shape[1]
    Yd, Xd = dummies(s2, lam, N)
    Z, W, total = Yd.copy(), Xd.copy(), 0.0
    for t in range(Y.shape[0]):
        K = W.shape[1]
        V = np.linalg.inv(W.T @ W)
        B = V @ W.T @ Z
        S = (Z - W @ B).T @ (Z - W @ B)
        nu = Z.shape[0] - K - N + 1
        e = Y[t] - X[t] @ B
        Psi = S * (1 + X[t] @ V @ X[t]) / nu
        total += (gammaln((nu + N) / 2) - gammaln(nu / 2) - 0.5 * N * np.log(nu * np.pi)
                  - 0.5 * np.linalg.slogdet(Psi)[1] - 0.5 * (nu + N) * np.log1p(e @ np.linalg.solve(Psi, e) / nu))
        Z, W = np.vstack([Z, Y[t:t + 1]]), np.vstack([W, X[t:t + 1]])
    return total


def otimo(Y, X, s2, linhas=None):
    r = minimize_scalar(lambda z: -log_ml(Y, X, s2, np.exp(z), linhas), bounds=(np.log(0.005), np.log(2.0)),
                        method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def main():
    os.makedirs(OUT, exist_ok=True)
    linhas, decisao = [], []
    for painel, csv in [("11var (principal)", "painel_core_11var_{}_sa.csv"), ("12var", "painel_core_12var_{}_sa.csv")]:
        for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, _, dates, y = ba.preparar(csv.format(conv))
            Y, X, s2 = montar(y)
            per = decimal_para_trimestre(dates)
            sem_pandemia = ~((per >= pd.Period("2020Q1", freq="Q")) & (per <= pd.Period("2021Q4", freq="Q")))
            if painel.startswith("11var") and conv == "medias_trimestrais":
                fechada, seq = log_ml(Y, X, s2, 0.05), log_ml_sequencial(Y, X, s2, 0.05)
                print(f"conferencia (11var, media, lambda 0,05): forma fechada {fechada:.6f} | sequencial {seq:.6f} | dif {abs(fechada - seq):.1e}")
                assert abs(fechada - seq) < 1e-6
            for amostra, sel in [("inteira", None), ("sem 2020T1-2021T4", np.where(sem_pandemia)[0])]:
                curva = {lam: log_ml(Y, X, s2, lam, sel) for lam in GRADE}
                lam_otimo = otimo(Y, X, s2, sel)
                linhas.append(dict(painel=painel, conv=conv, amostra=amostra, lambda_otimo=lam_otimo,
                                   logML_otimo=log_ml(Y, X, s2, lam_otimo, sel),
                                   **{f"logML_{lam}": v for lam, v in curva.items()}))
                if painel.startswith("11var") and amostra == "inteira":
                    decisao.append(FAIXA[0] <= lam_otimo <= FAIXA[1])
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(OUT, "verossimilhanca_marginal.csv"), index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(df[["painel", "conv", "amostra", "lambda_otimo", "logML_otimo", "logML_0.05", "logML_0.1", "logML_0.3", "logML_0.5"]].to_string(index=False))
    print("\nREGRA: " + ("otimo dentro de [0,03; 0,15] nas duas conversoes -> manter lambda = 0,05"
                         if all(decisao) else "otimo fora de [0,03; 0,15] -> mostrar 0,05 e o otimo lado a lado"))


if __name__ == "__main__":
    main()
