"""
Roda o pipeline brasileiro (Beveridge-Nelson + Cholesky + Penalty Function +
Sign/Narrative) com QUALQUER variavel como ancora do choque financeiro, sobre um
painel CSV. Serve para comparar ancoras nos mesmos dados sem tocar em
GenerateBasicResults_BR.py (que continua reproduzindo os resultados com o
Credito como ancora, sem alteracao).

Regras herdadas do lado brasileiro (ver GenerateBasicResults_BR.py):
 - restricao de Investimento removida; janela narrativa 2008T3-2008T4;
 - Selic e IPCA sem restricao de sinal.
"""
import contextlib
import io
import os
import re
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
import matplotlib.pyplot as plt  # noqa: E402
from scipy.optimize import fmin  # noqa: E402
from scipy.stats import ttest_ind  # noqa: E402

from BN_BVAR_oos_RMSE import BN_BVAR_oos_RMSE  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from supFadjustment import supFadjustment  # noqa: E402
import FSR_financial_shock_sign_restriction_narrative_change as fsr  # noqa: E402

_hd = {}
_orig_hd = fsr.Historical_decomposition


def _captura_hd(*a, **k):
    out = _orig_hd(*a, **k)
    _hd["HD"] = out[0]
    return out


fsr.Historical_decomposition = _captura_hd


def _ler(csv, drop=(), fim=None, inicio=None):
    painel = pd.read_csv(os.path.join(_THIS, csv), parse_dates=["data"]).drop(columns=list(drop))
    if inicio is not None:
        painel = painel[painel["data"] >= pd.Timestamp(inicio)].reset_index(drop=True)
    if fim is not None:
        painel = painel[painel["data"] <= pd.Timestamp(fim)].reset_index(drop=True)
    var = [c for c in painel.columns if c != "data"]
    dt = painel["data"]
    dates = dt.dt.year.values + (dt.dt.month.values - 1) / 12.0
    return painel, var, dt, dates, painel[var].values.astype(float)


def _ajuste_em(serie, dates, data_quebra):
    # mesma recentragem de supFadjustment, com a data dada em vez de estimada
    if not dates[0] < data_quebra <= dates[-1]:
        return serie  # quebra fora desta amostra: nao ha mudanca de media a remover
    T = len(serie)
    k = int(np.argmin(np.abs(dates - data_quebra)))
    X = np.column_stack([np.ones(T), (np.arange(T) < k).astype(float)])
    return serie - X @ np.linalg.lstsq(X, serie, rcond=None)[0]


def detectar_quebras(csv, drop=(), fim=None, inicio=None):
    """Quebras que preparar() aplicaria nesta amostra: {variavel: data decimal da quebra}."""
    _, var, _, dates, y = _ler(csv, drop, fim, inicio)
    T = y.shape[0]
    t = int(np.floor(T / 2 + 0.5))
    lo, hi = int(np.ceil(0.15 * T)) - 1, int(np.floor(0.85 * T))
    out = {}
    for j, nome in enumerate(var):
        if ttest_ind(y[:t, j], y[t:, j], equal_var=True, nan_policy="omit")[1] >= 0.1:
            continue
        s = y[:, j]
        ssr_r = np.sum((s - s.mean()) ** 2)
        f = np.zeros(T)
        for jj in range(2, T + 1):
            X = np.column_stack([np.ones(T), (np.arange(T) < jj - 1).astype(float)])
            ssr = np.sum((s - X @ np.linalg.lstsq(X, s, rcond=None)[0]) ** 2)
            f[jj - 1] = (ssr_r - ssr) / (ssr / (T - 2))
        out[nome] = float(dates[int(np.where(f == f[lo:hi].max())[0][0])])
    return out


def preparar(csv, drop=(), fim=None, inicio=None, quebras=None):
    """quebras: None (padrao) decide e estima as quebras de media nesta amostra, como no codigo
    original; um dict {variavel: data decimal} aplica exatamente esse conjunto (variaveis fora do
    dict ficam sem ajuste) -- usado para fixar o pre-processamento entre amostras."""
    painel, var, dt, dates, y = _ler(csv, drop, fim, inicio)
    T, N = y.shape

    if quebras is not None:
        for j, nome in enumerate(var):
            if quebras.get(nome) is not None:
                y[:, j] = _ajuste_em(y[:, j], dates, quebras[nome])
        return painel, var, dt, dates, y

    t = int(np.floor(T / 2 + 0.5))
    for j in range(N):
        _, pv = ttest_ind(y[:t, j], y[t:, j], equal_var=True, nan_policy="omit")
        if pv < 0.1:
            y[:, j] = supFadjustment(y[:, j], dates, var[j])
    return painel, var, dt, dates, y


def curva_lambda(csv, drop=(), grid=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0),
                 p=4, n_train=80):
    """Criterio do artigo (variancia do erro de previsao 1 passo a frente do PIB) para cada lambda."""
    _, _, _, _, y = preparar(csv, drop)
    return [(g, float(BN_BVAR_oos_RMSE(y, p, g, 1, 0, n_train=n_train))) for g in grid]


def rodar(csv, anchor, targets, rr, fin_vars, drop=(), n_sign_draws=1000, sign_seed=0, p=4,
          lam_fixo=None, n_train=80, fim=None, inicio=None, narr=("2008-09-01", "2008-12-01"),
          max_trials_sign=1_500_000, investment_idx=None, quebras=None, excluir_estimacao=None):
    """fim/inicio: data de corte do final/inicio da amostra (None = sem corte); narr: par de
    trimestres consecutivos da restricao narrativa (padrao 2008T3-2008T4, como no artigo);
    investment_idx: posicao do Investimento no painel, para a restricao Investimento/PIB >= 1
    usada so pela FRS_Sign_Narrative (Cholesky e Penalty_Function nao leem isso -- ver nota no
    .tex). None preserva o comportamento anterior (sem essa restricao)."""
    painel, var, dt, dates, y = preparar(csv, drop, fim, inicio, quebras=quebras)
    T, N = y.shape
    # excluir_estimacao: (inicio, fim) de trimestres fora da estimacao dos coeficientes (ex. ('2020Q1','2021Q4'));
    # None = comportamento anterior. Ver BN_BVAR_Fshock(linhas_estimacao=...).
    le = None
    if excluir_estimacao is not None:
        per = pd.PeriodIndex([pd.Period(year=int(np.floor(d)), month=int(round((d % 1) * 12)) + 1, freq='Q') for d in dates])
        le = np.where(~((per >= pd.Period(excluir_estimacao[0], freq='Q')) & (per <= pd.Period(excluir_estimacao[1], freq='Q'))))[0]

    idx = {n: i for i, n in enumerate(var)}
    a = idx[anchor]
    tg = np.array([0] + [idx[n] for n in targets])
    fin = [idx[n] for n in fin_vars]
    RR = np.array([rr.get(n, 0.0) for n in var], dtype=float)
    q3 = int(painel.index[dt == pd.Timestamp(narr[0])][0])
    q4 = int(painel.index[dt == pd.Timestamp(narr[1])][0])
    assert q4 == q3 + 1, "a janela narrativa precisa ser de dois trimestres consecutivos"
    qend = q4 + 1

    lam = lam_fixo if lam_fixo is not None else fmin(
        lambda x: BN_BVAR_oos_RMSE(y, p, x[0], 1, 0, n_train=n_train), x0=np.array([0.0]),
        disp=False, xtol=1e-8, ftol=1e-4)[0]

    BN, _, sd_chol, _, _, cc_chol = BN_BVAR_Fshock(
        y, p, lam, 1, tg, "Decomposition", "Cross_Correlations", "Choleski",
        financial_shock_idx=a, linhas_estimacao=le)
    _, _, sd_pf, _, _, cc_pf = BN_BVAR_Fshock(
        y, p, lam, 1, tg, "Decomposition", "Cross_Correlations", "Penalty_Function",
        financial_shock_idx=a, pf_second_idx=None, linhas_estimacao=le)

    buf = io.StringIO()
    inviavel = False
    try:
        with contextlib.redirect_stdout(buf):
            _, _, sd_sign_all, _, _, _ = BN_BVAR_Fshock(
                y, p, lam, 1, tg, "Decomposition", "FRS_Sign_Narrative",
                n_sign_draws=n_sign_draws, sign_seed=sign_seed, financial_shock_idx=a,
                sign_restriction_vector=RR, investment_idx=investment_idx,
                narr_q3=q3, narr_q4=q4, narr_end=qend, sign_max_trials=max_trials_sign, linhas_estimacao=le)
    except RuntimeError:
        # a restricao narrativa nao encontrou sorteios dentro do limite de tentativas
        inviavel = True
        nan_cycle = np.full(sd_chol["cycle"].shape + (2,), np.nan)
        sd_sign_all = {"cycle": nan_cycle, "trend": nan_cycle}
    taxa = re.findall(r"taxa de aceitacao ~([\d.]+)%", buf.getvalue())
    tv = _hd["HD"].sum(axis=0)

    BN_nf = BN_BVAR_Fshock(np.delete(y.copy(), fin, axis=1), p, lam, 1, np.array([0]), linhas_estimacao=le)[0]

    return dict(var=var, dates=dates, y=y, BN=BN, BN_nf=BN_nf, lam=lam, anchor=anchor, a=a,
                targets=list(targets), tg=tg, chol=sd_chol, pf=sd_pf,
                sign={"cycle": np.mean(np.asarray(sd_sign_all["cycle"]), axis=3)},
                sign_all=sd_sign_all, cc_chol=cc_chol, cc_pf=cc_pf,
                delta=float(tv[q4, a] - tv[q3, a]),
                taxa="inviável" if inviavel else (taxa[-1] if taxa else "?"))


def contribuicoes(res, k=0):
    a = res["a"]
    return (res["chol"]["cycle"][:, a, k], res["pf"]["cycle"][:, 0, k], res["sign"]["cycle"][:, 0, k])


def metricas(res):
    cyc = res["BN"][:, 0]
    ch, pf, sg = contribuicoes(res, 0)
    d = res["dates"]
    m = dict(lam=res["lam"], delta=res["delta"], taxa=res["taxa"], sd_hiato=cyc.std(),
             r_chol=ch.std() / cyc.std(), r_pf=pf.std() / cyc.std(), r_sign=sg.std() / cyc.std(),
             c_chol_pf=np.corrcoef(ch, pf)[0, 1], c_chol_sign=np.corrcoef(ch, sg)[0, 1],
             c_pf_sign=np.corrcoef(pf, sg)[0, 1])
    for rot, alvo in [("2008T4", 2008 + 11 / 12), ("2009T1", 2009 + 2 / 12),
                      ("2020T1", 2020 + 2 / 12), ("2020T2", 2020 + 5 / 12)]:
        i = int(np.argmin(np.abs(d - alvo)))
        m[rot] = (cyc[i], ch[i], pf[i], sg[i])
    return m


def _tres_paineis(res, k, titulo, arquivo, var_idx):
    d, BN = res["dates"], res["BN"]
    ch, pf, sg = contribuicoes(res, k)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (nome, s) in zip(axes, {"Cholesky": ch, "Penalty Function": pf, "Sign Restrictions": sg}.items()):
        ax.bar(d, s, color="r", edgecolor="r", width=0.18)
        ax.plot(d, BN[:, var_idx], "-k", linewidth=2)
        ax.axhline(0.0, color="k", linewidth=1)
        ax.set_xlim(d.min(), d.max())
        ax.set_title(nome)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(arquivo)
    plt.close(fig)


def figuras(res, out, tag, rotulo):
    os.makedirs(out, exist_ok=True)
    var, d = res["var"], res["dates"]
    _tres_paineis(res, 0, f"Contribuição do choque financeiro (âncora: {res['anchor']}) para o hiato do PIB (BR) - {rotulo}",
                  f"{out}/{tag}_Figura6_choque_financeiro_PIB.png", 0)
    for k, nome in enumerate(res["targets"], start=1):
        _tres_paineis(res, k, f"Contribuição do choque financeiro (âncora: {res['anchor']}) para o ciclo de {nome} (BR) - {rotulo}",
                      f"{out}/{tag}_Figura8_choque_financeiro_{nome}.png", res["tg"][k])
    plt.figure(figsize=(10, 5))
    plt.plot(d, res["BN"][:, 0], "-r", linewidth=2, label=f"BVAR {len(var)} variáveis")
    plt.plot(d, res["BN_nf"][:, 0], "-.b", linewidth=1.5, label="BVAR sem variáveis financeiras")
    plt.axhline(0.0, color="k", linewidth=1)
    plt.legend()
    plt.title(f"Ciclo BN (BR) - PIB - {rotulo}")
    plt.tight_layout()
    plt.savefig(f"{out}/{tag}_BN_Cycle_PIB.png")
    plt.close()

    names = ["PIB"] + res["targets"]
    cc, cp = res["cc_chol"], res["cc_pf"]
    sda = res["sign_all"]["cycle"]
    n_t, n_d = sda.shape[2], sda.shape[3]
    pct = np.full((n_t, n_t), np.nan)
    for i in range(n_t):
        for k in range(n_t):
            c = [np.corrcoef(sda[4:, 0, i, j], sda[:-4, 0, k, j])[0, 1] for j in range(n_d)]
            pct[k, i] = 100 * np.mean(np.array(c) < 0)
    linhas = [f"TABELA 1 (BR) - {rotulo}", f"Ancora do choque financeiro: {res['anchor']}. Alvos: {', '.join(names)}", "",
              "Correlacoes incondicionais - contemporanea:", str(np.round(cc["unconditional_contemporaneous"], 3)),
              "Correlacoes incondicionais - 4 trimestres de defasagem:", str(np.round(cc["lag_4_unconditional_Xcorrel"], 3)), "",
              "Condicionais ao choque financeiro (4 defasagens) - Cholesky:", str(np.round(cc["lag_4_conditional_Xcorrel"], 3)),
              "Condicionais - Penalty Function:", str(np.round(cp["lag_4_conditional_Xcorrel"], 3)), "",
              f"Sign Restrictions - % dos {n_d} sorteios com correlacao NEGATIVA (t-4 nas linhas, t nas colunas):", str(np.round(pct, 1))]
    with open(f"{out}/{tag}_Tabela1_BR.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")

    if "EMBI" in var:
        i = var.index("EMBI")
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(d, res["y"][:, i], "-b"); axes[0].set_title("EMBI+ Risco-Brasil (p.p., após ajuste de quebra de média) - painel")
        axes[1].plot(d, res["BN"][:, i], "-r", linewidth=2); axes[1].axhline(0, color="k", lw=1)
        axes[1].set_title("Ciclo BN do EMBI")
        fig.tight_layout(); fig.savefig(f"{out}/{tag}_EMBI_serie_e_ciclo.png"); plt.close(fig)
