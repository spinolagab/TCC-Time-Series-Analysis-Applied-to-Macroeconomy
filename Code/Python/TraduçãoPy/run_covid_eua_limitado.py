"""
Teste LIMITADO da COVID para os EUA, so com o que a amostra permite.

A planilha dos autores termina em 2020T1: ela contem o estresse financeiro de marco de 2020, mas
NAO o colapso real de 2020T2. Este script compara, para o Sign+Narrative:
  - narrativa de 2008T3-T4 (artigo)
  - narrativa de 2019T4-2020T1 (marco de 2020, no fim da amostra)
Cholesky e Penalty Function nao dependem da janela. Nada existente e alterado; saidas em Plots/COVID/.
Poucos sorteios (200) porque a aceitacao americana e baixa (~0,1%).

Uso:  python run_covid_eua_limitado.py
"""
import contextlib
import io
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_func"))

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
import FSR_financial_shock_sign_restriction_narrative_change as fsr  # noqa: E402

_hd = {}
_orig = fsr.Historical_decomposition


def _cap(*a, **k):
    out = _orig(*a, **k)
    _hd["HD"] = out[0]
    return out


fsr.Historical_decomposition = _cap

r = GenerateBasicResults("0", "0")
y, lam, dates = r["y"], r["lambda"], np.asarray(r["dates"])
targets = np.concatenate([[0], r["fin_target_variable_pos"]])
i = lambda alvo: int(np.argmin(np.abs(dates - alvo)))  # noqa: E731
print(f"amostra: {dates[0]:.2f} .. {dates[-1]:.2f} ({len(dates)} trimestres); lambda = {lam:.4f}")
print(f"EBP: 2019T4 -> 2020T1 = {y[i(2019.75), 15]:+.2f} -> {y[i(2020.0), 15]:+.2f}   |   2008T3 -> T4 = {y[i(2008.5), 15]:+.2f} -> {y[i(2008.75), 15]:+.2f}")

JANELAS = {"2008T3-T4": (i(2008.5), i(2008.75)), "2019T4-2020T1": (i(2019.75), i(2020.0))}
res = {}
for nome, (q3, q4) in JANELAS.items():
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            _, _, sd_all, _, _, _ = BN_BVAR_Fshock(
                y, 4, lam, 1, targets, "Decomposition", "FRS_Sign_Narrative", n_sign_draws=200, sign_seed=0,
                narr_q3=q3, narr_q4=q4, narr_end=q4 + 1, sign_max_trials=4_000_000)
        cyc = np.mean(np.asarray(sd_all["cycle"]), axis=3)[:, 0, 0]
        taxa = re.findall(r"taxa de aceitacao ~([\d.]+)%", buf.getvalue())[-1]
    except RuntimeError:
        cyc, taxa = np.full(len(dates), np.nan), "inviável"
    tv = _hd["HD"].sum(axis=0)
    res[nome] = dict(cyc=cyc, taxa=taxa, delta=tv[q4, 15] - tv[q3, 15])
    print(f"narrativa {nome}: variacao do EBP (HD) = {res[nome]['delta']:+.2f}; aceitacao = {taxa}%")

gap = r["BN_cycle"][:, 0]
ch = r["shock_decom_cholesky"]["cycle"][:, 15, 0]
pf = r["shock_decom_PF"]["cycle"][:, 0, 0]
print("\ncontribuicao do choque financeiro ao hiato do PIB dos EUA (Cholesky e PF nao dependem da janela)")
print(f"{'trimestre':10s} {'hiato':>7s} {'Chol':>6s} {'PF':>6s} {'Sinal(narr 2008)':>17s} {'Sinal(narr 2020)':>17s}")
for rot, alvo in [("2008T4", 2008.75), ("2009T1", 2009.0), ("2019T4", 2019.75), ("2020T1", 2020.0)]:
    k = i(alvo)
    print(f"{rot:10s} {gap[k]:+7.2f} {ch[k]:+6.2f} {pf[k]:+6.2f} {res['2008T3-T4']['cyc'][k]:+17.2f} {res['2019T4-2020T1']['cyc'][k]:+17.2f}")
a, b = res["2008T3-T4"]["cyc"], res["2019T4-2020T1"]["cyc"]
if not np.isnan(b).any():
    print(f"\ncorrelacao entre as duas series de contribuicao (Sinal): {np.corrcoef(a, b)[0, 1]:+.2f}")

os.makedirs("Plots/COVID", exist_ok=True)
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(dates, gap, "-k", lw=2, label="hiato do PIB (EUA)")
ax.plot(dates, a, color="tab:red", label="contribuição (Sinal), narrativa 2008T3-T4")
ax.plot(dates, b, color="tab:blue", label="contribuição (Sinal), narrativa 2019T4-2020T1")
ax.axhline(0, color="k", lw=1)
ax.set_xlim(1995, dates[-1] + 0.5)
ax.legend(fontsize=8)
ax.set_title("EUA: Sign+Narrative com narrativa de 2008 versus março de 2020 (amostra termina em 2020T1)")
fig.tight_layout()
fig.savefig("Plots/COVID/EUA_sign_janela_2008_vs_2020.png")
