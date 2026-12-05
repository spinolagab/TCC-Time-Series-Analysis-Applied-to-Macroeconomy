"""
Complemento de run_br_sensibilidade_covid.py:
 (a) concordancia entre metodos (Chol x PF, Chol x Sinal, PF x Sinal) em cada fim de amostra, nas duas ancoras;
 (b) quais quebras de media (supFadjustment) sao detectadas em cada fim de amostra -- o salto da correlacao
     PIB x Ibovespa entre 2023T4 e 2024T2 pode ser uma mudanca discreta de pre-processamento.
Uso:  python run_br_sens_extra.py
"""
import contextlib
import io
import re
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR12, FIN12  # noqa: E402

LAM = 0.05
ENDS = {"2019T4": "2019-12-01", "2021T4": "2021-12-01", "2022T4": "2022-12-01", "2023T4": "2023-12-01", "2024T2": "2024-06-01"}

print("=== (b) quebras de media detectadas pelo supFadjustment (painel 12var, conversao por media) ===")
quebras = {}
for rot, fim in ENDS.items():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ba.preparar("painel_core_12var_medias_trimestrais_sa.csv", (), fim)
    quebras[rot] = dict(re.findall(r"(\S+?)break date = ([\d.]+)", buf.getvalue()))
variaveis = sorted({v for q in quebras.values() for v in q})
print(f"{'variavel':22s}" + "".join(f"{r:>9s}" for r in ENDS))
for v in variaveis:
    print(f"{v:22s}" + "".join(f"{quebras[r].get(v, '-'):>9s}" for r in ENDS))

print("\n=== (a) concordancia entre metodos por fim de amostra (lambda 0,05) ===")
print(f"{'conversao':9s} {'ancora':8s} {'fim':7s} {'c(C,PF)':>8s} {'c(C,S)':>7s} {'c(PF,S)':>8s}")
for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
    for anc in ["Credito", "EMBI"]:
        for rot, fim in ENDS.items():
            r = ba.rodar(f"painel_core_12var_{conv}_sa.csv", anc, ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=LAM, fim=fim)
            ch, pf, sg = ba.contribuicoes(r, 0)
            print(f"{conv[:8]:9s} {anc:8s} {rot:7s} {np.corrcoef(ch, pf)[0, 1]:+8.2f} {np.corrcoef(ch, sg)[0, 1]:+7.2f} {np.corrcoef(pf, sg)[0, 1]:+8.2f}")
