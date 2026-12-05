"""
Issue #6 (fechamento): o BN_cycle (hiato) nao depende da ancora do choque
financeiro -- confirmado por inspecao direta de BN_BVAR_Fshock.py (BN_cycle
e calculado na linha ~150, antes de qualquer uso de financial_shock_idx).
Logo, a decisao da ancora (issue #8) nao muda em nada os numeros ja
calculados em comparar_ciclos_br_eua.py / comparar_ciclos_br_eua_rolling.py.

A unica coisa que ainda poderia mudar o hiato do PIB e a COMPOSICAO do
painel (quantas variaveis, com ou sem EMBI/FBKF/termos de troca) -- isso sim
afeta a estimacao conjunta do BVAR. Este script fecha essa duvida: compara
BN_cycle(PIB) do painel core de 11 variaveis (usado em comparar_ciclos_br_eua.py)
contra os painéis de 12/13 variaveis (com EMBI, com FBKF, com termos de
troca), na janela comum com os EUA (2003T1-2020T1, que e o fator limitante
de qualquer forma -- o EMBI so trunca em 2024T2, a frente dessa janela).

Nao altera nenhum arquivo existente.

Uso:  python verificar_painel_final_6.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import br_ancora as ba  # noqa: E402
from run_br_embi import RR11, RR12, FIN12  # noqa: E402

JANELA = ("2003-01-01", "2020-01-01")

PAINEIS = {
    "11var (core, sem EMBI/FBKF/TT)": dict(csv="painel_core_11var_{conv}_sa.csv", anchor="Credito",
                                            targets=["Ibovespa"], rr=RR11,
                                            fin=["Credito", "Ibovespa", "Volatilidade_VIX"]),
    "12var (com EMBI)": dict(csv="painel_core_12var_{conv}_sa.csv", anchor="Credito",
                              targets=["Credito", "Ibovespa"], rr=RR12, fin=FIN12),
    "12var (com FBKF)": dict(csv="painel_core_12var_{conv}_comFBKF_sa.csv", anchor="Credito",
                              targets=["Ibovespa"], rr=RR11, fin=["Credito", "Ibovespa", "Volatilidade_VIX"]),
    "12var (com termos de troca)": dict(csv="painel_core_12var_{conv}_comTT_sa.csv", anchor="Credito",
                                         targets=["Ibovespa"], rr=RR11, fin=["Credito", "Ibovespa", "Volatilidade_VIX"]),
}


def hiato_na_janela(res):
    dt = res["dates"]
    cyc = pd.Series(res["BN"][:, 0], index=dt)
    anos = np.floor(dt).astype(int)
    mes = np.round((dt - anos) * 12).astype(int) + 1
    per = pd.PeriodIndex([pd.Period(year=a, month=m, freq="Q") for a, m in zip(anos, mes)], freq="Q")
    s = pd.Series(res["BN"][:, 0], index=per)
    s = s[~s.index.duplicated()]
    j0, j1 = pd.Period(JANELA[0], freq="Q"), pd.Period(JANELA[1], freq="Q")
    return s.loc[(s.index >= j0) & (s.index <= j1)]


def main():
    for conv in ["medias_trimestrais", "ultimo_mes_trimestre"]:
        print(f"\n=== {conv} ===")
        base = None
        series = {}
        for nome, cfg in PAINEIS.items():
            try:
                res = ba.rodar(cfg["csv"].format(conv=conv), cfg["anchor"], cfg["targets"], cfg["rr"], cfg["fin"],
                                lam_fixo=0.05)
            except FileNotFoundError:
                print(f"  {nome}: arquivo nao encontrado, pulando")
                continue
            s = hiato_na_janela(res)
            series[nome] = s
            if base is None:
                base = nome
        ref = series[base]
        print(f"  referencia: {base} ({len(ref)} trimestres, sd={ref.std():.3f})")
        for nome, s in series.items():
            if nome == base:
                continue
            df = pd.concat([ref, s], axis=1, keys=["ref", "alt"]).dropna()
            c = df["ref"].corr(df["alt"])
            print(f"  {nome:32s} corr(PIB, ref)={c:+.3f}  sd={s.std():.3f}  n_comum={len(df)}")


if __name__ == "__main__":
    main()
