"""
Regera as figuras do artigo (Artigo_v5_corrigido) num estilo unico: rotulos em portugues, virgula
decimal, sem titulo dentro da imagem (o titulo fica na legenda do LaTeX), fonte Latin Modern (a do
texto), paleta Brasil #eb6834 / EUA #2a78d6, tinta #2b2a27, cinza #8a8984, recessoes #d9d9d6.
Cada figura e desenhada na largura em que entra no artigo (texto de 16 cm), para a letra sair no
mesmo tamanho em todas.

Os dados sao os MESMOS das rotinas que geraram os numeros do texto -- so muda a apresentacao:
  sa_pib                 validar_sazonal_oficial.py (PIB, medias trimestrais)
  hiato_eua              GenerateBasicResults('0','0'): BN_cycle e BN_cycle_no_finance
  hiato_br_sem_ajuste    GenerateBasicResults_BR(medias, sem identificacao, sem ajuste sazonal)
  hiatos_datacao         concordancia_br_eua.py (CODACE/NBER, mesmo hiato do Brasil)
  comparacao_ancoras     run_br_comparacao_ancoras_final.py (medias trimestrais, lambda 0,05)
  hiatos_br_eua, correlacoes_defasadas, correlacao_movel
                         comparar_ciclos_br_eua.py e comparar_ciclos_br_eua_rolling.py
  contrafactuais         figura_contrafactuais_c.py (CSVs de posterior_contrafactuais.py e
                         artigo_prepandemia.py)
  hiato_com_sem_financeiras (21/10)  analogo da Figura 5 de BRW: BN_cycle e BN_cycle_no_finance (EUA);
                         br_ancora.rodar(...)["BN_nf"] da especificacao principal (Brasil)
  ancoras_adotadas (21/10)  mesmos dados de comparacao_ancoras, so as linhas A e B, com a
                         combinacao adotada em destaque
No artigo de 21/10 (main_v7) entram fig01, fig04, fig07, fig08, fig09, fig10 e fig11.

As series calculadas ficam em cache (Plots/Artigo_v5/figuras/dados_figuras.npz); rodar com
--recalcular para refazer as estimacoes. Figuras ja gravadas nao sao regravadas (use --forcar).

Uso:  python figuras_artigo.py [--recalcular]
"""
import contextlib
import io
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import ticker  # noqa: E402

import br_ancora as ba  # noqa: E402
import build_panel as bp  # noqa: E402
from GenerateBasicResults import GenerateBasicResults  # noqa: E402
from GenerateBasicResults_BR import GenerateBasicResults_BR  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from comparar_ciclos_br_eua import decimal_para_trimestre  # noqa: E402
from concordancia_br_eua import REC_BR, REC_EUA, _TRAD  # noqa: E402
from run_br_embi import RR11, RR12, FIN12  # noqa: E402
from validar_sazonal_oficial import CODIGOS, baixar, crescimento  # noqa: E402

_THIS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_THIS, "Plots", "Artigo_v5", "figuras")
CACHE = os.path.join(OUT, "dados_figuras.npz")
CSV_C = os.path.join(_THIS, "Plots", "Artigo_v5")

BRASIL, EUA, TINTA, CINZA, RECESSAO = "#eb6834", "#2a78d6", "#2b2a27", "#8a8984", "#d9d9d6"
GRADE = "#e4e3df"
LARGURA = 16 / 2.54  # largura do texto do artigo, em polegadas
JANELA_BR_EUA = (pd.Period("2003Q1", freq="Q"), pd.Period("2020Q1", freq="Q"))

# Texto composto pelo proprio LaTeX (lmodern), igual ao do artigo: o matplotlib nao aplica o kerning
# GPOS das fontes OTF e o Latin Modern sai com as letras espacadas. Exige latex, dvipng e ghostscript.
plt.rcParams.update({
    "text.usetex": True, "font.family": "serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": CINZA, "axes.linewidth": 0.6, "axes.labelcolor": TINTA, "text.color": TINTA,
    "xtick.color": TINTA, "ytick.color": TINTA, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def _num(v, _=None):
    # virgula decimal em modo matematico ({,} evita o espaco que o LaTeX poe depois da virgula)
    return "$" + f"{round(v, 6):g}".replace(".", "{,}") + "$"


VIRGULA = ticker.FuncFormatter(_num)


def estilo(ax, grade="y", y_virgula=True, x_virgula=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grade:
        ax.grid(axis=grade, color=GRADE, lw=0.5)
        ax.set_axisbelow(True)
    if y_virgula:
        ax.yaxis.set_major_formatter(VIRGULA)
    if x_virgula:
        ax.xaxis.set_major_formatter(VIRGULA)


def legenda_acima(ax):
    h, _ = ax.get_legend_handles_labels()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(h), borderaxespad=0.2, handlelength=2.2,
              columnspacing=1.6)


def zero(ax):
    ax.axhline(0, color=TINTA, lw=0.7, zorder=1)


def silencioso(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def serie(valores, dates):
    s = pd.Series(np.asarray(valores, dtype=float), index=decimal_para_trimestre(np.asarray(dates)))
    return s[~s.index.duplicated()]


# ---------------------------------------------------------------------------------------------
# dados
# ---------------------------------------------------------------------------------------------
def calcular():
    d = {}
    cwd = os.getcwd()
    os.chdir(_TRAD)  # GenerateBasicResults le o xlsx por caminho relativo
    try:
        r = silencioso(GenerateBasicResults, "0", "0")
    finally:
        os.chdir(cwd)
    d["eua_dates"], d["eua_bn"], d["eua_bn_nf"] = r["dates"], r["BN_cycle"][:, 0], r["BN_cycle_no_finance"][:, 0]
    print("EUA ok", flush=True)

    r = silencioso(GenerateBasicResults_BR, "medias_trimestrais", run_identification=False, seasonal_adjusted=False)
    d["brns_dates"], d["brns_bn"], d["brns_bn_nf"] = r["dates"], r["BN_cycle"][:, 0], r["BN_cycle_no_finance"][:, 0]
    d["brns_lam"] = r["lambda"]
    r = silencioso(GenerateBasicResults_BR, "medias_trimestrais", run_identification=False, seasonal_adjusted=True)
    d["br_dates"], d["br_bn"], d["br_lam"] = r["dates"], r["BN_cycle"][:, 0], r["lambda"]
    print("Brasil (hiatos) ok", flush=True)

    csv12, csv11 = "painel_core_12var_medias_trimestrais_sa.csv", "painel_core_11var_medias_trimestrais_sa.csv"
    fin11 = ["Credito", "Ibovespa", "Volatilidade_VIX"]
    especs = {
        "embi": silencioso(ba.rodar, csv12, "EMBI", ["Credito", "Ibovespa"], RR12, FIN12, lam_fixo=0.05),
        "cred12": silencioso(ba.rodar, csv12, "Credito", ["Ibovespa"], RR11, fin11, lam_fixo=0.05),
        "cred11": silencioso(ba.rodar, csv11, "Credito", ["Ibovespa"], RR11, fin11, lam_fixo=0.05),
    }
    for k, res in especs.items():
        ch, pf, sg = ba.contribuicoes(res, 0)
        d[f"{k}_dates"], d[f"{k}_bn"], d[f"{k}_ch"], d[f"{k}_pf"], d[f"{k}_sg"] = res["dates"], res["BN"][:, 0], ch, pf, sg
    d["cred11_bn_nf"] = especs["cred11"]["BN_nf"][:, 0]
    print("Comparacao de ancoras ok", flush=True)
    return d


def hiato_sem_financeiras_br():
    """Hiato da especificacao principal (11 var., medias, lambda 0,05) sem Credito, Ibovespa e volatilidade --
    o mesmo BN_nf que br_ancora.rodar calcula, sem refazer a identificacao."""
    _, var, _, _, y = silencioso(ba.preparar, "painel_core_11var_medias_trimestrais_sa.csv")
    fin = [var.index(v) for v in ("Credito", "Ibovespa", "Volatilidade_VIX")]
    return BN_BVAR_Fshock(np.delete(y.copy(), fin, axis=1), 4, 0.05, 1, np.array([0]))[0][:, 0]


def carregar(recalcular):
    if not recalcular and os.path.exists(CACHE):
        d = dict(np.load(CACHE))
        if "cred11_bn_nf" not in d:  # cache anterior as figuras de 21/10
            d["cred11_bn_nf"] = hiato_sem_financeiras_br()
            np.savez(CACHE, **d)
        return d
    d = calcular()
    np.savez(CACHE, **d)
    return d


# ---------------------------------------------------------------------------------------------
# figuras
# ---------------------------------------------------------------------------------------------
def fig_sa_pib(altura=2.1):
    oficial = baixar("PIB", CODIGOS["PIB"])
    oficial.index = oficial.index.to_period("Q").asfreq("M", "end").to_timestamp()
    oficial = crescimento(oficial)
    sa = pd.read_csv(os.path.join(bp.OUT_DIR, "painel_core_11var_medias_trimestrais_sa.csv"), parse_dates=["data"]).set_index("data")["PIB"]
    bruto = pd.read_csv(os.path.join(bp.OUT_DIR, "painel_core_11var_medias_trimestrais.csv"), parse_dates=["data"]).set_index("data")["PIB"]
    oficial = oficial.loc[(oficial.index >= sa.index.min()) & (oficial.index <= sa.index.max())]
    comum = sa.index.intersection(oficial.dropna().index)
    print(f"  sa_pib: corr(oficial, STL) = {np.corrcoef(sa[comum], oficial[comum])[0, 1]:+.3f}, "
          f"corr(oficial, bruto) = {np.corrcoef(bruto[comum], oficial[comum])[0, 1]:+.3f}, n = {len(comum)}")

    fig, ax = plt.subplots(figsize=(LARGURA, altura))
    ax.plot(bruto.index, bruto.values, color=CINZA, lw=0.8, alpha=0.7, label="Série bruta")
    ax.plot(oficial.index, oficial.values, color=TINTA, lw=1.1, ls=(0, (3, 1.6)), label="Dessazonalizada pelo IBGE")
    ax.plot(sa.index, sa.values, color=BRASIL, lw=1.4, label="Ajuste STL do projeto")
    zero(ax)
    estilo(ax)
    ax.set_ylabel(r"Variação trimestral (\%)")
    legenda_acima(ax)
    return fig


def fig_hiato_eua(d):
    datas = d["eua_dates"]
    fig, ax = plt.subplots(figsize=(LARGURA, 2.1))
    ax.plot(datas, d["eua_bn_nf"], color=CINZA, lw=1.1, ls=(0, (3, 1.6)), label="BVAR sem variáveis financeiras")
    ax.plot(datas, d["eua_bn"], color=EUA, lw=1.4, label="BVAR com as 23 variáveis")
    zero(ax)
    estilo(ax)
    ax.set_xlim(datas.min() - 1, datas.max() + 1)
    ax.set_ylabel(r"\% do produto potencial")
    legenda_acima(ax)
    return fig


def fig_hiato_br_sem_ajuste(d):
    datas = d["brns_dates"]
    fig, ax = plt.subplots(figsize=(LARGURA, 2.05))
    ax.plot(datas, d["brns_bn_nf"], color=CINZA, lw=1.1, ls=(0, (3, 1.6)), label="BVAR sem variáveis financeiras")
    ax.plot(datas, d["brns_bn"], color=BRASIL, lw=1.4, label="BVAR com as 11 variáveis")
    zero(ax)
    estilo(ax)
    ax.set_ylabel(r"\% do produto potencial")
    legenda_acima(ax)
    return fig


def _sombrear(ax, rec):
    for a, b in rec:
        ax.axvspan(pd.Period(a, freq="Q").start_time, pd.Period(b, freq="Q").end_time, color=RECESSAO, lw=0, zorder=0)


def fig_datacao(br, eua, altura=3.55):
    fig, axes = plt.subplots(2, 1, figsize=(LARGURA, altura), sharex=True)
    for ax, (pais, s, rec, cor, fonte) in zip(axes, [
            ("Brasil", br[br.index >= JANELA_BR_EUA[0]], REC_BR, BRASIL, "CODACE"),
            ("Estados Unidos", eua[eua.index >= JANELA_BR_EUA[0]], REC_EUA, EUA, "NBER")]):
        _sombrear(ax, rec)
        ax.plot(s.index.to_timestamp(), s.values, color=cor, lw=1.4)
        zero(ax)
        estilo(ax)
        ax.text(0.0, 1.02, f"{pais} (faixas: recessões datadas pelo {fonte})", transform=ax.transAxes,
                fontsize=8.5, ha="left", va="bottom")
    fig.supylabel(r"\% do produto potencial", fontsize=8.5, x=0.01)
    fig.tight_layout(h_pad=1.2)
    return fig


def fig_comparacao(d):
    linhas = [
        ("A) EMBI+ em todos", "embi", ("embi", "embi", "embi")),
        ("B) Crédito em todos", "cred12", ("cred12", "cred12", "cred12")),
        ("C) Híbrido", "cred12", ("cred12", "cred12", "embi")),
        ("D) Crédito, amostra\ncompleta (11 var.)", "cred11", ("cred11", "cred11", "cred11")),
    ]
    metodos = [("Cholesky", "ch"), ("Função de penalidade", "pf"), ("Sinal + narrativa", "sg")]
    fig, axes = plt.subplots(4, 3, figsize=(LARGURA, 6.3), sharex=True, sharey=True)
    for i, (rot, k_hiato, ks) in enumerate(linhas):
        datas_h = pd.to_datetime([pd.Timestamp(int(x), int(round((x % 1) * 12)) + 1, 1) for x in d[f"{k_hiato}_dates"]])
        for j, ((nome, m), k) in enumerate(zip(metodos, ks)):
            ax = axes[i, j]
            datas = pd.to_datetime([pd.Timestamp(int(x), int(round((x % 1) * 12)) + 1, 1) for x in d[f"{k}_dates"]])
            ax.bar(datas, d[f"{k}_{m}"], width=80, color=BRASIL, lw=0, label="Contribuição do choque financeiro")
            ax.plot(datas_h, d[f"{k_hiato}_bn"], color=TINTA, lw=0.9, label="Hiato do PIB")
            zero(ax)
            estilo(ax)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(nome, fontsize=8.5, loc="left")
            if j == 0:
                ax.set_ylabel(rot, fontsize=7.5)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(5))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=0.6, w_pad=0.4)
    return fig


def fig_hiato_com_sem_financeiras(d, altura=3.55):
    """Analogo da Figura 5 de BRW: hiato com e sem as variaveis financeiras, EUA e Brasil."""
    paineis = [("Estados Unidos: 23 e 18 variáveis", d["eua_dates"], d["eua_bn"], d["eua_bn_nf"], EUA),
               (r"Brasil: 11 e 8 variáveis (especificação principal, médias trimestrais, $\lambda = 0{,}05$)",
                d["cred11_dates"], d["cred11_bn"], d["cred11_bn_nf"], BRASIL)]
    fig, axes = plt.subplots(2, 1, figsize=(LARGURA, altura))
    for ax, (rot, datas, com, sem, cor) in zip(axes, paineis):
        ax.plot(datas, sem, color=CINZA, lw=1.1, ls=(0, (3, 1.6)), label="Sem as variáveis financeiras")
        ax.plot(datas, com, color=cor, lw=1.4, label="Com as variáveis financeiras")
        zero(ax)
        estilo(ax)
        ax.set_xlim(datas.min() - 0.5, datas.max() + 0.5)
        ax.text(0.0, 1.03, rot, transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=TINTA, lw=1.4), Line2D([], [], color=CINZA, lw=1.1, ls=(0, (3, 1.6)))]
    fig.legend(h, ["Com as variáveis financeiras (cor do país)", "Sem as variáveis financeiras"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.supylabel(r"\% do produto potencial", fontsize=8.5, x=0.01)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.4)
    return fig


def fig_ancoras_adotadas(d, altura=3.6):
    """Comparacao de ancoras no mesmo painel e amostra (12 var., ate 2024T2), com a combinacao adotada em destaque."""
    linhas = [("Crédito", "cred12", ("ch", "pf")), ("EMBI+", "embi", ("sg",))]
    metodos = [("Cholesky", "ch"), ("Função de penalidade", "pf"), ("Sinal + narrativa", "sg")]
    fig, axes = plt.subplots(2, 3, figsize=(LARGURA, altura), sharex=True, sharey=True)
    for i, (rot, k, adotados) in enumerate(linhas):
        datas = pd.to_datetime([pd.Timestamp(int(x), int(round((x % 1) * 12)) + 1, 1) for x in d[f"{k}_dates"]])
        for j, (nome, m) in enumerate(metodos):
            ax = axes[i, j]
            ax.bar(datas, d[f"{k}_{m}"], width=80, lw=0, color=BRASIL if m in adotados else "#c4c3bf")
            ax.plot(datas, d[f"{k}_bn"], color=TINTA, lw=0.9)
            zero(ax)
            estilo(ax)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(nome, fontsize=8.5, loc="left")
            if j == 0:
                ax.set_ylabel(f"Âncora: {rot}", fontsize=8)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(5))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=TINTA, lw=0.9), Patch(color=BRASIL), Patch(color="#c4c3bf")]
    fig.legend(h, ["Hiato do PIB", "Contribuição do choque (combinação adotada)", "Contribuição do choque (não adotada)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.6, w_pad=0.4)
    c11, c12 = serie(d["cred11_ch"], d["cred11_dates"]), serie(d["cred12_ch"], d["cred12_dates"])
    p11, p12 = serie(d["cred11_pf"], d["cred11_dates"]), serie(d["cred12_pf"], d["cred12_dates"])
    print(f"  Credito 11 x 12 var. (janela comum): corr Cholesky {c11.corr(c12):+.3f}, penalidade {p11.corr(p12):+.3f}")
    return fig


def _br_eua(br, eua):
    df = pd.concat([br.rename("br"), eua.rename("eua")], axis=1).dropna()
    return df[(df.index >= JANELA_BR_EUA[0]) & (df.index <= JANELA_BR_EUA[1])]


def fig_hiatos_br_eua(df):
    fig, ax = plt.subplots(figsize=(LARGURA, 2.05))
    t = df.index.to_timestamp()
    ax.plot(t, df["eua"], color=EUA, lw=1.4, label="Estados Unidos")
    ax.plot(t, df["br"], color=BRASIL, lw=1.4, label="Brasil")
    zero(ax)
    estilo(ax)
    ax.set_ylabel(r"\% do produto potencial")
    legenda_acima(ax)
    return fig


def fig_defasagens(df):
    tab = []
    for lag in range(-4, 5):
        par = pd.concat([df["br"], df["eua"].shift(lag)], axis=1).dropna()
        tab.append((lag, par.iloc[:, 0].corr(par.iloc[:, 1])))
    tab = pd.DataFrame(tab, columns=["lag", "corr"])
    print("  defasagens:", " ".join(f"{int(a):+d}:{b:+.3f}" for a, b in tab.values))
    fig, ax = plt.subplots(figsize=(0.68 * LARGURA, 2.05))
    ax.bar(tab["lag"], tab["corr"], width=0.62, color=TINTA, lw=0)
    for x, v in tab.values:
        ax.text(x, v + (0.012 if v >= 0 else -0.012), _num(round(v, 2)), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7)
    zero(ax)
    estilo(ax)
    ax.set_xticks(range(-4, 5))
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.set_ylim(min(tab["corr"].min() - 0.08, -0.1), max(tab["corr"].max() + 0.08, 0.1))
    ax.set_xlabel("Defasagem em trimestres (positiva: EUA antecedem o Brasil)")
    ax.set_ylabel("Correlação")
    return fig


def fig_movel(df):
    t = df.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(LARGURA, 2.1))
    for ini, fim, rot in [("2008-07-01", "2009-07-01", "2008–09"), ("2020-01-01", "2020-10-01", "pandemia")]:
        ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fim), color=RECESSAO, lw=0, zorder=0)
        ax.text(pd.Timestamp(ini), 0.99, " " + rot, transform=ax.get_xaxis_transform(), fontsize=7, va="top", color=TINTA)
    ax.plot(t, df["br"].rolling(8).corr(df["eua"]).values, color=TINTA, lw=1.3, label="Janela de 8 trimestres")
    ax.plot(t, df["br"].rolling(12).corr(df["eua"]).values, color=CINZA, lw=1.3, ls=(0, (3, 1.6)),
            label="Janela de 12 trimestres")
    c = df["br"].corr(df["eua"])
    ax.axhline(c, color=TINTA, lw=0.7, ls=":", label=f"Amostra inteira ({_num(round(c, 2))})")
    zero(ax)
    estilo(ax)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("Correlação")
    legenda_acima(ax)
    return fig


def fig_contrafactuais():
    janelas = [("2003T1-2005T4", "Expansão, 2003T1–2005T4"), ("2008T2-2009T1", "Crise, 2008T2–2009T1")]
    variantes = [("completa, lambda 0,05", r"completa, $\lambda = 0{,}05$"), ("completa, lambda otimo", r"completa, $\lambda$ ótimo"),
                 ("pre-pandemia, lambda 0,05", r"até 2019T4, $\lambda = 0{,}05$"), ("pre-pandemia, lambda otimo", r"até 2019T4, $\lambda$ ótimo")]

    def ler(s):
        n = [float(x) for x in re.findall(r"[+-]\d+\.\d+", s)]
        return dict(mediana=n[0], q16=n[1], q84=n[2], q025=n[3], q975=n[4])

    eua = pd.read_csv(os.path.join(CSV_C, "posterior_contrafactuais.csv"))
    br = pd.read_csv(os.path.join(CSV_C, "prepandemia_lista_fixa.csv"), header=[0, 1], index_col=0)["medias_trimestrais"]
    nome_m = {"cholesky": "Cholesky", "penalidade": "Penalidade"}
    linhas = [("EUA", m, f"EUA, {nome_m[m]}") for m in ("cholesky", "penalidade")]
    linhas += [(v, m, f"Brasil, {rot}, {nome_m[m]}") for v, rot in variantes for m in ("cholesky", "penalidade")]

    fig, axes = plt.subplots(1, 2, figsize=(LARGURA, 3.45), sharey=True)
    for ax, (jan, titulo) in zip(axes, janelas):
        for y, (fonte, metodo, _) in enumerate(linhas):
            if fonte == "EUA":
                r = eua[(eua.pais == "EUA") & (eua.metodo == metodo) & (eua.janela == jan)].iloc[0]
                cor = EUA
            else:
                r = ler(br.loc[f"post_{metodo}_{jan}", fonte])
                cor = BRASIL
            ax.plot([r["q025"], r["q975"]], [y, y], color=cor, lw=0.9, solid_capstyle="round")
            ax.plot([r["q16"], r["q84"]], [y, y], color=cor, lw=3.2, solid_capstyle="round")
            ax.plot(r["mediana"], y, "o", ms=5, color=cor, mec="white", mew=1.0)
        for sep in (1.5, 5.5):
            ax.axhline(sep, color=CINZA, lw=0.5, ls=":")
        ax.axvline(0, color=TINTA, lw=0.7)
        ax.set_title(titulo, fontsize=8.5, loc="left")
        ax.set_xlabel("Mudança da contribuição (p.p.)")
        estilo(ax, grade="x", y_virgula=False, x_virgula=True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(linhas)))
    axes[0].set_yticklabels([lin[2] for lin in linhas], fontsize=7.5)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=1.0)
    return fig



def _ler_post(texto):
    n = [float(x) for x in re.findall(r"[+-]\d+\.\d+", texto)]
    return dict(mediana=n[0], q16=n[1], q84=n[2], q025=n[3], q975=n[4])


def fig_contrafactuais_caminho():
    """Versao de 21/10: no lambda otimo, EUA e as variantes brasileiras que decidem a conclusao -- amostra
    completa, ate 2019T4, ate 2019T4 com a quebra do credito em 2015 (Teste 2) e sem 2020T1-2021T4 na
    estimacao (Teste 1). Medias trimestrais. Le os CSVs ja gravados; nao reestima nada."""
    janelas = [("2003T1-2005T4", "Expansão, 2003T1–2005T4"), ("2008T2-2009T1", "Crise, 2008T2–2009T1")]
    tc_dir = os.path.join(_THIS, "Plots", "Teste_confirmatorio")
    eua = pd.read_csv(os.path.join(CSV_C, "posterior_contrafactuais.csv"))
    lml = pd.read_csv(os.path.join(CSV_C, "lambda_ml_lado_a_lado.csv"), header=[0, 1], index_col=0)["medias_trimestrais"]
    pre = pd.read_csv(os.path.join(CSV_C, "prepandemia_lista_fixa.csv"), header=[0, 1], index_col=0)["medias_trimestrais"]
    t1 = pd.read_csv(os.path.join(tc_dir, "teste1_pandemia_excluida.csv"))
    t2 = pd.read_csv(os.path.join(tc_dir, "teste2_quebras_uma_a_uma.csv"))
    fontes = {
        "completa": lambda chave: lml.loc[chave, [c for c in lml.columns if c.startswith("lambda otimo")][0]],
        "até 2019T4": lambda chave: pre.loc[chave, "pre-pandemia, lambda otimo"],
        "até 2019T4, crédito em 2015": lambda chave: t2[(t2.conv == "medias_trimestrais") & (t2.variante == "A->B")
                                                          & (t2.serie == "Credito")].iloc[0][chave],
        "sem 2020–21 na estimação": lambda chave: t1[(t1.conv == "medias_trimestrais")
                                                       & t1.variante.str.contains("otimo")].iloc[0][chave],
    }
    nome_m = {"cholesky": "Cholesky", "penalidade": "Penalidade"}
    linhas = [("EUA", m, f"EUA, {nome_m[m]}") for m in nome_m]
    linhas += [(v, m, f"Brasil, {v}, {nome_m[m]}") for v in fontes for m in nome_m]

    fig, axes = plt.subplots(1, 2, figsize=(LARGURA, 3.45), sharey=True)
    for ax, (jan, titulo) in zip(axes, janelas):
        for y, (fonte, metodo, _) in enumerate(linhas):
            if fonte == "EUA":
                r = eua[(eua.pais == "EUA") & (eua.metodo == metodo) & (eua.janela == jan)].iloc[0]
                cor = EUA
            else:
                r = _ler_post(fontes[fonte](f"post_{metodo}_{jan}"))
                cor = BRASIL
            ax.plot([r["q025"], r["q975"]], [y, y], color=cor, lw=0.9, solid_capstyle="round")
            ax.plot([r["q16"], r["q84"]], [y, y], color=cor, lw=3.2, solid_capstyle="round")
            ax.plot(r["mediana"], y, "o", ms=5, color=cor, mec="white", mew=1.0)
        for sep in (1.5, 3.5, 5.5, 7.5):
            ax.axhline(sep, color=CINZA, lw=0.5, ls=":")
        ax.axvline(0, color=TINTA, lw=0.7)
        ax.set_title(titulo, fontsize=8.5, loc="left")
        ax.set_xlabel("Mudança da contribuição (p.p.)")
        estilo(ax, grade="x", y_virgula=False, x_virgula=True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(linhas)))
    axes[0].set_yticklabels([lin[2] for lin in linhas], fontsize=7.5)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=1.0)
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    os.chdir(_THIS)
    d = carregar("--recalcular" in sys.argv)
    print(f"lambda (RMSE fora da amostra) dos hiatos do Brasil: sem ajuste {float(d['brns_lam']):.4f}, "
          f"com ajuste {float(d['br_lam']):.4f}")

    br = serie(d["br_bn"], d["br_dates"])
    eua = serie(d["eua_bn"], d["eua_dates"])
    df = _br_eua(br, eua)
    print(f"  janela BR x EUA: {df.index.min()}..{df.index.max()} ({len(df)} trim.), "
          f"corr. contemporanea {df['br'].corr(df['eua']):+.4f}")

    figuras = {
        "fig01_sa_pib_vs_oficial": fig_sa_pib,
        "fig02_hiato_eua": lambda: fig_hiato_eua(d),
        "fig03_hiato_br_sem_ajuste": lambda: fig_hiato_br_sem_ajuste(d),
        "fig04_hiatos_datacao_oficial": lambda: fig_datacao(br, eua),
        "fig05_comparacao_ancoras": lambda: fig_comparacao(d),
        "fig06_hiatos_br_eua": lambda: fig_hiatos_br_eua(df),
        "fig07_correlacoes_defasadas": lambda: fig_defasagens(df),
        "fig08_correlacao_movel": lambda: fig_movel(df),
        "fig09_contrafactuais_posterior": fig_contrafactuais,
        "fig10_hiato_com_sem_financeiras": lambda: fig_hiato_com_sem_financeiras(d),
        "fig11_ancoras_adotadas": lambda: fig_ancoras_adotadas(d),
        # versao de 21/10 (main_v10): alturas menores e contrafactuais com as variantes dos testes
        "fig01_sa_pib_vs_oficial_v10": lambda: fig_sa_pib(1.85),
        "fig04_hiatos_datacao_oficial_v10": lambda: fig_datacao(br, eua, 3.0),
        "fig10_hiato_com_sem_financeiras_v10": lambda: fig_hiato_com_sem_financeiras(d, 3.0),
        "fig11_ancoras_adotadas_v10": lambda: fig_ancoras_adotadas(d, 3.2),
        "fig12_contrafactuais_caminho": fig_contrafactuais_caminho,
    }
    for nome, f in figuras.items():
        if not FORCAR and all(os.path.exists(os.path.join(OUT, f"{nome}.{e}")) for e in ("pdf", "png")):
            print("Ja existe, mantido:", nome, flush=True)
            continue
        fig = f()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT, f"{nome}.{ext}"))
        plt.close(fig)
        print("Gravado:", os.path.join(OUT, nome + ".pdf/.png"), flush=True)


FORCAR = "--forcar" in sys.argv  # sem isso, figuras ja gravadas nao sao regravadas

if __name__ == "__main__":
    main()
