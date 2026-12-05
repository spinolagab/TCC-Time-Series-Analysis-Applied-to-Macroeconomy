"""
[Rodada 30/10/2026: grava com o sufixo de bp.SUFIXO -- ver build_panel.py desta pasta.]
Versao com ajuste sazonal de build_panel.py (primeira passada, ajuste proprio).

Motivo: as series brasileiras coletadas estao sem ajuste sazonal (PIB,
Consumo e Producao Industrial: R2 de dummies de trimestre de 0,48 / 0,75 /
0,76; nas series americanas equivalentes, no maximo 0,015). O painel
americano dos autores nao tem esse padrao.

Metodo: STL (statsmodels), period=4, robust=True, aplicado no NIVEL da serie
trimestral ja agregada (media do trimestre ou ultimo mes), com a historia
completa de cada serie -- em log para as series com codigo de transformacao 1
(crescimento) e aditivo para as demais. Regra de selecao: ajusta-se toda
variavel do painel nucleo cujo R2 de dummies de trimestre (na serie ja
transformada, amostra 2003+) seja >= LIMIAR_R2 em QUALQUER das duas
conversoes, e o mesmo conjunto (a uniao) e ajustado nos dois paineis, para
que eles difiram so pela conversao; as demais ficam como estao.
Limitacoes conhecidas: o ajuste e feito depois da agregacao trimestral, nao
sobre a serie mensal original, e ainda nao foi conferido contra series
oficiais dessazonalizadas (IBGE/BCB).

Nao altera build_panel.py nem os paineis existentes; grava
painel_core_11var_<pasta>_sa.csv ao lado deles.

Uso:  python build_panel_sa.py
"""
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

import build_panel as bp

LIMIAR_R2 = 0.15


def r2_trimestre(s):
    s = s.dropna()
    q = s.index.quarter
    m = s.groupby(q).transform("mean")
    return 1 - ((s - m) ** 2).sum() / ((s - s.mean()) ** 2).sum()


def ajustar_nivel(nivel, codigo):
    """Devolve o nivel dessazonalizado (mesmo indice de `nivel`)."""
    s = nivel.dropna()
    grade = pd.date_range(s.index.min(), s.index.max(), freq="QS-MAR")
    s = s.reindex(grade)
    if s.isna().any():
        raise ValueError(f"buraco interno em {nivel.name}: {list(s.index[s.isna()].date)}")

    if codigo == 1:
        x = np.log(s)
        sa = np.exp(x - STL(x, period=4, robust=True).fit().seasonal)
    else:
        sa = s - STL(s, period=4, robust=True).fit().seasonal

    return sa.reindex(nivel.index)


def transformar(bruto):
    out = pd.DataFrame(index=bruto.index)
    for arquivo, (nome, codigo) in bp.VARIAVEIS.items():
        col = bruto[arquivo]
        out[nome] = 100 * np.log(col).diff() if codigo == 1 else col
    return out.loc[out.index >= bp.DATA_INICIO]


def montar_core(pasta, ajustar_lista=None):
    series = [bp.carregar_variavel(pasta, a) for a in bp.VARIAVEIS]
    bruto = pd.concat(series, axis=1, sort=True)
    bruto = bruto.loc[bruto.index >= "1990-01-01"]

    nsa = transformar(bruto.loc[bruto.index >= bp.DATA_INICIO_BRUTO])
    core_cols = [n for _a, (n, _c) in bp.VARIAVEIS.items() if n not in bp.NOMES_TARDIOS]
    r2_antes = {n: r2_trimestre(nsa[n]) for n in core_cols}

    if ajustar_lista is None:
        ajustar_lista = [n for n in core_cols if r2_antes[n] >= LIMIAR_R2]

    bruto_sa = bruto.copy()
    for arquivo, (nome, codigo) in bp.VARIAVEIS.items():
        if nome in ajustar_lista:
            bruto_sa[arquivo] = ajustar_nivel(bruto[arquivo], codigo)

    sa = transformar(bruto_sa.loc[bruto_sa.index >= bp.DATA_INICIO_BRUTO])
    core = sa[core_cols]
    core = core.loc[:core.dropna().index.max()]
    r2_depois = {n: r2_trimestre(core[n]) for n in core_cols}
    return core, ajustar_lista, r2_antes, r2_depois, nsa[core_cols]


def main():
    # a regra do limiar escolhe series diferentes em cada conversao (o ultimo
    # mes tem sazonalidade bem mais forte em M1, M2, Credito e Cap_Utilizacao);
    # ajusta-se a UNIAO nas duas, para que os paineis difiram so pela conversao
    uniao = set()
    for pasta in bp.PASTAS:
        uniao |= set(montar_core(pasta)[1])
    uniao = [n for _a, (n, _c) in bp.VARIAVEIS.items() if n in uniao]
    print(f"Conjunto ajustado nos dois paineis (uniao): {uniao}")

    for pasta in bp.PASTAS:
        slug = pasta.replace(" ", "_").replace("é", "e").replace("ú", "u")
        core, ajustadas, r2a, r2d, nsa = montar_core(pasta, ajustar_lista=uniao)
        core.to_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}_sa{bp.SUFIXO}.csv"))

        print(f"\n=== {pasta} -> painel_core_11var_{slug}_sa.csv "
              f"({core.index.min().date()} .. {core.index.max().date()}, {len(core)} trimestres) ===")
        print(f"ajustadas (uniao das duas conversoes, R2 >= {LIMIAR_R2} em alguma): {ajustadas}")
        print(f"{'variavel':22s} {'R2 antes':>9s} {'R2 depois':>10s}")
        for n in core.columns:
            marca = "  *" if n in ajustadas else ""
            print(f"{n:22s} {r2a[n]:9.2f} {r2d[n]:10.2f}{marca}")
        print(f"PIB autocorr lag1/lag4: antes {nsa['PIB'].autocorr(1):+.2f}/{nsa['PIB'].autocorr(4):+.2f}"
              f"  depois {core['PIB'].autocorr(1):+.2f}/{core['PIB'].autocorr(4):+.2f}")

        atual = pd.read_csv(os.path.join(bp.OUT_DIR, f"painel_core_11var_{slug}{bp.SUFIXO}.csv"),
                             parse_dates=["data"]).set_index("data")
        iguais = [n for n in core.columns if n not in ajustadas
                  and np.allclose(core[n].values, atual[n].values, equal_nan=True)]
        print(f"conferencia: colunas nao ajustadas identicas ao painel atual: {iguais}")


if __name__ == "__main__":
    main()
