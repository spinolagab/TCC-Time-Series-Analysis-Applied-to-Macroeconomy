"""
09/11/2026: paineis NOMINAIS (credito em valores correntes, IPCA em taxa; os da v12) para os itens
55 e 56 da revisao da v12. Regras de leitura em
../Brasil_credito_real/robustez_limiar_agregacao_nominal.py (gravadas antes do calculo).

  limiar20  STL com limiar de 20%: saem a utilizacao da capacidade (R2 max 0,187) e o credito (0,185)
  misto     estoques (M1, M2, credito) pelo ultimo mes; IPCA, producao industrial, utilizacao,
            Selic, Ibovespa e volatilidade pela media; PIB e consumo ja sao trimestrais;
            STL nas mesmas oito series da especificacao principal

Grava arquivos novos nesta pasta (nao sobrescreve):
  painel_core_11var_<conv>_sa__limiar20.csv  e  painel_core_11var_misto_sa.csv
Uso:  python paineis_limiar_misto_nominal.py
"""
import contextlib
import io
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS)
os.chdir(_THIS)

import pandas as pd  # noqa: E402

import build_panel as bp  # noqa: E402
import build_panel_sa as bs  # noqa: E402

AJUSTADAS = ["PIB", "Consumo", "IPCA", "Producao_Industrial", "Cap_Utilizacao", "M1", "M2", "Credito"]
LIMIAR20 = [n for n in AJUSTADAS if n not in ("Cap_Utilizacao", "Credito")]
ESTOQUES = {"M1", "M2", "Credito"}


def gravar(df, nome):
    caminho = os.path.join(_THIS, nome)
    if os.path.exists(caminho):
        sys.exit(f"{caminho} ja existe -- nao sobrescrevo")
    df.to_csv(caminho)
    print("Gravado:", caminho)


def main():
    for pasta in bp.PASTAS:
        slug = pasta.replace(" ", "_").replace("é", "e").replace("ú", "u")
        with contextlib.redirect_stdout(io.StringIO()):
            core = bs.montar_core(pasta, ajustar_lista=LIMIAR20)[0]
        gravar(core, f"painel_core_11var_{slug}_sa__limiar20.csv")

    series = []
    for arquivo, (nome, _c) in bp.VARIAVEIS.items():
        pasta = "último mes trimestre" if nome in ESTOQUES else "médias trimestrais"
        series.append(bp.carregar_variavel(pasta, arquivo))
    bruto = pd.concat(series, axis=1, sort=True)
    bruto = bruto.loc[bruto.index >= "1990-01-01"]
    for arquivo, (nome, codigo) in bp.VARIAVEIS.items():
        if nome in AJUSTADAS:
            bruto[arquivo] = bs.ajustar_nivel(bruto[arquivo], codigo)
    sa = bs.transformar(bruto.loc[bruto.index >= bp.DATA_INICIO_BRUTO])
    core_cols = [n for _a, (n, _c) in bp.VARIAVEIS.items() if n not in bp.NOMES_TARDIOS]
    core = sa[core_cols]
    core = core.loc[:core.dropna().index.max()]
    gravar(core, "painel_core_11var_misto_sa.csv")


if __name__ == "__main__":
    main()
