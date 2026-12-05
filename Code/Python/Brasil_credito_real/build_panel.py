"""
[Rodada 30/10/2026 -- copia em Brasil_credito_real/; ver REGRAS_PRE_REGISTRADAS_30out.md, R1 e R5.]
Diferencas em relacao a Brasil/build_panel.py: o Credito entra real (SGS 20539 deflacionado pelo
IPCA, como M1 e M2) e o IPCA entra como 100*dlog do indice (codigo 1), lidos de dados/<pasta>/
(coletar_series_corrigidas.py). A variavel de ambiente PAINEL_VARIANTE escolhe as variantes de R5:
  (vazia/"principal") credito real SFN + IPCA indice -> nomes de painel iguais aos de Brasil/
  "credreal_ipcataxa"   credito real SFN + IPCA taxa (como antes) -> sufixo __credreal_ipcataxa
  "bis"                 credito real BIS + IPCA indice            -> sufixo __bis

Monta o painel trimestral brasileiro (14 variaveis) a partir dos CSVs
gerados pelos scripts em Code/R/ ("médias trimestrais" e "último mes
trimestre"), aplica transformacoes analogas ao trans_code do BRW, e recorta
a amostra a partir de 2003Q1 (decisao do orientador: evitar a bagunca
inflacionaria pre/imediatamente pos Plano Real).

Uso:
    python build_panel.py

Gera, para cada uma das duas pastas de agregacao trimestral:
    painel_bruto_<pasta>.csv          -> niveis, so recortado por data
    painel_transformado_<pasta>.csv   -> as 14, com os buracos como estao
    painel_core_11var_<pasta>.csv     -> as 11 com cobertura desde 2003,
                                          SEM nenhum buraco -- usar esta
                                          para a estimacao principal do BVAR
    painel_tardias_3var_<pasta>.csv   -> Desemprego/Horas_Trabalhadas/
                                          Produtividade, na janela onde as 3
                                          tem dado (2012Q2 em diante) -- ainda
                                          assim com um buraco real na
                                          pandemia (ver relatorio impresso)
e imprime um relatorio de cobertura (buracos exatos, nao so contagem).
"""
import os

import numpy as np
import pandas as pd

R_DIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "R"
))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DADOS_DIR = os.path.join(OUT_DIR, "dados")
CORRIGIDAS = {"Credito_real_SFN.csv", "IPCA_indice.csv", "Credito_real_BIS.csv"}
VARIANTE = os.environ.get("PAINEL_VARIANTE", "principal") or "principal"
assert VARIANTE in ("principal", "credreal_ipcataxa", "bis"), VARIANTE
SUFIXO = "" if VARIANTE == "principal" else f"__{VARIANTE}"

PASTAS = ["médias trimestrais", "último mes trimestre"]

# amostra final: a partir do 1o trimestre de 2003 (pos Plano Real)
DATA_INICIO = "2003-01-01"
# buffer de 1 trimestre antes disso, para poder calcular a taxa de
# crescimento da 1a observacao da amostra final (equivalente ao "cut first
# observation as zero for growth rates" do .m)
DATA_INICIO_BRUTO = "2002-10-01"

# arquivo -> (nome da variavel no painel, codigo de transformacao)
#   1 -> taxa de crescimento trimestral: 100*diff(log(nivel))
#   0 -> usado em nivel (variavel ja e uma taxa/indice/percentual)
# a analogia com os codigos do BRW (Data_transformation) esta nos
# comentarios de cada linha.
VARIAVEIS = {
    "PIB_a_precos_de_mercado.csv":               ("PIB",                1),  # ~ GDPC1 (1)
    "Despesa_de_Consumo_das_Familias.csv":       ("Consumo",            1),  # ~ PCECC96 (1)
    ("IPCA.csv" if VARIANTE == "credreal_ipcataxa" else "IPCA_indice.csv"):
                                                  ("IPCA", 0 if VARIANTE == "credreal_ipcataxa" else 1),  # ~ CPIAUCSL (1); nota (*)
    "Producao_Fisica_Industrial_PIM-PF.csv":     ("Producao_Industrial", 1),  # ~ INDPRO (1)
    "Utilizacao_da_Capacidade_Instalada_CNI.csv": ("Cap_Utilizacao",     0),  # ~ TCU (0)
    "Taxa_de_Desocupacao_PNAD_Continua.csv":     ("Desemprego",         0),  # ~ UNRATE (0)
    "Horas_trabalhadas_PNAD_Continua.csv":       ("Horas_Trabalhadas",  1),  # ~ HOANBS (1)
    "Taxa_Selic_efetiva.csv":                     ("Selic",              0),  # ~ FEDFUNDS (0)
    "M1_real.csv":                                 ("M1",                 1),  # ~ M1SL (1)
    "M2_real.csv":                                 ("M2",                 1),  # ~ M2SL (1)
    ("Credito_real_BIS.csv" if VARIANTE == "bis" else "Credito_real_SFN.csv"):
                                                  ("Credito",            1),  # ~ Real Credit (1)
    "Ibovespa.csv":                                ("Ibovespa",           1),  # ~ Stock Price (1)
    "Ibovespa_volatilidade_proxy_VIX.csv":       ("Volatilidade_VIX",   0),  # ~ VIX (0)
    "Produtividade_do_trabalho.csv":             ("Produtividade",      1),  # ~ OPHNFB (1)
}

# Decisao (09/2026): rodar com as 11 variaveis que cobrem 2003+ ("core") e
# tratar as 3 que so existem desde a PNAD Continua (2012) separadamente
# ("tardias"), em vez de forcar um painel balanceado unico.
# ATENCAO: Horas_Trabalhadas (e por tabela Produtividade, que depende dela)
# tambem tem um buraco em 2020Q2-2022Q2 -- interrupcao da coleta presencial
# da PNAD Continua na pandemia. Nao e so "comeca em 2012", tem um buraco no
# meio tambem; ver relatorio_cobertura().
NOMES_TARDIOS = {"Desemprego", "Horas_Trabalhadas", "Produtividade"}

# (*) IPCA: o SGS 433 que coletamos e a VARIACAO % MENSAL, nao um indice de
# nivel (diferente do CPIAUCSL do BRW, que e um indice e por isso leva
# codigo 1). Aqui a serie trimestral (media dos 3 meses, ou valor do ultimo
# mes) ja E uma taxa, entao entra em nivel (codigo 0), do mesmo jeito que a
# Selic ou a CNI. Se no futuro quisermos a mesma logica exata do BRW
# (indice -> log-diff), precisamos exportar tambem o indice de nivel
# PRECOS12_IPCA12 (ja usado para deflacionar M1/M2) e aplicar codigo 1 nele.


def carregar_variavel(pasta, arquivo):
    base = DADOS_DIR if arquivo in CORRIGIDAS else R_DIR
    caminho = os.path.join(base, pasta, arquivo)
    df = pd.read_csv(caminho, parse_dates=["data"])
    return df.rename(columns={"valor": arquivo}).set_index("data")[arquivo]


def montar_painel(pasta):
    series = []
    for arquivo in VARIAVEIS:
        s = carregar_variavel(pasta, arquivo)
        series.append(s)

    bruto = pd.concat(series, axis=1, sort=True)
    bruto = bruto.loc[bruto.index >= DATA_INICIO_BRUTO]

    # aplica as transformacoes (nivel -> taxa de crescimento, quando for o caso)
    transformado = pd.DataFrame(index=bruto.index)
    for arquivo, (nome, codigo) in VARIAVEIS.items():
        col = bruto[arquivo]
        if codigo == 1:
            transformado[nome] = 100 * np.log(col).diff()
        else:
            transformado[nome] = col

    # corta o trimestre de buffer (fica NaN nas variaveis com codigo 1)
    transformado = transformado.loc[transformado.index >= DATA_INICIO]
    bruto_final = bruto.loc[bruto.index >= DATA_INICIO].rename(
        columns={a: n for a, (n, _c) in VARIAVEIS.items()}
    )

    return bruto_final, transformado


def relatar_buracos(nome_painel, df):
    """Lista, por coluna, exatamente quais trimestres estao faltando (nao so
    'quantos') -- para nao confundir 'ainda nao foi divulgado no fim da
    serie' com um buraco de verdade no meio da amostra."""
    print(f"\n--- buracos em {nome_painel} ---")
    algum = False
    for col in df.columns:
        faltando = df.index[df[col].isna()]
        if len(faltando) == 0:
            continue
        algum = True
        print(f"  {col:22s}: {len(faltando)} trimestre(s) faltando, "
              f"de {faltando.min().date()} a {faltando.max().date()}")
    if not algum:
        print("  nenhum.")


def montar_painel_core_e_tardias(pasta):
    """Separa o painel em dois: as 11 variaveis com cobertura desde 2003
    ("core") e as 3 que so existem a partir da PNAD Continua ("tardias"),
    cada uma recortada na sua propria janela sem NaN."""
    _, transformado = montar_painel(pasta)

    core_cols = [n for _a, (n, _c) in VARIAVEIS.items() if n not in NOMES_TARDIOS]
    tardias_cols = [n for _a, (n, _c) in VARIAVEIS.items() if n in NOMES_TARDIOS]

    core = transformado[core_cols]
    # tira o "rabo" do fim (trimestres ainda nao divulgados em alguma serie)
    ultimo_completo = core.dropna().index.max()
    core = core.loc[:ultimo_completo]

    tardias = transformado[tardias_cols]
    primeiro_completo = tardias.dropna().index.min()
    ultimo_completo_t = tardias.dropna().index.max()
    tardias_janela = tardias.loc[primeiro_completo:ultimo_completo_t]

    return core, tardias, tardias_janela


def main():
    for pasta in PASTAS:
        slug = pasta.replace(" ", "_").replace("é", "e").replace("ú", "u")

        bruto, transformado = montar_painel(pasta)
        bruto.to_csv(os.path.join(OUT_DIR, f"painel_bruto_{slug}{SUFIXO}.csv"))
        transformado.to_csv(os.path.join(OUT_DIR, f"painel_transformado_{slug}{SUFIXO}.csv"))

        core, tardias_completa, tardias_janela = montar_painel_core_e_tardias(pasta)
        core.to_csv(os.path.join(OUT_DIR, f"painel_core_11var_{slug}{SUFIXO}.csv"))
        tardias_janela.to_csv(os.path.join(OUT_DIR, f"painel_tardias_3var_{slug}{SUFIXO}.csv"))

        print(f"\n=== {pasta} ===")
        print(f"painel_core_11var:   {core.index.min().date()} .. {core.index.max().date()}"
              f"  ({len(core)} trimestres, sem nenhum buraco)")
        print(f"painel_tardias_3var: {tardias_janela.index.min().date()} .. "
              f"{tardias_janela.index.max().date()}  ({len(tardias_janela)} trimestres)")

        relatar_buracos("painel_core_11var (deve estar vazio)", core)
        relatar_buracos("painel_tardias_3var (buraco da pandemia deve aparecer aqui)",
                         tardias_janela)


if __name__ == "__main__":
    main()
