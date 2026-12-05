"""
Baixa as series do FRED que sao nativamente mensais (ou diarias) na planilha
BRW_dataset_baseline_variables.xlsx / aba FRED_data, e gera duas versoes
trimestrais alternativas -- media do trimestre e ultimo mes do trimestre --
usando exatamente a mesma logica ja aplicada aos dados brasileiros (pasta
Code/R/"médias trimestrais" e Code/R/"último mes trimestre").

Series que ja sao trimestrais na fonte (GDPC1, PCECC96, HOANBS, OPHNFB,
GPDIC1) NAO sao tocadas -- ficam identicas a base oficial em qualquer
variante.

As series de 'my_data' (Real Credit, Excess Bond Premium, Stock Price,
Energy Price, VIX, House Price) tambem nao sao tocadas: nao tem ticker nem
fonte documentada nem no Excel nem no pacote de replicacao original do
Matlab (_readme.txt), entao reconstitui-las arriscaria trocar "erro de
conversao" por "serie errada". Ficam fixas na versao oficial nas 3
variantes.

Saida: dois CSVs, cada um com as 12 colunas mensais recalculadas, alinhados
ao mesmo grid de 190 datas trimestrais usado por GenerateBasicResults.py.
"""
import io
import os

import numpy as np
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ticker -> posicao (0-based) dentro das 17 colunas de FRED_data (B:R)
# GDPC1(0) PCECC96(3) HOANBS(9) OPHNFB(10) GPDIC1(12) sao trimestrais na
# fonte e ficam de fora deste dicionario.
MONTHLY_TICKERS = {
    'CPIAUCSL': 1,
    'PAYEMS': 2,
    'INDPRO': 4,
    'TCU': 5,
    'UNRATE': 6,
    'HOUST': 7,
    'PPIACO': 8,
    'PI': 11,
    'FEDFUNDS': 13,
    'GS10': 14,
    'M1SL': 15,
    'M2SL': 16,
}


def fetch_fred_series(ticker):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={ticker}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=['observation_date'])
    df = df.set_index('observation_date')[ticker]
    df = pd.to_numeric(df, errors='coerce')
    return df


def quarter_conversions(monthly, quarter_starts):
    """monthly: pandas Series indexada por data (mensal, primeiro dia do
    mes). quarter_starts: array de Timestamps, primeiro mes de cada
    trimestre (ex. 1972-10-01 = Q4/1972 = out,nov,dez).
    Retorna (media_trimestral, ultimo_mes) alinhados a quarter_starts."""
    media = np.full(len(quarter_starts), np.nan)
    ultimo = np.full(len(quarter_starts), np.nan)

    for i, q_start in enumerate(quarter_starts):
        meses = pd.date_range(q_start, periods=3, freq='MS')
        valores = monthly.reindex(meses)

        if valores.notna().all():
            media[i] = valores.mean()
            ultimo[i] = valores.iloc[-1]

    return media, ultimo


def main():
    dates = pd.read_excel(
        os.path.join(BASE_DIR, 'BRW_dataset_baseline_variables.xlsx'),
        sheet_name='FRED_data', header=None, usecols='A',
        skiprows=6, nrows=190,
    ).iloc[:, 0]
    quarter_starts = pd.to_datetime(dates).values

    fred_baseline = pd.read_excel(
        os.path.join(BASE_DIR, 'BRW_dataset_baseline_variables.xlsx'),
        sheet_name='FRED_data', header=None, usecols='B:R',
        skiprows=6, nrows=190,
    )
    fred_baseline.columns = list(range(17))

    media_cols = {}
    ultimo_cols = {}

    print(f"{'ticker':10s} {'cobertura':>10s}  {'MAE media vs oficial':>22s}  {'MAE ultimo vs oficial':>22s}")
    for ticker, col_idx in MONTHLY_TICKERS.items():
        monthly = fetch_fred_series(ticker)
        media, ultimo = quarter_conversions(monthly, quarter_starts)

        oficial = fred_baseline[col_idx].values.astype(float)
        cobertura = np.mean(~np.isnan(media))

        mae_media = np.nanmean(np.abs(media - oficial))
        mae_ultimo = np.nanmean(np.abs(ultimo - oficial))

        print(f"{ticker:10s} {cobertura:10.1%}  {mae_media:22.6f}  {mae_ultimo:22.6f}")

        media_cols[ticker] = media
        ultimo_cols[ticker] = ultimo

    out_media = pd.DataFrame(media_cols)
    out_ultimo = pd.DataFrame(ultimo_cols)
    out_media.insert(0, 'date', quarter_starts)
    out_ultimo.insert(0, 'date', quarter_starts)

    out_media.to_csv(os.path.join(BASE_DIR, 'fred_overrides_medias_trimestrais.csv'), index=False)
    out_ultimo.to_csv(os.path.join(BASE_DIR, 'fred_overrides_ultimo_mes_trimestre.csv'), index=False)

    print("\nSalvos: fred_overrides_medias_trimestrais.csv, fred_overrides_ultimo_mes_trimestre.csv")


if __name__ == '__main__':
    main()
