import time
import warnings
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FUNC_DIR = os.path.join(BASE_DIR, "_func")

if FUNC_DIR not in sys.path:
    sys.path.insert(0, FUNC_DIR)

import numpy as np
import pandas as pd
from scipy.optimize import fmin
from scipy.stats import ttest_ind

from BN_BVAR_oos_RMSE import BN_BVAR_oos_RMSE
from BN_BVAR_Fshock import BN_BVAR_Fshock
from supFadjustment import supFadjustment


warnings.filterwarnings("ignore")


def safe_fevd_division(FEVD, total_variance):
    FEVD = np.asarray(FEVD, dtype=float)
    total_variance = np.asarray(total_variance, dtype=float)

    if total_variance.shape == FEVD.shape:
        divisor = total_variance

    elif total_variance.ndim == 1:
        divisor = np.tile(
            total_variance.reshape(1, -1),
            (FEVD.shape[0], 1)
        )

    elif total_variance.shape[0] == FEVD.shape[0]:
        divisor = total_variance

    else:
        # total_variance e (N, hor) e FEVD e (N*N, hor): replica em blocos
        # verticais, como o repmat(total_variance, N, 1) do .m.
        reps = FEVD.shape[0] // total_variance.shape[0]
        divisor = np.tile(total_variance, (reps, 1))

    divisor = np.where(divisor == 0, np.nan, divisor)

    return 100 * FEVD / divisor


# ticker -> posicao (0-based) dentro das 17 colunas de FRED_data (B:R).
# Series que ja sao trimestrais na fonte (GDPC1, PCECC96, HOANBS, OPHNFB,
# GPDIC1) ficam de fora -- nunca sao substituidas, em nenhuma variante.
_MONTHLY_TICKER_COLS = {
    'CPIAUCSL': 1, 'PAYEMS': 2, 'INDPRO': 4, 'TCU': 5, 'UNRATE': 6,
    'HOUST': 7, 'PPIACO': 8, 'PI': 11, 'FEDFUNDS': 13, 'GS10': 14,
    'M1SL': 15, 'M2SL': 16,
}

_VARIANT_FILES = {
    'medias_trimestrais': 'fred_overrides_medias_trimestrais.csv',
    'ultimo_mes_trimestre': 'fred_overrides_ultimo_mes_trimestre.csv',
}


def GenerateBasicResults(structural_decomposition='0', financial_shocks_share='0',
                          variant='baseline'):
    """
    Translation of GenerateBasicResults.m

    variant: 'baseline' (planilha oficial, default) | 'medias_trimestrais' |
    'ultimo_mes_trimestre' -- essas duas ultimas substituem, nas 17 colunas
    de FRED_data, as 12 series nativamente mensais por uma reconstrucao
    propria a partir do FRED bruto (ver build_fred_variants.py), mantendo
    intactas as 5 series ja trimestrais na fonte e as 6 de my_data (sem
    ticker/fonte documentada).
    """

    # =====================================================================
    # OPTIONS
    # =====================================================================
    p = 4
    # .m: dates = (1973:0.25:2020)'  -> 189 trimestres (1973Q1..2020Q1),
    # alinhados 1-para-1 com as linhas de y depois do corte do 1o obs.
    dates = np.arange(1973, 2020 + 0.25, 0.25)

    # =====================================================================
    # SET UP DATASET
    # =====================================================================
    fred_data = pd.read_excel(
        'BRW_dataset_baseline_variables.xlsx',
        sheet_name='FRED_data',
        header=None,
        usecols='B:R',
        skiprows=6,
        nrows=190,
    ).values

    if variant != 'baseline':
        overrides = pd.read_csv(_VARIANT_FILES[variant])
        for ticker, col_idx in _MONTHLY_TICKER_COLS.items():
            fred_data[:, col_idx] = overrides[ticker].values

    my_data = pd.read_excel(
        'BRW_dataset_baseline_variables.xlsx',
        sheet_name='my_data',
        header=None,
        usecols='B:G',
        skiprows=1,
        nrows=190,
    ).values

    # A planilha 'Data_transformation' tem 3 colunas: ticker, descricao e o
    # codigo de transformacao. O xlsread do .m devolve so a coluna numerica;
    # aqui pegamos explicitamente a coluna C (os codigos 0/1/2).
    trans_code = pd.read_excel(
        'BRW_dataset_baseline_variables.xlsx',
        sheet_name='Data_transformation',
        header=None,
        usecols='C',
    ).values.ravel()

    data = np.hstack([fred_data, my_data])

    # 1 -> taxa de crescimento trimestral (100*dif do log); 2 -> 100*log do nivel
    for jj in range(trans_code.shape[0]):
        if trans_code[jj] == 1:
            data[:, jj] = np.concatenate([
                [np.nan],
                100 * np.diff(np.log(data[:, jj])),
            ])

        elif trans_code[jj] == 2:
            data[:, jj] = 100 * np.log(data[:, jj])

    # rearrange so we can do cholesky ordering
    y = np.column_stack([
        data[:, 0:13],
        data[:, [20, 22]],
        data[:, 18],
        data[:, 13:18],
        data[:, [19, 21]],
    ])

    Variables = [
        'Real GDP',
        'CPI',
        'Employees',
        'Consumption',
        'Industrial Production',
        'Capacity Utilization',
        'Unemployment',
        'Housing Starts',
        'PPI',
        'Hours Worked',
        'Productivity',
        'Income',
        'Investment',
        'Real Energy Prices',
        'House Prices',
        'Excess Bond Premium',
        'Federal Funds Rate',
        '10 year Rate',
        'M1',
        'M2',
        'Credit',
        'S&P500',
        'VIX',
    ]

    # indice (0-based) das variaveis cujo IRF deve ser acumulado
    # .m: cumvar = [(1:5)';(8:15)';(19:22)']  (1-based)
    cumvar = np.concatenate([
        np.arange(0, 5),
        np.arange(7, 15),
        np.arange(18, 22),
    ])

    # cut first observation as zero for growth rates
    y = y[1:, :]
    T, N = y.shape

    # =====================================================================
    # STATIONARITY ADJUSTMENT
    # =====================================================================
    # .m usa round() do MATLAB (metade arredonda para cima); o round() nativo
    # do Python/numpy arredonda para par, entao replicamos o comportamento.
    t = int(np.floor(T / 2 + 0.5))

    for jj in range(N):

        _, pvalue = ttest_ind(
            y[:t, jj],
            y[t:, jj],
            equal_var=True,
            nan_policy='omit',
        )

        if pvalue < 0.1:
            y[:, jj] = supFadjustment(
                y[:, jj],
                dates,
                Variables[jj]
            )

    # pick Real Credit, Excess Bond Premium, Stock Market Index, VIX, House Prices
    ind = {}
    ind['Fin_var'] = [20, 15, 21, 22, 14]

    # indices 0-based (o .m usa 1-based: pos_target_variable=1,
    # fin_target_variable_pos=[15;21;22]  ->  aqui 0 e [14,20,21])
    pos_target_variable = 0                       # PIB, 1a coluna de y
    fin_target_variable_pos = np.array([14, 20, 21])  # House Prices, Credit, S&P500

    # Break in 2008Q2 for real credit
    indbreak = np.where(dates == 2008)[0][0]

    y[:indbreak + 1, 20] = (
        y[:indbreak + 1, 20]
        - np.mean(y[:indbreak + 1, 20])
    )

    y[indbreak + 1:, 20] = (
        y[indbreak + 1:, 20]
        - np.mean(y[indbreak + 1:, 20])
    )

    tic = time.time()

    # =====================================================================
    # MINIMISING ONE STEP AHEAD OUT OF SAMPLE RMSE
    # =====================================================================
    # .m: fminsearch(@(l) BN_BVAR_oos_RMSE(y,p,l,1,pos_target_variable), 0,
    #                optimset('Display','off','TolX',1e-8))
    lambda_opt = fmin(
        lambda x: BN_BVAR_oos_RMSE(
            y,
            p,
            x[0],
            1,
            pos_target_variable
        ),
        x0=np.array([0.0]),
        disp=False,
        xtol=1e-8,
        ftol=1e-4,
    )[0]

    # =====================================================================
    # MAIN ESTIMATION
    # =====================================================================
    (
        BN_cycle,
        Info_decom,
        shock_decom_cholesky,
        IRF_temp,
        _,
        cross_correlation_cholesky,
    ) = BN_BVAR_Fshock(
        y,
        p,
        lambda_opt,
        1,
        np.concatenate([
            [pos_target_variable],
            fin_target_variable_pos
        ]),
        'Decomposition',
        'Cross_Correlations',
        'Choleski',
    )

    IRF = {}
    IRF[1] = IRF_temp[15 * N:16 * N, :]

    Std_err = cross_correlation_cholesky['Std_err']

    FEVD = np.cumsum(IRF_temp ** 2, axis=1)

    total_variance = np.zeros((N, FEVD.shape[1]))

    for jj in range(N):
        total_variance[jj, :] = np.sum(FEVD[jj::N, :], axis=0)

    FEVD_chol = safe_fevd_division(FEVD, total_variance)

    # =====================================================================
    # PENALTY FUNCTION APPROACH
    # =====================================================================
    (
        _,
        Info_decom_PF,
        shock_decom_PF,
        IRF_temp,
        _,
        cross_correlation_PF,
    ) = BN_BVAR_Fshock(
        y,
        p,
        lambda_opt,
        1,
        np.concatenate([
            [pos_target_variable],
            fin_target_variable_pos
        ]),
        'Decomposition',
        'Cross_Correlations',
        'Penalty_Function',
    )

    IRF[2] = IRF_temp[0:N, :]

    FEVD = np.cumsum(IRF_temp ** 2, axis=1)
    FEVD_PF = safe_fevd_division(FEVD, total_variance)

    # =====================================================================
    # NARRATIVE SIGN RESTRICTIONS
    # =====================================================================
    if (
        structural_decomposition == '1'
        or financial_shocks_share == '1'
    ):

        (
            _,
            _,
            shock_decom_sign_all,
            IRF_temp,
            _,
            _,
        ) = BN_BVAR_Fshock(
            y,
            p,
            lambda_opt,
            1,
            np.concatenate([
                [pos_target_variable],
                fin_target_variable_pos
            ]),
            'Decomposition',
            'FRS_Sign_Narrative',
        )

        if isinstance(IRF_temp, dict):
            IRF[3] = IRF_temp['MT'][0:N, :]
            IRF_all_signs = IRF_temp['all']
        else:
            IRF[3] = IRF_temp[0:N, :]
            IRF_all_signs = IRF_temp

        shock_decom_sign = {}

        cycle_array = np.asarray(shock_decom_sign_all['cycle'])
        trend_array = np.asarray(shock_decom_sign_all['trend'])

        if cycle_array.ndim >= 4:
            shock_decom_sign['cycle'] = np.mean(cycle_array, axis=3)
        elif cycle_array.ndim == 3:
            shock_decom_sign['cycle'] = cycle_array
        elif cycle_array.ndim == 2:
            shock_decom_sign['cycle'] = cycle_array[:, :, np.newaxis]
        else:
            shock_decom_sign['cycle'] = np.zeros((1, 1, 1))

        if trend_array.ndim >= 4:
            shock_decom_sign['trend'] = np.mean(trend_array, axis=3)
        elif trend_array.ndim == 3:
            shock_decom_sign['trend'] = trend_array
        elif trend_array.ndim == 2:
            shock_decom_sign['trend'] = trend_array[:, :, np.newaxis]
        else:
            shock_decom_sign['trend'] = np.zeros((1, 1, 1))

        if financial_shocks_share == '1':

            np.savez(
                'sign_results.npz',
                shock_decom_sign_all=shock_decom_sign_all,
                dates=dates,
            )

        if isinstance(IRF_all_signs, np.ndarray) and IRF_all_signs.ndim == 3:
            FEVD_sign = np.zeros_like(IRF_all_signs)

            for jj in range(IRF_all_signs.shape[2]):
                FEVD_sign[:, :, jj] = safe_fevd_division(
                    np.cumsum(
                        IRF_all_signs[:, :, jj] ** 2,
                        axis=1
                    ),
                    total_variance
                )
        else:
            FEVD_sign = safe_fevd_division(
                np.cumsum(IRF_all_signs ** 2, axis=1),
                total_variance
            )

    # =====================================================================
    # DATASET WITHOUT FINANCIAL VARIABLES
    # =====================================================================
    y_no_finance = y.copy()

    y_no_finance = np.delete(
        y_no_finance,
        ind['Fin_var'],
        axis=1
    )

    (
        BN_cycle_no_finance,
        *_,
    ) = BN_BVAR_Fshock(
        y_no_finance,
        p,
        lambda_opt,
        1,
        np.array([pos_target_variable]),
    )

    print('Basic Results Estimation Done')

    toc = time.time()

    print(f'Elapsed time: {toc - tic:.2f} seconds')

    resultado = {
        'y': y,
        'dates': dates,
        'Variables': Variables,
        'IRF': IRF,
        'FEVD_chol': FEVD_chol,
        'FEVD_PF': FEVD_PF,
        'lambda': lambda_opt,
        'BN_cycle': BN_cycle,
        'BN_cycle_no_finance': BN_cycle_no_finance,
        'pos_target_variable': pos_target_variable,
        'fin_target_variable_pos': fin_target_variable_pos,
        'ind_Fin_var': ind['Fin_var'],
        'Info_decom': Info_decom,
        'Info_decom_PF': Info_decom_PF,
        'shock_decom_cholesky': shock_decom_cholesky,
        'shock_decom_PF': shock_decom_PF,
        'cross_correlation_cholesky': cross_correlation_cholesky,
        'cross_correlation_PF': cross_correlation_PF,
        'Std_err': Std_err,
        'cumvar': cumvar,
    }

    if structural_decomposition == '1' or financial_shocks_share == '1':
        resultado['shock_decom_sign'] = shock_decom_sign            # medias entre sorteios
        resultado['shock_decom_sign_all'] = shock_decom_sign_all    # bruto (T,N,n_targets,n_draws) -- usado por Table_1
        resultado['FEVD_sign'] = FEVD_sign

    return resultado