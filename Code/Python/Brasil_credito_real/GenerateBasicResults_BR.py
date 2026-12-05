"""
Adaptacao de GenerateBasicResults.py (EUA) para o painel brasileiro de 11
variaveis (painel_core_11var_<variante>.csv, gerado por build_panel.py).

Diferencas estruturais em relacao ao original, e o motivo de cada uma:

1. O painel brasileiro ja vem TRANSFORMADO (build_panel.py ja aplica
   log-diff/nivel por variavel) -- diferente do .xlsx americano, que traz
   niveis brutos e GenerateBasicResults.py aplica trans_code ali dentro. Por
   isso aqui nao ha etapa de transformacao: y = painel_core_11var direto.

2. So 11 variaveis, nao 23. As correspondencias com o modelo original (ver
   Code/Python/Brasil/build_panel.py, dict VARIAVEIS) cobrem PIB, Consumo,
   IPCA, Producao Industrial, Capacidade de Utilizacao, Selic, M1, M2,
   Credito, Ibovespa e VIX/proxy de volatilidade. Desemprego, Horas
   Trabalhadas e Produtividade ficam de fora deste painel (cobertura so
   desde 2012, buraco na pandemia -- ver painel_tardias_3var).

3. FALTAM, sem substituto neste painel: Excess Bond Premium e House Prices.
   Isso importa mais do que parecia a principio: NAO E SO o ramo
   FRS_Sign_Narrative que depende do EBP -- o proprio BN_BVAR_Fshock.py tem
   o indice 15 (posicao do EBP na ordem de 23 variaveis dos EUA) hardcoded
   em TRES lugares (linhas 233, 253, 351), usado tanto por 'Choleski'
   (o choque financeiro Choleski E, por construcao, a propria inovacao do
   EBP, ordenado por ultimo) quanto por 'Penalty_Function' (a matriz de
   sinal RR tem RR[15,0]=1 fixando o sinal do EBP). Alem disso, o vetor de
   sinal usado por Penalty_Function/FRS_Sign_Narrative (_RR_SIGN_NARRATIVE
   em BN_BVAR_Fshock.py) tem 23 posicoes, uma por variavel americana, na
   ordem exata do y americano -- nao existe um jeito mecanico de "encaixar"
   isso em 11 variaveis brasileiras numa ordem diferente.

   BN_BVAR_Fshock.py e FSR_financial_shock_sign_restriction_narrative_change.py
   foram alterados (parametros novos, com default identico ao comportamento
   fixo original -- o painel americano nao muda) para aceitar essas 4
   decisoes em vez de indices fixos:

   (a) Variavel-ancora do choque financeiro: CREDITO. E a unica das 3
       variaveis financeiras brasileiras (Credito, Ibovespa, Volatilidade)
       que fala sobre mercado de CREDITO como o EBP -- so que EBP e um
       PRECO (spread) e Credito e uma QUANTIDADE (estoque). Isso tem uma
       consequencia direta: Credito sai da lista de alvos da decomposicao
       (nao faz sentido decompor o ciclo do Credito pelo "choque
       financeiro" quando o choque financeiro E, por construcao, a propria
       inovacao do Credito -- seria quase tautologico). Os alvos ficam so
       PIB e Ibovespa.

   (b) Padrao de sinais do choque financeiro adverso (usado por
       Penalty_Function e FRS_Sign_Narrative), na ordem de `Variables`:
           PIB=-1, Consumo=-1, IPCA=0, Producao_Industrial=-1,
           Cap_Utilizacao=-1, Selic=0, M1=0, M2=0, Credito=-1,
           Ibovespa=-1, Volatilidade_VIX=+1
       Selic e IPCA ficam SEM restricao (0), diferente do Fed Funds
       americano (-1): nos EUA, corte de juros e a resposta padrao a um
       choque financeiro adverso; no Brasil, a resposta historica e mista
       (alta em 2002/2015-16 por defesa cambial/repasse de inflacao, corte
       em 2020) -- e a mesma logica que o proprio artigo ja usa em
       variaveis sem sinal teorico claro (PPI, Horas, Produtividade, etc:
       0), so que aplicada de forma consistente com o regime brasileiro.
       Credito entra com -1 (nao +1 como o EBP): e uma quantidade que
       CONTRAI num aperto de credito, nao um preco que sobe -- confundir
       essa direcao inverteria a identificacao.

   (c) Restricao de Investment: REMOVIDA, sem substituto. Nao temos
       Investimento entre as 14 variaveis com correspondencia direta, e
       nao ha uma proxy honesta dentro dessas 14 (Producao_Industrial ja
       tem sua propria restricao de sinal, usa-la de novo seria
       redundante/conflitante). A identificacao fica um pouco menos
       "afiada" (aceita um conjunto levemente maior de rotacoes) mas
       continua valida -- e uma restricao a menos entre varias, nao a
       ancora principal.

   (d) Janela da restricao narrativa: 2008Q3-Q4 (Lehman), mesma do artigo
       original -- por continuidade metodologica e porque e uma narrativa
       de choque financeiro "puro" bem aceita (o Brasil sentiu via fuga de
       capital e credito de comercio exterior; Ibovespa caiu ~50% em
       2008). NAO usamos 2015-16 (recessao domestica) porque esse episodio
       mistura fiscal/politico/confianca -- mais dificil de defender como
       choque *predominantemente* financeiro, o que enfraquece a logica da
       restricao narrativa.

   Essas 4 escolhas sao decisoes de design, nao fatos mecanicos -- estao
   documentadas tambem no Documento TCC 2.tex, de forma explicita como
   adaptacao (nao como equivalencia exata ao artigo original).

4. fin_target_variable_pos = [Ibovespa] (1 alvo alem do PIB -- Credito virou
   a variavel-ancora, ver (a) acima; sem House Prices).
   ind['Fin_var'] = [Credito, Ibovespa, Volatilidade_VIX] (continua sendo
   removido inteiro no BVAR "sem financeiras", independente do papel de
   cada uma na identificacao).

5. Sem o ajuste "Break in 2008Q2 for real credit" do .m -- isso era uma
   correcao de nivel especifica dos dados brutos americanos (provavel
   redefinicao de serie do BIS), nao algo exigido pelo modelo em si. Ainda
   nao verificamos se o Credito brasileiro tem uma quebra de nivel
   equivalente; se aparecer nos plots, tratamos depois.
"""
import os
import sys
import time
import warnings

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_TRADUCAO_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "TraduçãoPy"))
_FUNC_DIR = os.path.join(_TRADUCAO_DIR, "_func")

for d in (_TRADUCAO_DIR, _FUNC_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import fmin  # noqa: E402
from scipy.stats import ttest_ind  # noqa: E402

from BN_BVAR_oos_RMSE import BN_BVAR_oos_RMSE  # noqa: E402
from BN_BVAR_Fshock import BN_BVAR_Fshock  # noqa: E402
from supFadjustment import supFadjustment  # noqa: E402
from GenerateBasicResults import safe_fevd_division  # noqa: E402

warnings.filterwarnings("ignore")

Variables = [
    'PIB', 'Consumo', 'IPCA', 'Producao_Industrial', 'Cap_Utilizacao',
    'Selic', 'M1', 'M2', 'Credito', 'Ibovespa', 'Volatilidade_VIX',
]

FINANCIAL_SHOCK_IDX = 8   # Credito -- ver nota (a) no topo do arquivo

# padrao de sinais do choque financeiro adverso -- ver nota (b) no topo
RR_BR = np.array(
    [-1, -1, 0, -1, -1, 0, 0, 0, -1, -1, 1],
    dtype=float,
)

# codigo de transformacao ja aplicado em build_panel.py (so para saber quais
# IRFs precisam ser acumuladas -- cumvar = colunas com codigo 1)
TRANS_CODE = {
    'PIB': 1, 'Consumo': 1, 'IPCA': 0, 'Producao_Industrial': 1,
    'Cap_Utilizacao': 0, 'Selic': 0, 'M1': 1, 'M2': 1, 'Credito': 1,
    'Ibovespa': 1, 'Volatilidade_VIX': 0,
}


def GenerateBasicResults_BR(variant='medias_trimestrais', run_identification=True,
                             n_sign_draws=1000, sign_seed=0, seasonal_adjusted=False):
    """seasonal_adjusted=True le painel_core_11var_<variante>_sa.csv, gerado por
    build_panel_sa.py (ajuste sazonal STL nas series com R2 de calendario >= 0,15)."""
    p = 4

    slug = {
        'medias_trimestrais': 'medias_trimestrais',
        'ultimo_mes_trimestre': 'ultimo_mes_trimestre',
    }[variant]

    painel = pd.read_csv(
        os.path.join(_THIS_DIR, f"painel_core_11var_{slug}{'_sa' if seasonal_adjusted else ''}.csv"),
        parse_dates=['data'],
    )

    dates_dt = painel['data']
    # mesmo formato decimal (ano + fracao de trimestre) usado no lado
    # americano, para reaproveitar supFadjustment/plots sem alteracao
    dates = dates_dt.dt.year.values + (dates_dt.dt.month.values - 1) / 12.0

    y = painel[Variables].values.astype(float)
    T, N = y.shape

    cumvar = np.array([i for i, v in enumerate(Variables) if TRANS_CODE[v] == 1])

    # =====================================================================
    # STATIONARITY ADJUSTMENT (identico ao lado americano)
    # =====================================================================
    t = int(np.floor(T / 2 + 0.5))

    for jj in range(N):
        _, pvalue = ttest_ind(
            y[:t, jj], y[t:, jj], equal_var=True, nan_policy='omit',
        )
        if pvalue < 0.1:
            y[:, jj] = supFadjustment(y[:, jj], dates, Variables[jj])

    pos_target_variable = 0                          # PIB
    fin_target_variable_pos = np.array([9])           # Ibovespa (Credito virou ancora, ver nota (a))
    ind_Fin_var = [8, 9, 10]                          # Credito, Ibovespa, VIX

    # janela narrativa 2008Q3-Q4 (Lehman), localizada na data real do
    # painel brasileiro (nao e um indice fixo como no .m -- ver nota (d))
    narr_q3 = int(painel.index[dates_dt == pd.Timestamp('2008-09-01')][0])
    narr_q4 = int(painel.index[dates_dt == pd.Timestamp('2008-12-01')][0])
    narr_end = narr_q4 + 1

    tic = time.time()

    # =====================================================================
    # MINIMISING ONE STEP AHEAD OUT OF SAMPLE RMSE
    # =====================================================================
    lambda_opt = fmin(
        lambda x: BN_BVAR_oos_RMSE(y, p, x[0], 1, pos_target_variable),
        x0=np.array([0.0]), disp=False, xtol=1e-8, ftol=1e-4,
    )[0]

    targets = np.concatenate([[pos_target_variable], fin_target_variable_pos])

    if not run_identification:
        # =================================================================
        # BEVERIDGE-NELSON + CORRELACOES INCONDICIONAIS, sem identificar o
        # choque financeiro ('Cross_Correlations' sozinho, sem
        # 'Decomposition', nao toca em financial_shock_idx/RR_BR).
        # =================================================================
        (
            BN_cycle, Info_decom, shock_decom, IRF, FEVD, cross_correlation,
        ) = BN_BVAR_Fshock(y, p, lambda_opt, 1, targets, 'Cross_Correlations')
        resultado_extra = {'cross_correlation': cross_correlation}
    else:
        # =================================================================
        # CHOLESKY (choque financeiro = propria inovacao do Credito)
        # =================================================================
        (
            BN_cycle, Info_decom, shock_decom_cholesky, IRF_temp, _,
            cross_correlation_cholesky,
        ) = BN_BVAR_Fshock(
            y, p, lambda_opt, 1, targets,
            'Decomposition', 'Cross_Correlations', 'Choleski',
            financial_shock_idx=FINANCIAL_SHOCK_IDX,
        )
        # bloco de linhas correspondente ao choque identificado (Credito,
        # indice FINANCIAL_SHOCK_IDX -- .m/EUA usava 15*N:16*N porque la o
        # EBP era o indice 15; aqui e o indice 8)
        IRF = {1: IRF_temp[FINANCIAL_SHOCK_IDX * N:(FINANCIAL_SHOCK_IDX + 1) * N, :]}
        Std_err = cross_correlation_cholesky['Std_err']

        FEVD_raw = np.cumsum(IRF_temp ** 2, axis=1)
        total_variance = np.zeros((N, FEVD_raw.shape[1]))
        for jj in range(N):
            total_variance[jj, :] = np.sum(FEVD_raw[jj::N, :], axis=0)
        FEVD_chol = safe_fevd_division(FEVD_raw, total_variance)

        # =================================================================
        # PENALTY FUNCTION
        # =================================================================
        (
            _, Info_decom_PF, shock_decom_PF, IRF_temp, _, cross_correlation_PF,
        ) = BN_BVAR_Fshock(
            y, p, lambda_opt, 1, targets,
            'Decomposition', 'Cross_Correlations', 'Penalty_Function',
            financial_shock_idx=FINANCIAL_SHOCK_IDX, pf_second_idx=None,
        )
        IRF[2] = IRF_temp[0:N, :]
        FEVD_raw = np.cumsum(IRF_temp ** 2, axis=1)
        FEVD_PF = safe_fevd_division(FEVD_raw, total_variance)

        # =================================================================
        # SIGN + NARRATIVE (janela 2008Q3-Q4, sem restricao de Investment)
        # =================================================================
        (
            _, _, shock_decom_sign_all, IRF_temp, _, _,
        ) = BN_BVAR_Fshock(
            y, p, lambda_opt, 1, targets, 'Decomposition', 'FRS_Sign_Narrative',
            n_sign_draws=n_sign_draws, sign_seed=sign_seed,
            financial_shock_idx=FINANCIAL_SHOCK_IDX,
            sign_restriction_vector=RR_BR,
            investment_idx=None,
            narr_q3=narr_q3, narr_q4=narr_q4, narr_end=narr_end,
        )
        IRF[3] = IRF_temp['MT'][0:N, :] if isinstance(IRF_temp, dict) else IRF_temp[0:N, :]

        shock_decom_sign = {
            'cycle': np.mean(np.asarray(shock_decom_sign_all['cycle']), axis=3),
            'trend': np.mean(np.asarray(shock_decom_sign_all['trend']), axis=3),
        }

        resultado_extra = {
            'FEVD_chol': FEVD_chol,
            'FEVD_PF': FEVD_PF,
            'Info_decom': Info_decom,
            'Info_decom_PF': Info_decom_PF,
            'shock_decom_cholesky': shock_decom_cholesky,
            'shock_decom_PF': shock_decom_PF,
            'shock_decom_sign': shock_decom_sign,
            'shock_decom_sign_all': shock_decom_sign_all,
            'cross_correlation_cholesky': cross_correlation_cholesky,
            'cross_correlation_PF': cross_correlation_PF,
            'Std_err': Std_err,
            'IRF': IRF,
        }

    # =====================================================================
    # DATASET SEM VARIAVEIS FINANCEIRAS
    # =====================================================================
    y_no_finance = np.delete(y.copy(), ind_Fin_var, axis=1)
    (BN_cycle_no_finance, *_) = BN_BVAR_Fshock(
        y_no_finance, p, lambda_opt, 1, np.array([pos_target_variable]),
    )

    print(f"Basic Results Estimation Done (Brasil, identificacao={'sim' if run_identification else 'nao'})")
    print(f'Elapsed time: {time.time() - tic:.2f} seconds')

    resultado = {
        'y': y,
        'dates': dates,
        'Variables': Variables,
        'lambda': lambda_opt,
        'BN_cycle': BN_cycle,
        'BN_cycle_no_finance': BN_cycle_no_finance,
        'pos_target_variable': pos_target_variable,
        'fin_target_variable_pos': fin_target_variable_pos,
        'ind_Fin_var': ind_Fin_var,
        'cumvar': cumvar,
    }
    resultado.update(resultado_extra)
    return resultado


if __name__ == '__main__':
    variant = sys.argv[1] if len(sys.argv) > 1 else 'medias_trimestrais'
    r = GenerateBasicResults_BR(variant)
    print(f"lambda otimo: {r['lambda']:.4f}")
    print(f"BN cycle PIB, ultimas 8 obs: {np.round(r['BN_cycle'][-8:, 0], 3)}")
