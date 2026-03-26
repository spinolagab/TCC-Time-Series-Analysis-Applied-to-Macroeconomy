# Python BVAR (Bayesian Vector Autoregression) Translation

**Tradução completa do código MATLAB: Berger, Richter & Wong (2022)**
> "A Unified Approach for Jointly Estimating the Business and Financial Cycle, and the Role of Financial Factors"
> Journal of Economic Dynamics and Control

## 📋 Visão Geral

Este projeto contém a tradução Python completa do framework BVAR-BN (Bayesian VAR com Beveridge-Nelson decomposition) da pesquisa de Berger et al. (2022).

**Estrutura modular:**

```
py_bvar/
├── __init__.py              # Package initialization
├── core.py                  # OLS VAR, Minnesota Prior, BVAR estimation
├── irf.py                   # IRF, FEVD, Historical Decomposition
├── decomposition.py         # Beveridge-Nelson decomposition, Trend/Cycle split
├── identification.py        # Cholesky, Penalty Function, Sign Restrictions
├── posterior.py             # Posterior simulation, parallelization (joblib)
├── utils.py                 # Matrix operations, utilities
└── requirements.txt         # Dependencies
```

---

## 🎯 Funcionalidades Implementadas

### **1. Core VAR Estimation** (`core.py`)

| Função | Descrição | Equivalente MATLAB |
|--------|-----------|------------------|
| `olsvar()` | Estimação OLS VAR(p) | `olsvar.m` |
| `minnesota_prior()` | Dummy observations para Prior de Minnesota | `BN_BVAR_Fshock.m` (linhas ~100-150) |
| `bn_bvar_estimation()` | Estimação BVAR com Minnesota Prior | Parte core do `GenerateBasicResults.m` |
| `lambda_optimization()` | Otimização de λ via RMSE out-of-sample | `BN_BVAR_oos_RMSE.m` |

**Exemplo de uso:**
```python
from py_bvar import core

# Estimação BVAR
bvar_result = core.bn_bvar_estimation(
    y=data,           # (T, N) matriz de dados
    p=4,              # número de lags
    lambda_param=0.5  # hiperparâmetro de regularização
)

# Acesso aos resultados
A = bvar_result['A']              # Coeficientes BVAR
Sigma = bvar_result['Sigma']      # Matriz de covariância residual
Companion = bvar_result['Companion']  # Matriz companheira
```

---

### **2. Impulse Response Functions** (`irf.py`)

| Função | Descrição | Equivalente MATLAB |
|--------|-----------|------------------|
| `calculate_irf()` | Cálculo de IRF via potências de matriz companheira | `calculate_IRF.m` |
| `fevd()` | Decomposição de Variância do Erro de Previsão | N/A (código auxiliar) |
| `historical_decomposition()` | Decomposição histórica: atribui movimentos a shocks | `Historical_decomposition.m` |
| `irf_to_dataframe()` | Conversão para DataFrames pandas | N/A (utilitário) |
| `cumulative_irf()` | IRF cumulativo para variáveis integradas | N/A (utilitário) |

**Exemplo de uso:**
```python
from py_bvar import irf

# Cálculo de IRF
IRF_matrix = irf.calculate_irf(
    Companion=Companion,
    N=3,           # número de variáveis
    p=2,           # número de lags
    A0=A0,         # Matriz de impacto estrutural (ex: Cholesky)
    horizon=40     # horizonte em períodos
)
# Shape: (N*N, horizon+1) = (9, 41)

# Decomposição de variância
FEVD = irf.fevd(IRF_matrix, N=3, horizon=40)
# Shape: (N, N, horizon+1) = (3, 3, 41)

# Decomposição histórica
HD, structural_shocks = irf.historical_decomposition(
    A0=A0,
    Companion=Companion,
    residuals=residuals,
    N=3,
    p=2
)
# HD shape: (N_var, T, N_shocks)
```

---

### **3. Decomposição Beveridge-Nelson** (`decomposition.py`)

| Função | Descrição | Equivalente MATLAB |
|--------|-----------|------------------|
| `beveridge_nelson_decomposition()` | Separa trend (permanente) e cycle (transiente) | Núcleo de `BN_BVAR_Fshock.m` |
| `informational_decomposition()` | Decomposição de ciclo por fontes de choque | `BN_BVAR_Fshock.m` (linhas ~200+) |
| `compute_bn_cycle_share()` | Percentual de variância em ciclo vs trend | Utilitário |
| `bn_decomposition_full()` | Pipeline completo: BVAR → BN → IRF → HD | `GenerateBasicResults.m` completo |

**Matemática:**

$$y_t = \text{trend}_t + \text{cycle}_t$$

onde:
- **Trend (Permanente)**: Efeito de longo prazo dos shocks (via multiplicadores cumulativos)
- **Cycle (Transiente)**: Desvios temporários do trend

$$\text{trend}_t = \int_0^\infty \text{IRF}(h) \cdot \varepsilon_{t-h} \, dh$$

**Exemplo de uso:**
```python
from py_bvar import decomposition

# Decomposição BN completa
bn_result = decomposition.bn_decomposition_full(
    y=data,
    p=4,
    lambda_param=0.5
)

trend = bn_result['trend']       # (T, N) - componente permanente
cycle = bn_result['cycle']       # (T, N) - componente transiente
std_err = bn_result['std_errors']  # Erros padrão do ciclo
```

---

### **4. Identificação Estrutural** (`identification.py`)

Três métodos implementados:

#### **4.1 Cholesky (Triangular)**
```python
from py_bvar.identification import CholeskyID

chol_id = CholeskyID(Sigma)
A0 = chol_id.identify()  # Lower triangular Cholesky decomposition
```

**Propriedades:**
- Impõe ordenação causal
- Rápida (determinística)
- Sensível à ordenação das variáveis
- Equivalente MATLAB: `chol(Sigma, 'lower')`

#### **4.2 Penalty Function (Uhlig 2005)**
```python
from py_bvar.identification import PenaltyFunctionID

# Definir restrições de sinal (0=irrestrito, 1=positivo, -1=negativo)
sign_restrictions = np.array([
    [1, 0, -1],      # restrições na variável 0
    [1, 0,  1],      # restrições na variável 1
    [0, 1,  0]       # restrições na variável 2
])

pf_id = PenaltyFunctionID(Sigma, sign_restrictions, nper=8)
A0 = pf_id.identify(Companion)
```

**Matemática:**
- Rotaciona decomposição Cholesky via matriz ortogonal Q
- Minimiza função de penalidade sujeita a restrições de sinal
- $$\min_Q \|\text{violations}(Q)\|^2$$

#### **4.3 Sign Restrictions + Narrative**
```python
from py_bvar.identification import SignRestrictionID

sr_id = SignRestrictionID(Sigma, sign_restrictions, nper=8, n_draws=1000)

narrative_spec = {
    'constraints': [
        {
            'shock_idx': 0,           # choque financeiro
            'var_idx': 22,            # preço de ações
            'time_period': 143,       # 2008Q3 (Lehman crisis)
            'min_share': 0.5          # explica ≥50% da queda
        }
    ]
}

A0_draws, acceptance_rate = sr_id.identify(
    Companion=Companion,
    residuals=residuals,
    narrative_spec=narrative_spec
)
# Retorna múltiplos draws satisfazendo restrições
```

**Equivalente MATLAB:** `FSR_financial_shock_sign_restriction_narrative_change.m`

---

### **5. Simulação de Posteriores** (`posterior.py`)

| Função | Descrição |
|--------|-----------|
| `generate_posterior_irf_shares()` | Simula distribuições posteriores de IRF com paralelização |
| `posterior_irf_bands()` | Bandas de confiança a partir de draws posteriores |
| `absolute_loss_optimal()` | Critério Inoue-Kilian (absolute loss) para seleção de modelo |
| `posterior_shock_decomposition_at_date()` | Extrai distribuição posterior de contribuições em data específica |

**Paralelização via joblib:**
```python
from py_bvar import posterior

result = posterior.generate_posterior_irf_shares(
    y=data,
    p=4,
    lambda_param=0.5,
    n_posterior_draws=1000,
    identification_method='sign_restriction',
    n_jobs=-1,  # Usa todos os cores disponíveis
    seed=42,
    sign_restrictions=sign_restrictions,
    nper=8
)

# Acessar resultados
IRF_posterior = result['IRF_posterior']      # (N*N, horizon+1, 1000)
shares_posterior = result['shares_posterior'] # (T, N, 1000)
```

**Tempo computacional estimado:**
- **Cholesky**: ~1 minuto para 1000 draws
- **Penalty Function**: ~5-10 minutos para 1000 draws
- **Sign Restrictions**: ~45 minutos para 1000 draws (com 8 cores)

---

## 🚀 Início Rápido

### **1. Instalação de Dependências**

```bash
cd d:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Code\Python\py_bvar

pip install -r requirements.txt
```

### **2. Pipeline Básico**

```python
import sys
sys.path.insert(0, r'd:\...\Code\Python')

import numpy as np
from py_bvar import decomposition

# Seus dados (T, N)
y = np.random.randn(200, 4)

# Executar pipeline completo
result = decomposition.bn_decomposition_full(
    y=y, 
    p=4, 
    lambda_param=0.5
)

# Acessar componentes
trend = result['trend']
cycle = result['cycle']
IRF = result['IRF']
```

### **3. Aplicação em PAYEMS**

Veja notebook: `01_BVAR_Test_Integration.ipynb`

```python
# Carregar PAYEMS
import pandas as pd
payems = pd.read_csv('PAYEMS.csv')

# Transformações
payems_log_diff = np.log(payems['value'].values)
payems_diff = np.diff(payems_log_diff)

# Combinar com outras variáveis macro
data = np.hstack([
    payems_diff[:, np.newaxis],
    unemployment_rate,
    stock_returns,
    # ... outras variáveis
])

# Análise BVAR-BN
result = decomposition.bn_decomposition_full(data, p=4, lambda_param=0.5)
```

---

## 📊 Comparação MATLAB ↔ Python

| Função MATLAB | Python | Status |
|---------------|--------|--------|
| `olsvar.m` | `core.olsvar()` | ✓ Traduzido |
| `BN_BVAR_Fshock.m` | `core.bn_bvar_estimation()` + `decomposition.py` | ✓ Traduzido |
| `calculate_IRF.m` | `irf.calculate_irf()` | ✓ Traduzido |
| `Historical_decomposition.m` | `irf.historical_decomposition()` | ✓ Traduzido |
| `uhligpenalty.m` | `identification.PenaltyFunctionID` | ✓ Traduzido |
| `FSR_financial_shock_...m` | `identification.SignRestrictionID` | ✓ Traduzido |
| `generate_posterior_IRF_shares.m` | `posterior.generate_posterior_irf_shares()` | ✓ Traduzido |
| `absolute_loss.m` | `posterior.absolute_loss_optimal()` | ✓ Traduzido |
| Paralelização MATLAB | `joblib.Parallel()` | ✓ Implementado |

---

## ⚙️ Detalhes Técnicos

### **Matriz Companheira (Companion Matrix)**

A representação VAR(p) é convertida para VAR(1) companheiro:

$$\begin{bmatrix} y_t \\ y_{t-1} \\ \vdots \\ y_{t-p+1} \end{bmatrix} = \begin{bmatrix} A_1 & A_2 & \cdots & A_p \\ I & 0 & \cdots & 0 \\ 0 & I & \ddots & 0 \\ 0 & 0 & \cdots & I \end{bmatrix} \begin{bmatrix} y_{t-1} \\ y_{t-2} \\ \vdots \\ y_{t-p} \end{bmatrix}$$

**Código:**
```python
Companion = utils.construct_companion_matrix(A, N, p)  # Shape: (pN, pN)
```

### **Prior de Minnesota**

Dummy observations para encolhimento de coeficientes:

$$\min_A \|Y^* - X^* A\|^2$$

onde $[X^*, Y^*] = [X, Y; X_d, Y_d]$ (dados + observações dummy)

**Parâmetro de controle:** $\lambda$ (hiperparâmetro de encolhimento)
- Maior $\lambda$ → mais encolhimento (regularização mais forte)
- Menor $\lambda$ → menos encolhimento (mais flexibilidade)

### **Decomposição Beveridge-Nelson**

Componente permanente (trend):

$$\text{trend}_t = \sum_{h=0}^\infty \Phi_h \varepsilon_t$$

onde $\Phi = -C(I - C)^{-1}$ (multiplicador de longo prazo)

Componente transiente (cycle): $\text{cycle}_t = y_t - \text{trend}_t$

---

## 📈 Visualizações Disponíveis

Veja `01_BVAR_Test_Integration.ipynb` para exemplos:

1. **Impulse Response Functions (IRF)**: Grid N×N de respostas
2. **Forecast Error Variance Decomposition (FEVD)**: Contribuição de cada choque
3. **Trend vs Cycle**: Decomposição BN de cada variável
4. **Historical Decomposition**: Atribuição de movimentos a shocks
5. **Shock Contributions Over Time**: Série temporal de contribuições

---

## 🔍 Validação e Testes

### **Testes Unitários Inclusos**

```python
# Executar testes
jupyter notebook 01_BVAR_Test_Integration.ipynb
```

**Casos de teste:**
- ✓ OLS VAR com dados sintéticos
- ✓ Minnesota Prior setup
- ✓ BVAR estimation
- ✓ Cholesky identification
- ✓ IRF calculation
- ✓ FEVD normalization
- ✓ Historical decomposition
- ✓ BN cycle share
- ✓ Full pipeline

---

## 📝 Referências

1. **Berger, T., Richter, K., & Wong, B. (2022).** "A Unified Approach for Jointly Estimating the Business and Financial Cycle, and the Role of Financial Factors." *Journal of Economic Dynamics and Control*, 134, 104238.

2. **Kilian, L., & Lütkepohl, H. (2017).** *Structural Vector Autoregressive Analysis*. Cambridge University Press.

3. **Banbura, M., Giannone, D., & Reichlin, L. (2010).** "Large Bayesian vector auto regressions." *Journal of Applied Econometrics*, 25(1), 71-92.

4. **Uhlig, H. (2005).** "What are the effects of monetary policy on output? Results from an agnostic identification procedure." *Journal of Monetary Economics*, 52(2), 381-419.

5. **Inoue, A., & Kilian, L. (2020).** "Corrigendum to 'The uniform validity of impulse response inference in autoregressions.'" *Journal of Econometrics*, 220(1), 262-265.

---

## 🤝 Próximas Etapas (Roadmap)

- [ ] Testes de reprodutibilidade contra outputs MATLAB
- [ ] Extensão: Modelo com quebras estruturais (`supFadjustment`)
- [ ] Documentação: Exemplos aplicados com PAYEMS + internacionais
- [ ] Performance: Otimizações numéricas (Cython, JAX)
- [ ] Dashboard interativo: Visualizações Plotly/Streamlit

---

## 📧 Contato & Suporte

Tradução realizada para TCC - Time Series Analysis Applied to Macroeconomy
**Mackenzie University, São Paulo, Brazil**

Para dúvidas técnicas sobre a tradução Python, consulte:
- Código: Comentários detalhados em cada função
- Notebooks: `01_BVAR_Test_Integration.ipynb`
