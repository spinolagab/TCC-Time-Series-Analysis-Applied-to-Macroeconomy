# 🇧🇷 GUIA RÁPIDO DE USO - py_bvar

## ⚡ Instalação (Faça Uma Vez)

```bash
# Abra PowerShell e navegue até o diretório
cd "d:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Code\Python\py_bvar"

# Instale as dependências
pip install -r requirements.txt
```

**Tempo esperado:** 2-5 minutos

---

## 📚 Exemplo 1: BVAR Básico (5 linhas)

```python
import sys
sys.path.insert(0, r'd:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Code\Python')

import numpy as np
from py_bvar import decomposition

# Seus dados (pode ser PAYEMS ou macro)
dados = np.random.randn(200, 4)  # 200 meses, 4 variáveis

# Execute o pipeline completo em UMA linha
resultado = decomposition.bn_decomposition_full(dados, p=4, lambda_param=0.5)

# Acesse os resultados
tendencia = resultado['trend']    # Componente permanente
ciclo = resultado['cycle']        # Componente transiente
irf = resultado['IRF']           # Funções de resposta ao impulso

print(f"Tendência shape: {tendencia.shape}")
print(f"Ciclo shape: {ciclo.shape}")
print(f"IRF shape: {irf.shape}")
```

**Output esperado:**
```
Tendência shape: (200, 4)
Ciclo shape: (200, 4)
IRF shape: (16, 41)
```

---

## 📊 Exemplo 2: Com PAYEMS Real

```python
import sys
sys.path.insert(0, r'd:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Code\Python')

import pandas as pd
import numpy as np
from py_bvar import core, identification, irf as irf_module

# Carregue PAYEMS
payems_csv = pd.read_csv(r'd:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Data\PAYEMS.csv')

# Preparação de dados
payems_raw = payems_csv['value'].values
payems_log = np.log(payems_raw)
payems_diff = np.diff(payems_log)

# Converta para matriz (T, 1) para VAR
dados = payems_diff[:, np.newaxis]

# Estime BVAR
bvar = core.bn_bvar_estimation(dados, p=2, lambda_param=0.5)

# Identifique (Cholesky para 1 variável é trivial)
A0 = np.array([[np.sqrt(bvar['Sigma'][0, 0])]])

# Calcule IRF
IRF = irf_module.calculate_irf(bvar['Companion'], N=1, p=2, A0=A0, horizon=12)

print(f"PAYEMS crescimento médio: {np.mean(payems_diff)*100:.3f}% ao mês")
print(f"PAYEMS volatilidade: {np.std(payems_diff)*100:.3f}%")
print(f"IRF para 12 meses: {IRF.flatten()}")
```

---

## 🔍 Exemplo 3: Identificação com Restrições de Sinal

```python
import sys
sys.path.insert(0, r'd:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Code\Python')

import numpy as np
from py_bvar import core, identification, irf as irf_module

# Dados: [PIB, Preço_Ações, Spread_Crédito]
dados = np.random.randn(200, 3)

# Estime BVAR
bvar = core.bn_bvar_estimation(dados, p=2, lambda_param=0.5)

# Defina restrições de sinal para choque financeiro:
# Restrição: choque financeiro REDUZ preço de ações
restrições = np.array([
    [0, 0, 0],      # PIB: sem restrição
    [-1, 0, 0],     # Ações: reage NEGATIVAMENTE ao choque 0 (financeiro)
    [1, 0, 0],      # Spread: reage POSITIVAMENTE ao choque 0
])

# Identifique via restrições de sinal
sr_id = identification.SignRestrictionID(
    Sigma=bvar['Sigma'],
    sign_restrictions=restrições,
    nper=8,         # 8 trimestres
    n_draws=500     # Teste 500 rotações aleatórias
)

A0_draws, taxa_aceitacao = sr_id.identify(
    Companion=bvar['Companion'],
    residuals=bvar['U']
)

print(f"Taxa de aceitação: {taxa_aceitacao*100:.1f}%")
print(f"Número de draws aceitos: {A0_draws.shape[2]}")

if A0_draws.shape[2] > 0:
    A0 = A0_draws[:, :, 0]  # Use primeiro draw aceito
    print("✓ Identificação bem-sucedida!")
```

---

## 📈 Exemplo 4: Gerar Gráficos

```python
import sys
sys.path.insert(0, r'd:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Code\Python')

import numpy as np
import matplotlib.pyplot as plt
from py_bvar import decomposition

# Dados
dados = np.random.randn(200, 3)

# Decomposição
result = decomposition.bn_decomposition_full(dados, p=2, lambda_param=0.5)

# Gráfico: Tendência vs Ciclo
fig, axes = plt.subplots(3, 1, figsize=(12, 8))

for i in range(3):
    axes[i].plot(result['y'][:, i], 'b-', linewidth=2, label='Original')
    axes[i].plot(result['trend'][:, i], 'r--', linewidth=2, label='Tendência')
    axes[i].fill_between(range(200), result['cycle'][:, i], alpha=0.3, label='Ciclo')
    axes[i].set_ylabel(f'Variável {i}')
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.xlabel('Tempo')
plt.suptitle('Decomposição Beveridge-Nelson')
plt.tight_layout()
plt.show()
```

---

## 🧪 Exemplo 5: Teste da Instalação

```python
import sys
sys.path.insert(0, r'd:\Documents\Mackenzie\Sétimo Semestre\TCC-Time-Series-Analysis-Applied-to-Macroeconomy\Code\Python')

# Teste de importação
try:
    from py_bvar import core, irf, decomposition, identification, posterior
    print("✓ py_bvar importado com sucesso!")
    
    # Teste rápido
    dados = np.random.randn(100, 2)
    resultado = decomposition.bn_decomposition_full(dados, p=2, lambda_param=0.5)
    print("✓ Pipeline executado com sucesso!")
    print(f"  Trend shape: {resultado['trend'].shape}")
    print(f"  Cycle shape: {resultado['cycle'].shape}")
    print(f"  IRF shape: {resultado['IRF'].shape}")
    
except Exception as e:
    print(f"✗ Erro: {e}")
    print("Execute: pip install -r requirements.txt")
```

---

## 💾 Salvando Resultados

```python
import pickle
import json

# Salvar objeto Python inteiro
with open('resultado_bvar.pkl', 'wb') as f:
    pickle.dump(resultado, f)

# Carregar depois
with open('resultado_bvar.pkl', 'rb') as f:
    resultado_carregado = pickle.load(f)

# Salvar tendência em CSV
import pandas as pd
df = pd.DataFrame(resultado['trend'], columns=['Var0', 'Var1', 'Var2'])
df.to_csv('tendencia.csv', index=False)

# Salvar IRF em arquivo numpy
np.save('irf.npy', resultado['IRF'])
```

---

## ⏱️ Performance Esperada

| Operação | Tempo | Dados |
|----------|-------|-------|
| BVAR estimation | ~50 ms | 200×4 |
| Cholesky ID | <1 ms | 4×4 |
| IRF (40 horizons) | ~5 ms | 4 vars |
| Decomposição completa | ~100 ms | 200×4 |
| Posterior 100 draws | ~2 s | 200×4 |
| **Posterior 1000 draws (8 cores)** | **~15 s** | 200×4 |

---

## 🐛 Problemas Comuns

### Problema 1: `ModuleNotFoundError`
```python
# ❌ Errado
from py_bvar import core

# ✓ Correto - adicione ao início do script
import sys
sys.path.insert(0, r'd:\...\Code\Python')
from py_bvar import core
```

### Problema 2: Dados com NaN
```python
# Remover NaN
dados_limpo = dados[~np.isnan(dados).any(axis=1)]

# Ou substituir por média
dados[np.isnan(dados)] = np.nanmean(dados)
```

### Problema 3: "Singular matrix"
```python
# Aumentar regularização
resultado = decomposition.bn_decomposition_full(
    dados, 
    p=2, 
    lambda_param=1.0  # Aumentar λ
)
```

### Problema 4: Muito Lento
```python
# Use paralelização
from py_bvar import posterior

result = posterior.generate_posterior_irf_shares(
    y=dados,
    p=2,
    n_posterior_draws=1000,
    n_jobs=-1,  # ← AQUI: usa todos os cores
    identification_method='cholesky'
)
```

---

## 📖 Documentação Completa

Para documentação detalhada:

```python
# Ver documentação de uma função
from py_bvar import decomposition
help(decomposition.bn_decomposition_full)

# Ou abrir arquivo README
# arquivo: d:\...\Code\Python\py_bvar\README.md
```

---

## 🎯 Para Seu TCC

**Passo 1: Carregue seus dados**
```python
# PAYEMS
dados = pd.read_csv('PAYEMS.csv')
y_payems = dados['value'].values
```

**Passo 2: Prepare**
```python
y_log_diff = np.diff(np.log(y_payems))
dados_tcc = y_log_diff[:, np.newaxis]
```

**Passo 3: Analise**
```python
resultado = decomposition.bn_decomposition_full(dados_tcc, p=4, lambda_param=0.5)
```

**Passo 4: Visualize**
```python
# Ver exemplos em: py_bvar/examples.py
```

**Passo 5: Documente no TCC**
- Gráficos: Tendência-Ciclo, IRF, Decomposição histórica
- Texto: Metodologia BVAR-BN, resultados, interpretação
- Código: Inclua em apêndice

---

## 📞 Atalhos Úteis

```python
# Abrir notebook de testes
jupyter notebook "01_BVAR_Test_Integration.ipynb"

# Executar exemplos
python py_bvar/examples.py

# Verificar versão de pacotes
pip list | grep -E "(numpy|pandas|scipy|statsmodels|joblib)"
```

---

## ✅ Checklist Antes de Submeter TCC

- [ ] Dados PAYEMS carregados e limpos
- [ ] BVAR estimado com λ ótimo
- [ ] IRF calculadas e interpretadas
- [ ] Gráficos: Trend-Cycle, IRF, Decomposição
- [ ] Testes de estabilidade/robustez
- [ ] Resultados documentados com tabelas
- [ ] Código replicável incluído no apêndice
- [ ] Referências (Berger et al. 2022) citadas
- [ ] Revisado por orientador

---

**Sucesso com seu TCC! 🎓**

Para dúvidas: consulte `py_bvar/README.md` ou execute `help(funcao)`
