# Ciclos econômicos e financeiros no Brasil: uma adaptação do modelo de Berger, Richter e Wong

Código e dados do Trabalho de Conclusão de Curso de Gabriel Alves de Freitas Spinola Sucupira e Henrique Pena Ribeiro (Faculdade de Computação e Informática, Universidade Presbiteriana Mackenzie; orientador: Prof. Dr. Anderson Adaime de Borba).

O trabalho reproduz, com dados do Brasil, o procedimento de Berger, Richter e Wong (2022, *Journal of Economic Dynamics and Control*, v. 136): BVAR com *prior* de Minnesota, decomposição de Beveridge–Nelson e três identificações do choque financeiro (Cholesky, função de penalidade e restrições de sinal com narrativa). O código foi conferido contra os resultados publicados pelos autores antes de ser aplicado ao Brasil.

Este repositório corresponde ao artigo final (`Texto/final/`, 20 páginas). Nessa versão, o crédito entra em valores correntes (saldo nominal do SFN) e o IPCA, como taxa de variação. Todos os números e figuras do artigo saem das rotinas descritas abaixo.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `Code/Python/Brasil/` | Rotinas, painéis e saídas do artigo (`Plots/`). Os painéis trimestrais nominais ficam na própria pasta (`painel_core_*.csv`) |
| `Code/Python/Brasil_credito_real/` | Rotinas compartilhadas que o artigo reaproveita (calibração de λ, resumo das variantes, checagem de Monte Carlo, limiar de 20% e painel misto, hiato americano reduzido), com os dados e as saídas que elas leem e gravam. Por reaproveitarem o código, essas rotinas também calculam bases alternativas (crédito real e do BIS), que **não entram no artigo**: só as linhas nominais são usadas. Apesar do nome, a pasta não é a versão do artigo |
| `Code/Python/TraduçãoPy/` | Versão em Python do código MATLAB dos autores e reprodução americana (`RUNME.py`, `run_figure7.py`); dados dos autores em `BRW_dataset_baseline_variables.xlsx`; sorteios posteriores da reprodução em `Plots/` |
| `Code/R/` | Coleta original das séries brasileiras (`rbcb` e `ipeadatar`), com os CSVs mensais e trimestrais já gravados |
| `Texto/final/` | Artigo final: `final.tex` e `final.pdf` |
| `Texto/versoes_anteriores/` | Versões anteriores do artigo (v04 a v12; `v12_oficial` é a versão entregue em 09/11/2026, com as correções do orientador) e, em `rascunhos/`, dois rascunhos de outubro de 2026 |
| `Texto/tcc1/` | Relatório do TCC 1 (abril de 2026) |
| `Imagens/` | Figuras dos documentos: `artigo/` (as do artigo final e o selo do cabeçalho), `versoes_anteriores/`, `rascunhos/` e `tcc1/`. As saídas das rotinas ficam em `Plots/`, ao lado do código |
| `Notebook/`, `Data/` | Material do TCC 1 (ver "Origem do projeto") |

## Compilar o artigo

```bash
cd Texto/final
pdflatex final.tex && pdflatex final.tex
```

As figuras vêm de `Imagens/artigo/` (o `\graphicspath` já aponta para lá). O mesmo vale para as versões em `Texto/versoes_anteriores/`, que usam `Imagens/versoes_anteriores/`.

## Requisitos

- Python 3.13 com as versões de `requirements.txt`.
- LaTeX com o pacote `lmodern`, só para as figuras, que usam `text.usetex`.
- R 4.5, só para refazer a coleta original.

```bash
python3 -m venv venv
. venv/bin/activate          # no Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Como reproduzir os resultados

Não há um executor único. As rotinas se rodam uma a uma, **de dentro da própria pasta** (`cd Code/Python/Brasil`, depois `python3 rotina.py`), na ordem abaixo. Todas as estimações usam sementes fixas.

A sequência foi testada em 04/12/2026 numa cópia limpa do repositório, sem as saídas, e levou cerca de 15 minutos num computador de 8 núcleos (num notebook com 4 núcleos, conte com o dobro). Com as ressalvas descritas abaixo (rotinas que recusam sobrescrever e arquivos que a etapa 4 exige), todas as rotinas terminaram sem erro. Contra as saídas guardadas em `Plots/`:
- os painéis refeitos pelas rotinas da etapa 1 e os painéis do limiar de 20% e do painel misto são idênticos aos guardados;
- as saídas da etapa 4 e a incerteza posterior dos contrafactuais são idênticas;
- as 18 figuras em PDF são idênticas em pixels;
- quatro tabelas de `Brasil/Plots/` (`Robustez_quebras/robustez_quebras.csv`, `BR_EUA/correlacoes_defasadas_*.csv` e `Artigo_v5/lambda_ml_lado_a_lado.csv`) foram gravadas por versões anteriores das rotinas: os valores comuns são os mesmos, e a versão atual acrescenta colunas (bandas de 95%, p-valores com erro-padrão robusto, número de observações por defasagem);
- as etapas que baixam dados e a reprodução americana não foram repetidas (ver abaixo).

| Etapa | Rotina (em `Code/Python/Brasil/`, salvo indicação) | O que produz |
|---|---|---|
| 1. Painéis | `build_panel.py`, `build_panel_sa.py` | Painéis trimestrais a partir dos CSVs de `Code/R/`, sem e com ajuste sazonal (STL) |
| 2. λ | `verossimilhanca_marginal.py`, `artigo_lambda_ml.py` | Verossimilhança marginal e λ ótimo (Tabela 5) |
| 2. Contrafactuais | `artigo_contrafactuais.py`, `posterior_contrafactuais.py` | Contribuição do choque financeiro ao hiato (Tabela 7) e bandas posteriores (Figura 3) |
| 2. Amostra até 2019T4 | `artigo_prepandemia.py`, `teste_confirmatorio_pandemia.py`, `robustez_quebras.py` | Variantes A e B, troca das quebras e robustez ao ajuste de quebras (Tabela 8) |
| 2. Comparação com os EUA | `artigo_tabela1_condicional.py`, `concordancia_br_eua.py`, `comparar_ciclos_br_eua.py`, `comparar_ciclos_br_eua_rolling.py` | Correlação condicional, concordância dos estados de ciclo (Tabela 4), correlações defasadas e em janelas móveis |
| 2. Âncoras e janelas | `narrativa_janelas.py`, `artigo_2015_2016.py`, `verificacao_bases.py` | Janelas narrativas, checagem de 2014–2016 e estabilidade das âncoras |
| 2. Variáveis adicionais | `run_br_termos_de_troca.py`, `run_br_fbkf.py` | Termos de troca e FBKF |
| 3. Figuras | `figuras_artigo.py`, `figuras_v12_oficial.py` | Figuras do artigo (Figura 2: `fig04_hiatos_datacao_oficial_v12oficial.pdf`; Figura 3: `fig12_contrafactuais_caminho.pdf`) |
| 4. Calibração de λ | `Brasil_credito_real/calibrar_lambda_pseudo_tempo_real.py` | Calibração em janelas expansivas (Tabela 5) |
| 4. Variantes | `Brasil_credito_real/resumo_decisivo_variantes.py` | Linhas da síntese das variantes (Tabela 8) |
| 4. Monte Carlo | `Brasil_credito_real/checagem_monte_carlo_nominal.py` | Contagens de bandas com 5.000 sorteios (nota da Tabela 8) |
| 4. Limiar e painel misto | `Brasil_credito_real/robustez_limiar_agregacao_nominal.py` | Limiar sazonal de 20% e painel misto (Tabela 8). Chama `paineis_limiar_misto_nominal.py` se os painéis ainda não existirem |
| 4. Hiato americano reduzido | `Brasil_credito_real/hiato_financeiras_eua_reduzido.py` | Hiato com e sem as financeiras nos EUA (Tabela 6) |

Dependências entre as etapas, conferidas no código:
- As rotinas da etapa 2 não leem as saídas umas das outras; só precisam dos painéis da etapa 1.
- A etapa 3 lê saídas da 2 (`posterior_contrafactuais.csv` e `prepandemia_lista_fixa.csv`), e `figuras_v12_oficial.py` lê o cache `dados_figuras.npz` gravado por `figuras_artigo.py`; por isso vem depois dele.
- A etapa 4 lê os painéis nominais da etapa 1 e módulos de `Brasil_credito_real/`; não lê saídas da etapa 2.

A sequência da tabela é a que foi testada.

**Rotinas que se recusam a sobrescrever.** Quatro rotinas param se a saída já existe, porque gravam regras de leitura antes do cálculo: `teste_confirmatorio_pandemia.py` (arquivos `teste1_*`, `teste2_*`, `resumo_testes.txt` e `regras_pre_registradas.txt` em `Plots/Teste_confirmatorio/`), `paineis_limiar_misto_nominal.py` (os painéis `*__limiar20.csv` e `painel_core_11var_misto_sa.csv`), `checagem_monte_carlo_nominal.py` (`Plots/Resumo_decisivo/checagem_monte_carlo_nominal.csv`) e `robustez_limiar_agregacao_nominal.py` (a pasta `Plots/Robustez_09nov_nominal/`). Para refazê-las, rode numa cópia do repositório sem essas saídas, ou apague-as antes. A etapa 4 exige ainda duas coisas que já estão no repositório: o arquivo `Brasil_credito_real/Plots/Artigo_v5/figuras/dados_figuras.npz`, de onde `robustez_limiar_agregacao_nominal.py` lê a série americana do hiato, e a pasta `Brasil_credito_real/Plots/Robustez_05nov/`, que `hiato_financeiras_eua_reduzido.py` não cria. Numa cópia sem as saídas, copie o arquivo e crie a pasta antes de rodar.

**Etapas que não foram repetidas.**
- `build_panel_embi.py`, `build_panel_fbkf.py` e `build_panel_tt.py` baixam séries do Ipeadata, que podem ter sido revistas desde a coleta; os painéis resultantes já estão no repositório.
- A reprodução americana (`TraduçãoPy/RUNME.py` e `run_figure7.py`, Tabela 3 do artigo) leva cerca de 65 minutos.
- A coleta em R (`Code/R/rodar_coleta.sh`).
- Rotinas exploratórias anteriores ao artigo (`run_br_*.py`, `validar_sazonal_oficial*.py`, `testar_hipotese_commodities.py`, `diagnostico_escalas_prior.py`, `run_br_comparacao_ancoras_final.py` e as figuras `figura_contrafactuais*.py`): suas saídas estão em `Brasil/Plots/`, mas elas não fazem parte da sequência acima.

## Onde está cada resultado do artigo

| Item do artigo | Rotina |
|---|---|
| Tabela 1 (variáveis) | `Code/R/` e `build_panel.py` |
| Tabela 3 (validação da implementação) | `TraduçãoPy/RUNME.py` e `TraduçãoPy/run_figure7.py` |
| Figura 2 (hiatos e datação oficial) | `figuras_v12_oficial.py` |
| Tabela 4 (concordância dos estados de ciclo) | `concordancia_br_eua.py` |
| Tabela 5 (critérios para λ) | `verossimilhanca_marginal.py`, `artigo_lambda_ml.py`, `Brasil_credito_real/calibrar_lambda_pseudo_tempo_real.py` |
| Tabela 6 (hiato com e sem financeiras) | `figuras_artigo.py` (Brasil) e `Brasil_credito_real/hiato_financeiras_eua_reduzido.py` (EUA) |
| Tabela 7 (contrafactuais) | `artigo_contrafactuais.py` |
| Figura 3 (contrafactuais com bandas) | `posterior_contrafactuais.py` e `figuras_artigo.py` |
| Tabela 8 (síntese das variantes) | `artigo_prepandemia.py`, `teste_confirmatorio_pandemia.py`, `Brasil_credito_real/resumo_decisivo_variantes.py`, `Brasil_credito_real/checagem_monte_carlo_nominal.py`, `Brasil_credito_real/robustez_limiar_agregacao_nominal.py` |

As regras de leitura dos testes adicionais foram gravadas antes do cálculo, em três lugares: `Brasil/Plots/Teste_confirmatorio/regras_pre_registradas.txt` (21/10), `Brasil_credito_real/REGRAS_PRE_REGISTRADAS_30out.md` (com o resumo SHA-256 ao lado) e o início de `checagem_monte_carlo_nominal.py` e de `robustez_limiar_agregacao_nominal.py` (09/11).

## Dados

- **Séries brasileiras:** coletadas do SGS do Banco Central, do Ipeadata e do IBGE, e congeladas no repositório: `Code/R/*/` (CSVs mensais e trimestrais), os painéis `Brasil/painel_*.csv` e, para as rotinas compartilhadas, `Brasil_credito_real/dados/` e os arquivos `Brasil_credito_real/painel_*.csv`.
- **Dados americanos:** os do material suplementar de Berger, Richter e Wong (2022), até 2020T1 (`TraduçãoPy/BRW_dataset_baseline_variables.xlsx`).
- **Arquivo fora do repositório:** `TraduçãoPy/sign_results.npz` (278 MB), uma saída intermediária regenerada por `TraduçãoPy/GenerateBasicResults.py`. Não é lido pelo pipeline brasileiro.

## Origem do projeto

O TCC 1 analisou séries temporais do emprego americano (PAYEMS, do FRED) com testes de raiz unitária (ADF e KPSS) e modelos ARIMA/SARIMA: `Notebook/API_CSV_FRED.ipynb` e `Data/PAYEMS.csv`. No TCC 2, o foco passou a ser a comparação dos ciclos econômicos e financeiros do Brasil e dos Estados Unidos, com o procedimento de Berger, Richter e Wong. O notebook foi mantido só como registro dessa origem; nada nele é usado pelo código do artigo.

Para abrir o notebook, além de `requirements.txt` são necessários `jupyter`, `ipykernel` e `python-dotenv`. A chave da API do FRED fica num arquivo `.env` na raiz (modelo em `.env.example`), que o `.gitignore` já exclui:

```bash
pip install jupyter ipykernel python-dotenv
python3 -m ipykernel install --user --name=projetoTeste   # registra o ambiente como kernel
jupyter notebook
```
