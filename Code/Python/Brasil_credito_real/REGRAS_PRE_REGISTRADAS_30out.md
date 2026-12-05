# Rodada de 30/10/2026 — regras fixadas antes de rodar

Gravado em 30/10/2026, 00h10, antes de construir os painéis corrigidos e de rodar qualquer estimação desta rodada.
Motivo: parecer de 29/10 (`TCC/Parecer_cientifico_TCC_2026-10-29.md`), conferido no código:
(a) o crédito entra nominal (SGS 20539 sem deflação);
(b) a calibração "sem vazamento" usa o trimestre-alvo no pré-processamento do treino;
(c) a previsão da calibração não retira médias.
O usuário pediu, em 30/10, as correções e os testes necessários para sustentar a conclusão.

Nada em `Code/Python/Brasil/` nem em `Plots/` é alterado. A rodada corrigida vive em `Code/Python/Brasil_credito_real/`, com saídas em `Code/Python/Brasil_credito_real/Plots/`.

## R1. Especificação principal corrigida (decidida por critério conceitual, antes dos resultados)

- **Crédito real:** SGS 20539 mensal × (IPCA de referência / IPCA do mês). O índice é PRECOS12_IPCA12, o mesmo deflator de M1 e M2. Depois da deflação, a série é agregada ao trimestre pela mesma conversão (média ou último mês).
- **IPCA:** passa a entrar como 100·Δlog do índice PRECOS12_IPCA12 trimestralizado (média dos três meses ou último mês), com código 1. Até agora entrava a média ou o último valor da variação mensal (SGS 433), com código 0. É o tratamento do BRW para o CPI.
- **Resto igual:** séries, ordem, STL (regra do limiar R² ≥ 0,15 na união das conversões), quebras de média, amostra 2003T1–2025T4, painel de 12 variáveis com EMBI+ até 2024T2.
- **Principal independentemente do resultado:** este painel passa a ser a especificação principal qualquer que seja o resultado. A versão nominal fica como registro do que foi publicado até a v13 e é comparada lado a lado.
- **Nenhuma promoção por resultado:** nenhuma das variantes abaixo (BIS, só crédito real) vira principal por produzir resultado mais favorável.

## R2. λ

A regra de 21/10 é mantida. Ela é aplicada à verossimilhança marginal do painel principal corrigido, nas duas conversões:
- se o ótimo ficar entre 0,03 e 0,15 nas duas conversões, mantém-se λ = 0,05;
- caso contrário, reportam-se 0,05 e o ótimo, lado a lado.

## R3. Calibração por previsão corrigida (pseudo-tempo real)

**Procedimento:**
- Para cada trimestre-alvo t em 2015T1–2019T4 (20 alvos), todo o pré-processamento do treino usa só dados até t−1: STL, transformações, detecção e datas das quebras, médias e escalas do prior.
- O treino é retirado da média com a média do próprio treino. Para séries com quebra, vale a média do último regime, que já é zero após o ajuste.
- **Valor-alvo:** o crescimento dessazonalizado do PIB em t, com STL calculado com dados até t. Ele é expresso na mesma escala do treino: menos a média do último regime estimada até t−1.
- **Previsão:** um passo à frente com os coeficientes do treino, a partir das defasagens do treino.

**Critério:** variância do erro de previsão do PIB (critério dos autores) e RMSE, na grade [0,01; 0,02; 0,03; 0,05; 0,075; 0,1; 0,15; 0,2; 0,3; 0,5; 0,75; 1,0]. Combinações: painéis de 11 e 13 variáveis, nas duas conversões. O procedimento roda no painel corrigido e no nominal anterior, para separar o efeito do protocolo do efeito dos dados.

**Leitura**, sobre o painel de 11 variáveis corrigido e a variância:
- mínimo ≥ 0,15 nas duas conversões: corrobora λ acima de 0,05;
- mínimo ≤ 0,075 nas duas: favorece 0,05;
- caso contrário: inconclusivo.

**Consequência:** a escolha de λ continua sendo a de R2. A calibração é evidência auxiliar e, no texto, deixa de ser chamada "sem vazamento" sem qualificação.

## R4. Leitura da conclusão principal (critérios de 21/10)

- **Direção:** estimativa pontual positiva em 2003T1–2005T4 e negativa em 2008T2–2009T1.
- **Precisão:** banda de 68% (quantis 16 e 84, 1.000 sorteios do amostrador dos autores) que exclui zero.
- **Magnitude:** razão em relação à reprodução americana.
- **Redação:** a conclusão do texto passa a ser a que as contagens do painel corrigido sustentarem. Se elas mudarem, a manchete muda nos dois sentidos.
- **Testes 1 e 2:** são refeitos no painel corrigido com as mesmas regras de 21/10 (`Plots/Teste_confirmatorio/regras_pre_registradas.txt`). No Teste 2, as duas datas de quebra do crédito comparadas passam a ser:
  - a da amostra completa;
  - a redetectada até 2019T4 no painel corrigido.

  Se coincidirem, reporta-se que a data deixou de ser ambígua e mostra-se o perfil do sup-F.

## R5. Variantes de atribuição e de cobertura (só o resumo decisivo)

O resumo decisivo, para cada variante, cobre:
- direção e bandas na amostra completa, com λ = 0,05 e com o ótimo da verossimilhança marginal da própria variante;
- o mesmo até 2019T4, com quebras da amostra completa e com quebras redetectadas.

Variantes:
- (a) nominal anterior: números já existentes, recalculados só se necessário;
- (b) só crédito real, com o IPCA como antes: separa o efeito de cada correção;
- (c) crédito do BIS (Q.BR.P.A.M.XDC.A: crédito ao setor privado não financeiro de todos os setores, valor de mercado, ajustado para quebras), deflacionado pelo IPCA do último mês do trimestre. É um estoque de fim de trimestre, igual nas duas conversões; o IPCA segue R1.

Se as contagens de bandas de (c) diferirem das do principal em mais de uma num bloco de quatro (método × janela, por conversão e λ), a cobertura entra como limitação com os números.

## R6. Controle americano com o desenho brasileiro

**Especificações**, com dados do BRW (1973T1–2020T1):
- U0: 23 variáveis, EBP como âncora, 1973–2020;
- U1: 23 variáveis, EBP, 2003T1–2020T1;
- U2: 12 variáveis (as 11 análogas às brasileiras mais o EBP, na posição equivalente à do EMBI+), EBP, 1973–2020;
- U3: 11 análogas (PIB, consumo, CPI, produção industrial, utilização da capacidade, Fed Funds, M1, M2, crédito, S&P 500, VIX), crédito como âncora, 1973–2020;
- U4: igual a U3, em 2003T1–2020T1. É o mais próximo do desenho brasileiro.

**Pré-processamento:** o dos autores em cada amostra (teste t e sup-F por série, mais a quebra fixa do crédito em 2008).

**Estimação:** Cholesky e penalidade, com λ = 0,05 e com o ótimo da verossimilhança marginal de cada especificação; 1.000 sorteios do amostrador dos autores; janelas 2003T1–2005T4 e 2008T2–2009T1.

**Leitura de U4:**
- direção americana nas duas janelas por Cholesky e pelo menos 3 de 4 bandas (método × janela) excluindo zero em algum λ: o desenho brasileiro recupera o resultado nos EUA, e a imprecisão brasileira não se explica só pelo desenho;
- no máximo 1 de 4 nos dois λ: o desenho também produz imprecisão nos EUA, e a diferença entre os países não pode ser atribuída à economia;
- caso contrário: parcial.

**Também reportar:**
- as passagens U0→U1 (amostra), U0→U2 (painel), U2→U3 (âncora) e U3→U4 (amostra), de forma descritiva;
- a correlação entre o hiato brasileiro principal e o de U4 em 2003T1–2020T1.

## R7. Amostrador

O amostrador dos autores continua sendo o principal, por comparabilidade com os EUA. Como checagem, roda-se o amostrador conjugado (Σ ~ IW; B | Σ ~ MN(B_moda, (X*'X*)⁻¹, Σ)) na especificação principal, nos dois λ, na amostra completa e até 2019T4.
- Se as contagens de bandas diferirem em no máximo uma por bloco de oito (método × janela × conversão), a aproximação é declarada imaterial.
- Caso contrário, reportam-se as duas, e o texto usa a leitura mais conservadora.

## R8. Rotações uniformes

Na moda, a restrição de sinal é rodada com rotações uniformes: QR de G gaussiana, com a diagonal de R normalizada positiva. A comparação é com QR de GG′, como no código original, em dois casos:
- Brasil: EMBI+, 12 variáveis, duas conversões, λ = 0,05 e ótimo;
- EUA: baseline.

Saídas: média e quantis 16 e 84 entre rotações nas duas janelas.
- Se direção e exclusão de zero não mudarem em nenhum caso, o texto diz que a construção não altera esses resultados.
- Caso contrário, reporta as diferenças.
- Em qualquer caso, a frase "afeta igualmente os dois países" sai.

## R9. Incerteza posterior da restrição de sinal no Brasil

Procedimento dos autores (`generate_posterior_IRF_shares`, ramo sinal + narrativa, com a reponderação e a rotação do código original), adaptado ao painel brasileiro:
- EMBI+, 12 variáveis, janela narrativa 2008T3–2008T4;
- sem a restrição de investimento;
- duas conversões, λ = 0,05 e ótimo;
- 1.000 sorteios.

As bandas de 68% passam a ser reportadas no lugar da dispersão entre rotações. Se a restrição narrativa não encontrar sorteios dentro do limite de tentativas, isso é reportado.

## R10. Diagnósticos do BVAR, na especificação principal

- maior módulo dos autovalores da companheira, na moda;
- Ljung–Box com 4 e 8 defasagens nos resíduos de cada equação; reporta-se quantas rejeitam a 5%;
- verossimilhança marginal com p de 1 a 6 (λ ótimo para cada p).

Se o máximo não for p = 4, roda-se o resumo decisivo com esse p como sensibilidade. O p principal continua 4, como nos autores.
