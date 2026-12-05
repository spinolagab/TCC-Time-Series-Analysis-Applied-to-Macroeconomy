# ==============================================================================
# Coleta de dados brasileiros (rbcb + ipeadatar) -> um CSV por variavel
# Abordagem 1: MEDIA DOS 3 MESES do trimestre
#
# Este script busca as 15 variaveis brasileiras da primeira rodada de coleta
# e converte cada uma para trimestral: series mensais viram a media dos 3
# meses do trimestre (jan/fev/mar, abr/mai/jun, jul/ago/set, out/nov/dez);
# series que ja nascem trimestrais (Contas Nacionais, PNAD Continua
# trimestral) usam o valor do trimestre diretamente, sem agregacao. Cada
# variavel e salva em um CSV proprio (colunas data/valor) dentro da pasta
# "médias trimestrais".
#
# O script irmao "Teste ultimo mes trimestre.r" faz a mesma coleta, mas usa
# o valor do ultimo mes do trimestre em vez da media, salvando na pasta
# "último mes trimestre" - e para isso que os dois scripts existem
# separados: para comparar os dois modelos depois.
#
# Fontes usadas: rbcb (series do Banco Central via SGS) e ipeadatar (Ipeadata,
# que reune series do IBGE, BCB, CNI, B3/BM&FBovespa e outras em um catalogo
# so). Nenhuma das duas exige chave de API.
# ==============================================================================

if (!requireNamespace("rbcb", quietly = TRUE)) install.packages("rbcb")
if (!requireNamespace("ipeadatar", quietly = TRUE)) install.packages("ipeadatar")
if (!requireNamespace("dplyr", quietly = TRUE)) install.packages("dplyr")
if (!requireNamespace("lubridate", quietly = TRUE)) install.packages("lubridate")
if (!requireNamespace("readr", quietly = TRUE)) install.packages("readr")

library(rbcb)
library(ipeadatar)
library(dplyr)
library(lubridate)
library(readr)


# ------------------------------------------------------------------------------
# Funcoes auxiliares
# ------------------------------------------------------------------------------

# Reduz uma data qualquer para o dia 1 do ULTIMO mes do trimestre
# correspondente (mar, jun, set ou dez do ano) - e a data que representa
# cada observacao trimestral no CSV final. Usamos o ultimo mes, e nao o
# primeiro, para ficar consistente com a convencao de "fim de trimestre" e,
# principalmente, com o script irmao "ultimo mes trimestre", onde o valor
# em si ja vem do ultimo mes - a data precisa bater com isso.
ultimo_mes_trimestre <- function(datas) {
  ano <- year(datas)
  mes_trimestre <- quarter(datas) * 3
  make_date(ano, mes_trimestre, 1)
}

# Colapsa uma serie DIARIA para MENSAL usando o ultimo valor disponivel de
# cada mes (ex.: fechamento do ultimo dia util) - usado antes da agregacao
# trimestral em series de mercado (Ibovespa e sua volatilidade).
diaria_para_mensal <- function(df) {
  df %>%
    mutate(mes = floor_date(data, "month")) %>%
    arrange(data) %>%
    group_by(mes) %>%
    summarise(valor = last(valor), .groups = "drop") %>%
    rename(data = mes)
}

# Agregacao trimestral desta versao: media dos 3 meses do trimestre.
# Trimestres com menos de 3 meses disponiveis (ex.: o trimestre mais recente,
# ainda incompleto) sao descartados para nao distorcer a media. A data final
# de cada linha fica marcada com o ultimo mes do trimestre (ver funcao
# ultimo_mes_trimestre acima), mesmo essa sendo a versao "media".
mensal_para_trimestral <- function(df) {
  df %>%
    mutate(trimestre = ultimo_mes_trimestre(data)) %>%
    group_by(trimestre) %>%
    summarise(valor = mean(valor, na.rm = TRUE), n_meses = n(), .groups = "drop") %>%
    filter(n_meses == 3) %>%
    select(data = trimestre, valor)
}

# Series que ja nascem trimestrais (Contas Nacionais Trimestrais, PNAD
# Continua trimestral) so precisam da data normalizada para o ultimo mes do
# trimestre - nao passam pela agregacao acima, porque nao ha o que agregar.
ja_trimestral <- function(df) {
  df %>%
    mutate(data = ultimo_mes_trimestre(data)) %>%
    select(data, valor)
}

# Busca uma serie do Banco Central (SGS) via rbcb, com colunas padronizadas
# data/valor.
buscar_bcb <- function(codigo, data_inicial = "1990-01-01") {
  rbcb::get_series(c(valor = codigo), start_date = data_inicial) %>%
    rename(data = date) %>%
    filter(!is.na(valor))
}

# Busca uma serie do Ipeadata via ipeadatar, filtrando para o nivel nacional
# (Brasil) - varias series do catalogo trazem tambem quebras por estado ou
# regiao junto, entao esse filtro e necessario.
buscar_ipeadata <- function(codigo) {
  ipeadatar::ipeadata(codigo) %>%
    filter(uname == "Brazil", !is.na(value)) %>%
    arrange(date) %>%
    transmute(data = date, valor = value)
}

# --- Indice de nivel do IPCA (para deflacionar M1/M2) -----------------------
# Atencao: o IPCA usado em "resultado$ipca" (SGS 433) e a VARIACAO % mensal,
# nao serve pra deflacionar. Pra isso precisamos de um INDICE DE NIVEL (que
# acumula a inflacao ao longo do tempo) - a serie do ipeadatar abaixo e
# justamente isso (base dezembro/1993 = 100).
ipca_indice_mensal <- buscar_ipeadata("PRECOS12_IPCA12")
ipca_indice_referencia <- ipca_indice_mensal %>%
  filter(data == max(data)) %>%
  pull(valor)

# Deflaciona uma serie NOMINAL mensal pelo IPCA (indice de nivel), trazendo
# os valores para "R$ a precos do mes mais recente do IPCA". Formula:
# valor_real_t = valor_nominal_t * (indice_referencia / indice_t)
deflacionar <- function(df_nominal_mensal) {
  df_nominal_mensal %>%
    inner_join(ipca_indice_mensal %>% rename(ipca = valor), by = "data") %>%
    transmute(data, valor = valor * (ipca_indice_referencia / ipca))
}

# Aplica o tratamento certo (mensal/diaria/trimestral) e devolve o data.frame
# padronizado variavel/data/valor pronto para empilhar com as outras.
processar <- function(nome_variavel, df_bruto, tipo) {
  df <- switch(tipo,
    mensal     = mensal_para_trimestral(df_bruto),
    diaria     = mensal_para_trimestral(diaria_para_mensal(df_bruto)),
    trimestral = ja_trimestral(df_bruto),
    stop("tipo desconhecido: ", tipo)
  )
  df %>% mutate(variavel = nome_variavel) %>% select(variavel, data, valor)
}


# ------------------------------------------------------------------------------
# Coleta das 15 variaveis
# ------------------------------------------------------------------------------
# Nota: PIB, Consumo das familias e Horas trabalhadas ja nascem trimestrais
# (Contas Nacionais Trimestrais e PNAD Continua trimestral do IBGE) - por
# isso ficam IDENTICAS neste CSV e no do script irmao, nao passam por
# nenhuma das duas agregacoes que estamos comparando.

resultado <- list()

resultado$pib <- processar(
  "PIB a precos de mercado",
  buscar_ipeadata("SCN104_PIBPM104"), "trimestral"
)

resultado$consumo <- processar(
  "Despesa de Consumo das Familias",
  buscar_ipeadata("SCN104_CFPPI104"), "trimestral"
)

resultado$ipca <- processar(
  "IPCA",
  buscar_bcb(433), "mensal"
)

resultado$pimpf <- processar(
  "Producao Fisica Industrial (PIM-PF)",
  buscar_ipeadata("PIMPFN12_QIIGNN12"), "mensal"
)

resultado$nuci <- processar(
  "Utilizacao da Capacidade Instalada (CNI)",
  buscar_ipeadata("CNI12_NUCAP12"), "mensal"
)

resultado$desocupacao <- processar(
  "Taxa de Desocupacao (PNAD Continua)",
  buscar_ipeadata("PNADC12_TDESOC12"), "mensal"
)

resultado$horas <- processar(
  "Horas efetivamente trabalhadas (PNAD Continua)",
  buscar_ipeadata("PNADCT_MHETTUF"), "trimestral"
)

resultado$selic <- processar(
  "Taxa Selic efetiva",
  buscar_bcb(4189), "mensal"  # Selic acumulada no mes, anualizada (base 252)
)

resultado$m1 <- processar(
  "M1 real",
  deflacionar(buscar_bcb(27788)), "mensal"
)

resultado$m2 <- processar(
  "M2 real",
  deflacionar(buscar_bcb(27810)), "mensal"
)

resultado$credito <- processar(
  "Credito total ao setor nao financeiro",
  buscar_bcb(20539), "mensal"  # saldo da carteira de credito - total SFN
)

resultado$ibovespa <- processar(
  "Ibovespa",
  buscar_ipeadata("GM366_IBVSP366"), "diaria"
)

resultado$vix_proxy <- processar(
  "Ibovespa - volatilidade (proxy VIX)",
  buscar_ipeadata("GM366_IBVSPV366"), "diaria"
)

# --- Produtividade do trabalho: construida como PIB / horas trabalhadas ---
# Ambas ja estao trimestrais, entao o resultado tambem fica identico entre
# os dois scripts (nao ha agregacao mensal->trimestral envolvida aqui).
produtividade <- inner_join(
  resultado$pib %>% select(data, pib = valor),
  resultado$horas %>% select(data, horas = valor),
  by = "data"
) %>%
  transmute(
    variavel = "Produtividade do trabalho (construida: PIB / horas)",
    data,
    valor = pib / horas
  )
resultado$produtividade <- produtividade

# --- Taxa prefixada de longo prazo da ETTJ: SEM FONTE nesta rodada ---
# Nao encontramos, no catalogo do ipeadatar, nenhuma serie da ANBIMA com
# vertice de 10 anos (so ha LTN pre-fixada de 1, 3, 6 e 12 meses, curtas
# demais). O rbcb tambem nao cobre ANBIMA. Precisa da API oficial da ANBIMA
# (developers.anbima.com.br) ou outra fonte - fica de fora desta primeira
# extracao de proposito, para nao ser esquecida.


# ------------------------------------------------------------------------------
# Exportacao - um CSV por variavel
# ------------------------------------------------------------------------------
# Nome do arquivo de cada variavel (mesma chave usada em `resultado` acima).
# Mantido em ASCII, sem espaco/acento, por seguranca de sistema de arquivos.

nomes_arquivo <- c(
  pib           = "PIB_a_precos_de_mercado",
  consumo       = "Despesa_de_Consumo_das_Familias",
  ipca          = "IPCA",
  pimpf         = "Producao_Fisica_Industrial_PIM-PF",
  nuci          = "Utilizacao_da_Capacidade_Instalada_CNI",
  desocupacao   = "Taxa_de_Desocupacao_PNAD_Continua",
  horas         = "Horas_trabalhadas_PNAD_Continua",
  selic         = "Taxa_Selic_efetiva",
  m1            = "M1_real",
  m2            = "M2_real",
  credito       = "Credito_total_setor_nao_financeiro",
  ibovespa      = "Ibovespa",
  vix_proxy     = "Ibovespa_volatilidade_proxy_VIX",
  produtividade = "Produtividade_do_trabalho"
)

pasta_saida <- "médias trimestrais"
if (!dir.exists(pasta_saida)) dir.create(pasta_saida, recursive = TRUE)

cat("Arquivos salvos em:", normalizePath(pasta_saida), "\n\n")
for (chave in names(resultado)) {
  caminho <- file.path(pasta_saida, paste0(nomes_arquivo[[chave]], ".csv"))
  df <- resultado[[chave]] %>% select(data, valor) %>% arrange(data)
  write_csv(df, caminho)
  cat(sprintf("  %-45s n=%-4d (%s)\n", basename(caminho), nrow(df),
              resultado[[chave]]$variavel[1]))
}
