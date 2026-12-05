#!/usr/bin/env bash
# ==============================================================================
# Roda os dois scripts de coleta de dados brasileiros (rbcb + ipeadatar) em
# sequencia, cada um gerando um CSV por variavel:
#   1. "Teste média 3 meses.r"        -> pasta "médias trimestrais"
#   2. "Teste ultimo mes trimestre.r" -> pasta "último mes trimestre"
#
# Uso:
#   ./rodar_coleta.sh
# (funciona de qualquer diretorio - o script se localiza sozinho)
# ==============================================================================

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v Rscript >/dev/null 2>&1; then
    echo "Erro: Rscript nao encontrado no PATH. Verifique se o R esta instalado." >&2
    exit 1
fi

falhou=0

echo "=================================================================="
echo "1/2 - Rodando: Teste média 3 meses.r"
echo "=================================================================="
if Rscript "Teste média 3 meses.r"; then
    echo "OK: media 3 meses concluido."
else
    echo "FALHOU: media 3 meses." >&2
    falhou=1
fi

echo
echo "=================================================================="
echo "2/2 - Rodando: Teste ultimo mes trimestre.r"
echo "=================================================================="
if Rscript "Teste ultimo mes trimestre.r"; then
    echo "OK: ultimo mes concluido."
else
    echo "FALHOU: ultimo mes trimestre." >&2
    falhou=1
fi

echo
if [ "$falhou" -eq 0 ]; then
    echo "Os dois scripts rodaram com sucesso. CSVs em \"médias trimestrais/\" e \"último mes trimestre/\"."
else
    echo "Pelo menos um script falhou - veja as mensagens acima." >&2
fi

exit "$falhou"
