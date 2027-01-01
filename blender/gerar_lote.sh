#!/bin/bash
# Gera um lote grande em partes de 100 vacas, com 2 processos. Se parar, rodar de novo continua das partes prontas.
# Uso: bash gerar_lote.sh PASTA VACAS SEMENTE [VERSAO] (PASTA a partir de blender/). Outro Blender: BLENDER=/caminho/blender
cd "$(dirname "$0")" || exit 1
saida=$1 vacas=$2 semente=$3 versao=${4:-1}
blender="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.3/blender.exe}"
mkdir -p "$saida"
fila() {
  for ((i = $1 * 100; i < vacas; i += 200)); do
    parte=$(printf "%s/parte_%05d" "$saida" $i)
    [ -f "$parte.json" ] && continue
    n=$((vacas - i < 100 ? vacas - i : 100))
    "$blender" -b -t 3 --factory-startup --disable-autoexec --python-exit-code 1 --python gerar_sinteticas.py -- \
      --saida "$saida" --vacas $n --inicio $i --semente "$semente" --versao "$versao" --parte --conferir 1 > "$parte.log" 2>&1 \
      || echo "FALHOU parte $i, ver $parte.log"
  done
}
fila 0 & fila 1 & wait
feitas=$(ls "$saida"/parte_*.json 2>/dev/null | wc -l)
echo "partes prontas: $feitas de $(((vacas + 99) / 100))"
[ "$feitas" -eq $(((vacas + 99) / 100)) ]
