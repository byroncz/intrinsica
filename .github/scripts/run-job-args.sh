#!/usr/bin/env bash
# Imprime el valor de --args que run-job.yml pasa a `gcloud run jobs execute`:
# las opciones separadas por comas, cada una como una sola pieza --opción=valor.
# gcloud rechaza un --args con un valor repetido en la lista (ITSC-232:
# to == from; ITSC-280: series_start == from), y así dos meses iguales no chocan.
#
# Uso: run-job-args.sh <job> [from] [to] [force] [series_start] [script] [args] [family] [cost]
#   job:   <capa>-<modo>; el modo (--mode) es lo que sigue al primer guion
#   force: "true" agrega --force; cualquier otro valor, nada
#   script, args: solo ops-script (ITSC-298); los demás jobs los ignoran
#   viz-tiles (ITSC-307) y viz-render (ITSC-310) rechazan series_start, script y
#   args; to igual a from se omite
#   family (ITSC-394, ITSC-400, ITSC-413): solo l3-backfill, l3-monthly y l3-backfill-spectrum;
#   agrega --family=<f> (summaries, path, fit, spectrum o breakeven). El workflow la pasa siempre, con summaries por defecto, así
#   que en los demás jobs vacío y summaries son "sin familia" y cualquier otro valor se
#   rechaza con 2. l3-backfill-spectrum (ITSC-413) es el backfill de la familia F en un job de
#   32 GiB (ITSC-418, antes 8 GiB): su modo en la CLI es backfill y su familia, spectrum; family solo puede ser
#   summaries (el valor por defecto), vacío o spectrum
#   cost (ITSC-444): solo con family = breakeven (la familia L2e, en l3-backfill y l3-monthly),
#   donde es obligatorio: el costo de operar como fracción del precio de confirmación, 0 < c < 1
#   y a lo más 8 decimales (0.00200200). Agrega --cost=<c>. Con cualquier otra familia se
#   rechaza con 2, y breakeven sin cost también: la CLI sale con 2 en ambos casos y aquí se
#   corta antes de gastar una ejecución. l3-backfill-spectrum no admite breakeven
#
# --to se omite si es igual a from, salvo en l2-backfill (ITSC-292) y
# l3-backfill (ITSC-334). En L1 la CLI asume to = from cuando falta, y la de
# l2-monthly rechaza --to. En l2-backfill, desde 0.6.0 (ITSC-285), to ausente
# significa "hasta el último mes con consolidated.parquet en L1": omitirlo
# convertiría un mes en un rango abierto.
# l3-backfill tiene la misma semántica (la CLI de L3 toma el último mes con
# consolidated.parquet en L1). La de l3-monthly rechaza --to y --force con código
# 2: run-job-tasks.sh ya rechaza un to distinto de from, y aquí se corta force
# antes de gastar una ejecución.
set -euo pipefail

[[ $# -ge 1 && $# -le 9 ]] || {
  echo "uso: run-job-args.sh <job> [from] [to] [force] [series_start] [script] [args] [family] [cost]" >&2
  exit 2
}
job=$1
from=${2:-}
to=${3:-}
force=${4:-}
series_start=${5:-}
script=${6:-}
script_args=${7:-}
family=${8:-}
cost=${9:-}

# l3-backfill-spectrum (ITSC-413) es el modo backfill de la CLI con la familia fija: el job existe
# solo para tener 32 GiB, y --args reemplaza los argumentos del contenedor, así que aquí se
# arman los mismos de l3-backfill con --family=spectrum. Una familia que no sea la suya se
# rechaza: pedir path en el job de F escondería un error de quien lanza.
if [[ "$job" == l3-backfill-spectrum ]]; then
  case "$family" in
    "" | summaries | spectrum) ;;
    *)
      echo "run-job-args: l3-backfill-spectrum corre la familia spectrum: family '$family' no aplica" >&2
      exit 2
      ;;
  esac
  job=l3-backfill
  family=spectrum
fi

# La familia (ITSC-394) es de L3: la CLI de los demás jobs no define --family y argparse
# saldría con 2 dentro de Cloud Run. `summaries` es el valor por defecto del workflow y no
# cuenta como pedir una familia; en L3 solo existen summaries, path, fit, spectrum y breakeven.
if [[ "$job" == l3-backfill || "$job" == l3-monthly ]]; then
  case "$family" in
    "" | summaries | path | fit | spectrum | breakeven) ;;
    *)
      echo "run-job-args: family '$family' no existe: summaries, path, fit, spectrum o breakeven" >&2
      exit 2
      ;;
  esac
elif [[ -n "$family" && "$family" != summaries ]]; then
  echo "run-job-args: family solo aplica a l3-backfill, l3-monthly y l3-backfill-spectrum, no a $job" >&2
  exit 2
fi

# El costo (ITSC-444) es de la familia breakeven y de ninguna otra: la CLI lo exige con ella y lo
# rechaza con las demás, con código 2 en ambos casos. Va con el formato de la CLI (0 < c < 1, hasta
# 8 decimales), que además no lleva comas ni espacios que partan la lista de gcloud.
if [[ "$family" == breakeven ]]; then
  if [[ -z "$cost" ]]; then
    echo "run-job-args: la familia breakeven exige cost (0 < c < 1, hasta 8 decimales, por ejemplo 0.00200200)" >&2
    exit 2
  fi
  if [[ ! "$cost" =~ ^0\.[0-9]{1,8}$ || "$cost" =~ ^0\.0+$ ]]; then
    echo "run-job-args: cost '$cost' no es un decimal con 0 < c < 1 y a lo más 8 decimales (0.00200200)" >&2
    exit 2
  fi
elif [[ -n "$cost" ]]; then
  echo "run-job-args: cost solo aplica a la familia breakeven, no a '${family:-summaries}'" >&2
  exit 2
fi

# ops-script (ITSC-298): el texto libre de args puede llevar comas y valores
# repetidos (--a 5 --b 5), que el formato de lista de gcloud no tolera. Va como
# una sola pieza, con ;; de separador en vez de la coma (gcloud topic escaping),
# y el entrypoint la parte como un shell (--script-args). Sin --mode: el job no
# tiene modos.
if [[ "$job" == ops-script ]]; then
  for value in "$script" "$script_args"; do
    [[ "$value" != *';;'* ]] || {
      echo "run-job-args: ';;' no se admite en script ni en args" >&2
      exit 2
    }
  done
  out="^;;^--script=${script}"
  if [[ -n "$script_args" ]]; then
    out="${out};;--script-args=${script_args}"
  fi
  echo "$out"
  exit 0
fi

# viz-tiles (ITSC-307) y viz-render (ITSC-310): meses YYYY-MM y force, nada
# más. La CLI no define --series-start y no tiene script: argparse saldría con 2
# dentro de Cloud Run y gastaría una ejecución.
if [[ ( "$job" == viz-tiles || "$job" == viz-render ) && ( -n "$series_start" || -n "$script" || -n "$script_args" ) ]]; then
  echo "run-job-args: $job no usa series_start, script ni args" >&2
  exit 2
fi

# l3-monthly procesa un mes y no reprocesa (TRD-L3 §8.3): la CLI exige código 2.
if [[ "$job" == l3-monthly && "$force" == "true" ]]; then
  echo "run-job-args: l3-monthly no admite force" >&2
  exit 2
fi

args="--mode,${job#*-}"
if [[ -n "$from" ]]; then
  args="${args},--from=${from}"
fi
if [[ -n "$to" && ( "$to" != "$from" || "$job" == l2-backfill || "$job" == l3-backfill ) ]]; then
  args="${args},--to=${to}"
fi
if [[ "$force" == "true" ]]; then
  args="${args},--force"
fi
if [[ -n "$series_start" ]]; then
  args="${args},--series-start=${series_start}"
fi
if [[ -n "$family" && ( "$job" == l3-backfill || "$job" == l3-monthly ) ]]; then
  args="${args},--family=${family}"
fi
if [[ -n "$cost" ]]; then
  args="${args},--cost=${cost}"
fi
echo "$args"
