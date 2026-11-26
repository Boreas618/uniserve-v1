#!/bin/bash
# Parses TLA+ modules of the models with SANY (`tla_parse` of env.sh) and prints each module's
# verdict; exits non-zero when a module does not parse. With no argument it parses every module of
# every model folder, the folders at once; with MODEL alone, every module of that folder; with
# MODULEs, those modules of MODEL.
#   sany.sh [MODEL [MODULE...]]
set -u
source "$(dirname "$0")/env.sh"
verification=$(cd "$(dirname "$0")/.." && pwd)

if (($#)); then
    model=$1
    shift
    tla_parse "$verification/$model" "$@"
    exit
fi

# Each folder's verdicts go to a file of their own, printed once every folder is parsed.
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
pids=()
models=()
for dir in "$verification"/*/; do
    [[ -d $dir/model ]] || continue
    model=$(basename "$dir")
    models+=("$model")
    tla_parse "${dir%/}" > "$out/$model" 2>&1 &
    pids+=($!)
done

status=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || status=1
    sed "s|^|${models[$i]}/|" "$out/${models[$i]}"
done
exit $status
