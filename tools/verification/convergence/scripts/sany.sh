#!/bin/bash
# Parses modules of proof/ with SANY, which reports syntax and level errors in seconds where
# tlapm's front end takes minutes; run it on a module before proving it.
#   sany.sh MODULE...
# SANY resolves EXTENDS in one directory, so model/, properties/ and proof/ are copied into a
# temporary one first.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
source "$here/../scripts/env.sh"
T=$(resolve_tla_tools)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$here"/model/*.tla "$here"/properties/*.tla "$here"/proof/*.tla "$work"/
cd "$work"
status=0
for module in "$@"; do
    out=$("$T/jdk-21.0.13+9/bin/java" -DTLA-Library="$T/tlaps/lib/tlapm/stdlib" -cp "$T/tla2tools.jar" \
        tla2sany.SANY "$module.tla" 2>&1)
    if grep -q "^\*\*\* Errors\|Fatal errors\|Could not parse" <<< "$out"; then
        echo "$module: errors"
        grep -v "^Parsing\|^Semantic\|^Linting\|^$\|SANY2\|^Processing" <<< "$out"
        status=1
    else
        echo "$module: parsed"
    fi
done
exit $status
