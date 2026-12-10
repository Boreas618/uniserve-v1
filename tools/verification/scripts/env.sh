#!/bin/bash
# The tools and runners every model of `tools/verification/` shares, sourced by its scripts.
#
# Resolves Verus, the TLA+ tools (TLC's `tla2tools.jar`, TLAPS and Apalache) and the `java` that
# runs them from environment variables, `PATH`, or a tools directory beside the repository
# (`${HLSE_TOOLS_DIR:-$(dirname "$REPO_ROOT")/tools}`), and runs Verus (`verus_check`), TLAPS
# (`tlaps_prove`) and TLC (`tlc_run`, `tlc_expect`) the same way for every model.

REPO_ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
VERIFICATION_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -d "${CARGO_HOME:-$HOME/.cargo}/bin" ]]; then
    case ":$PATH:" in
        *":${CARGO_HOME:-$HOME/.cargo}/bin:"*) ;;
        *) export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH" ;;
    esac
fi

# Host logical CPU count (minimum 1).
host_cpus() {
    nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1
}

# Host available memory in MiB from /proc/meminfo (minimum 1024 MiB fallback).
host_mem_avail_mb() {
    local kb
    kb=$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo 2>/dev/null || true)
    if [[ $kb =~ ^[0-9]+$ ]] && (( kb >= 1048576 )); then
        echo $(( kb / 1024 ))
    else
        echo 1024
    fi
}

# Default worker/thread count derived from host logical CPUs (half, at least 1).
default_workers() {
    local cpus
    cpus=$(host_cpus)
    echo $(( cpus > 1 ? cpus / 2 : 1 ))
}

# Default JVM heap derived from half of host available memory (divided by optional divisor).
default_heap() {
    local divisor=${1:-1} avail_mb heap_mb
    (( divisor < 1 )) && divisor=1
    avail_mb=$(host_mem_avail_mb)
    heap_mb=$(( avail_mb / 2 / divisor ))
    (( heap_mb < 512 )) && heap_mb=512
    echo "${heap_mb}m"
}

# Default per-Z3-process memory cap in MiB: half of host available memory divided by TLAPS threads.
default_z3_memory_mb() {
    local threads avail_mb per_mb
    threads=${TLAPS_THREADS:-$(default_workers)}
    (( threads < 1 )) && threads=1
    avail_mb=$(host_mem_avail_mb)
    per_mb=$(( avail_mb / 2 / threads ))
    (( per_mb < 512 )) && per_mb=512
    echo "$per_mb"
}

resolve_verus() {
    if [[ -n "${VERUS:-}" ]]; then
        printf '%s\n' "$VERUS"
        return 0
    fi
    if command -v verus >/dev/null 2>&1; then
        command -v verus
        return 0
    fi
    if [[ -n "${VERUS_HOME:-}" && -x "$VERUS_HOME/verus" ]]; then
        printf '%s\n' "$VERUS_HOME/verus"
        return 0
    fi
    local arch verus_arch tools_base candidate
    arch=$(uname -m)
    case "$arch" in
        aarch64|arm64) verus_arch=arm64 ;;
        x86_64|amd64)  verus_arch=x86 ;;
        *)             verus_arch="$arch" ;;
    esac
    tools_base="${HLSE_TOOLS_DIR:-$(dirname "$REPO_ROOT")/tools}"
    candidate="$tools_base/verus/verus-${verus_arch}-linux/verus"
    if [[ -x "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return 0
    fi
    echo "FAIL: verus not found on PATH; set VERUS=/path/to/verus or VERUS_HOME" >&2
    return 1
}

resolve_tla_tools() {
    if [[ -n "${TLA_TOOLS:-}" ]]; then
        printf '%s\n' "$TLA_TOOLS"
        return 0
    fi
    local tools_base candidate
    tools_base="${HLSE_TOOLS_DIR:-$(dirname "$REPO_ROOT")/tools}"
    candidate="$tools_base/tla"
    if [[ -d "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return 0
    fi
    if command -v tlapm >/dev/null 2>&1; then
        dirname "$(dirname "$(command -v tlapm)")"
        return 0
    fi
    printf '%s\n' "$candidate"
}

# Prints the `java` that runs TLC, TLAPS's parser and Apalache: `$JAVA`; else the newest JDK of the
# TLA+ tools directory (`jdk-*`); else `$JAVA_HOME/bin/java`; else `java` on `PATH`.
resolve_java() {
    if [[ -n "${JAVA:-}" ]]; then
        printf '%s\n' "$JAVA"
        return 0
    fi
    local candidate
    candidate=$(printf '%s\n' "$(resolve_tla_tools)"/jdk-*/bin/java | sort -V | tail -n 1)
    if [[ -x "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return 0
    fi
    if [[ -n "${JAVA_HOME:-}" && -x "$JAVA_HOME/bin/java" ]]; then
        printf '%s\n' "$JAVA_HOME/bin/java"
        return 0
    fi
    if command -v java >/dev/null 2>&1; then
        command -v java
        return 0
    fi
    echo "FAIL: java not found; set JAVA=/path/to/java or JAVA_HOME" >&2
    return 1
}

# Checks a Verus log for evidence that the proof ran and held: its last results line,
# `verification results:: <n> verified, 0 errors`, with at least one function verified. A log
# without that line (Verus did not finish, or a filter selected nothing) or with any error fails.
# Prints the line on success.
#   verus_verified LOG
verus_verified() {
    local log=$1 results
    # A log without the line (grep finding nothing, or no log) is the failure reported below.
    results=$(grep -E '^verification results:: [0-9]+ verified, [0-9]+ errors' "$log" | tail -n 1) || true
    if [[ ! $results =~ ^verification\ results::\ ([0-9]+)\ verified,\ ([0-9]+)\ errors ]]; then
        echo "FAIL: $log holds no Verus results line" >&2
        return 1
    fi
    if ((BASH_REMATCH[2] != 0 || BASH_REMATCH[1] == 0)); then
        echo "FAIL: Verus reports $results" >&2
        return 1
    fi
    printf '%s\n' "$results"
}

# Stops the solver processes TLAPS left behind for MODULE, but only those whose working directory
# lies under DIR: provers of the same module name in another worktree or proof directory belong to
# another run and are left alone.
#   reap_provers MODULE DIR
reap_provers() {
    local module=$1 dir=$2 pid cwd
    for pid in $(pgrep -f "[t]lacache/$module.tlaps/" || true); do
        cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null) || continue
        case "$cwd/" in
            "$dir"/*) kill "$pid" 2>/dev/null || true ;;
        esac
    done
}

# Verifies the crate `core/src/lib.rs` in place with Verus, writing Verus's output to LOG, and
# checks the log (`verus_verified`). VERUS_THREADS sets Verus's threads (default: half of host
# CPUs); ARGUMENTs go to Verus as given, `--verify-only-module MODULE` limiting the proof to that
# module of the crate.
#   verus_check LOG [ARGUMENT...]
verus_check() {
    local log=$1 verus threads status=0
    shift
    verus=$(resolve_verus) || return 1
    threads=${VERUS_THREADS:-$(default_workers)}
    mkdir -p "$(dirname "$log")"
    "$verus" \
        --edition=2024 \
        --crate-type=lib \
        --triggers-mode silent \
        --num-threads "$threads" \
        "$REPO_ROOT/core/src/lib.rs" \
        "$@" 2>&1 | tee "$log" || status=$?
    if ((status != 0)); then
        echo "FAIL: Verus exited with status $status; log $log" >&2
        return 1
    fi
    verus_verified "$log"
}

# Parses each MODULE of the model folder DIR with SANY, the TLA+ tools' standard front end, and
# prints `MODULE: parsed`, or `MODULE: errors` followed by SANY's messages; fails when a module
# does not parse. MODULEs default to every module of DIR/model, DIR/properties, DIR/proof and
# DIR/configs. A module's EXTENDS and INSTANCEs resolve, after its own folder, in DIR/configs,
# DIR/model, DIR/properties, DIR/proof, TLAPS's standard modules and Apalache's (which its jar
# holds), so a module parses exactly as TLC and TLAPS read it. Besides SANY's errors, a symbol
# that two extended or instantiated modules declare differently (warnings 4800 and 4801) fails
# the module: which of the two a reference or a proof's citation then means is ambiguous.
# tlapm accepts modules SANY rejects, so a module is proved only once it parses here.
#   tla_parse DIR [MODULE...]
tla_parse() {
    local dir=$1 tools java classpath library module file out status=0
    local modules=()
    shift
    tools=$(resolve_tla_tools) || return 1
    java=$(resolve_java) || return 1
    classpath=$tools/tla2tools.jar
    # Apalache's modules come after the standard ones of tla2tools.jar, which therefore keep theirs.
    [[ -f $tools/apalache/lib/apalache.jar ]] && classpath+=:$tools/apalache/lib/apalache.jar
    library="$dir/configs:$dir/model:$dir/properties:$dir/proof:$tools/tlaps/lib/tlapm/stdlib"

    if (($#)); then
        modules=("$@")
    else
        for file in "$dir"/{model,properties,proof,configs}/*.tla; do
            [[ -f $file ]] && modules+=("$(basename "$file" .tla)")
        done
    fi

    for module in "${modules[@]}"; do
        file=
        for folder in configs model properties proof; do
            [[ -f $dir/$folder/$module.tla ]] && file=$dir/$folder/$module.tla
        done
        if [[ -z $file ]]; then
            echo "$module: errors"
            echo "no $module.tla in $dir/{model,properties,proof,configs}"
            status=1
            continue
        fi
        # SANY prints a line per module it reads; its messages follow those lines.
        if out=$(cd "$(dirname "$file")" && "$java" -DTLA-Library="$library" -cp "$classpath" \
            tla2sany.SANY -error-codes -messagesAsErrors 4800,4801 "$module.tla" 2>&1); then
            echo "$module: parsed"
        else
            echo "$module: errors"
            grep -vE '^(Parsing file|Semantic processing|Linting of module|\*\*\*\*\*\* SANY2)|^$' <<<"$out"
            status=1
        fi
    done
    return $status
}

# Proves each MODULE of the model folder DIR with TLAPS and prints each one's verdict line; fails
# when a module fails. A module is first parsed by SANY (`tla_parse`); one that does not parse
# fails without being proved. A module runs in DIR/proof, which keeps the fingerprints of proved
# obligations (`.tlacache`), with DIR/model and DIR/properties on its include path, and writes its
# log to DIR/proof/MODULE.log. Each obligation's z3 runs through `z3-capped.sh` beside this file,
# so TLAPS_THREADS times Z3_MEMORY_MB bounds the memory a module takes, and the solvers a module
# leaves when its tlapm ends are stopped. TLAPS_THREADS (default: half of host CPUs) and
# TLAPS_STRETCH (default 6) set tlapm's threads and the factor of its timeouts, TLAPS_METHOD its
# proof method; OPTIONs go to tlapm as given.
#   tlaps_prove DIR [OPTION...] -- MODULE...
tlaps_prove() {
    local dir=$1 options=() tools java threads module parsed rc status=0
    shift
    while (($#)) && [[ $1 != -- ]]; do
        options+=("$1")
        shift
    done
    shift
    tools=$(resolve_tla_tools) || return 1
    java=$(resolve_java) || return 1
    threads=${TLAPS_THREADS:-$(default_workers)}

    for module in "$@"; do
        if ! parsed=$(tla_parse "$dir" "$module"); then
            printf '%s\n' "$parsed"
            status=1
            continue
        fi
        # A solver stopped at its memory cap leaves no core file.
        (
            ulimit -c 0
            cd "$dir/proof" || exit 1
            TLAPS_THREADS="$threads" PATH="$tools/tlaps/bin:$(dirname "$java"):$PATH" tlapm -I ../model -I ../properties \
                --threads "$threads" --stretch "${TLAPS_STRETCH:-6}" \
                ${TLAPS_METHOD:+--method "$TLAPS_METHOD"} "${options[@]}" \
                --solver "$VERIFICATION_SCRIPTS/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1
        )
        rc=$?
        reap_provers "$module" "$dir"
        ((rc == 0)) || status=1
        echo "$module: $(grep -E 'obligations (proved|failed)' "$dir/proof/$module.log" | tail -1)"
    done
    return $status
}

# Runs TLC on one configuration of the model folder DIR and prints its verdict: the violated
# property with the actions of the shortest behaviour, or the states of a complete search; returns
# TLC's status.
#   tlc_run DIR MODULE [CONFIG] [-- TLC_ARGUMENT...]
# MODULE is the specification, `MODULE.tla` of the configurations or of DIR/model, and CONFIG
# (default MODULE) the configuration, `CONFIG.cfg` of the configurations: DIR/configs, or
# $TLC_CONFIGS (the configurations a trace check writes). TLC's library is the configurations,
# DIR/model, DIR/properties, DIR/proof and TLAPS's standard modules. These variants of the
# configuration are written to $TLC_LOGS and run instead:
# - HAZARDS=Name[,Name...] switches those hazards on (`Hazards = {}` of the configuration);
# - RULES=Def replaces the configuration's rules by that definition (`Rules <- AllRules`): the
#   mutation that leaves a rule out;
# - ONLY="Name..." checks those names alone: the configuration's invariants become TypeOK and the
#   names it does not state among its properties, and its properties the names it does (a hazard
#   that makes another property fail first, such as one switched on only to reach the step under
#   test, does not hide the property it is checked against);
# - LIVE=1 checks the configuration under `FairSpec` with no symmetry (TLC may miss a violation of
#   a temporal property under symmetry), adding the model's TLC_LIVE_PROPERTIES to its
#   properties, defined in the model's TLC_LIVE_MODULE when it names one; the liveness check runs
#   once the states are found.
# The full output is kept in $TLC_LOGS (default: artifacts/verification/<model folder> of the
# repository) and TLC's states in $TLC_STATES (default $TLC_LOGS), removed when the run ends: a
# liveness check reads its behaviour graph at random, so its states belong on a local disk, not on
# a network file system. TLC_WORKERS and TLC_HEAP override the host-derived defaults (half of
# logical CPUs and half of available host memory).
tlc_run() {
    local dir=$1 module=$2 config tools java configs logs states spec cfg name log status
    local heap workers live=()
    shift 2
    config=$module
    if (($#)) && [[ $1 != -* ]]; then
        config=$1
        shift
    fi
    if (($#)) && [[ $1 == -- ]]; then
        shift
    fi
    tools=$(resolve_tla_tools) || return 1
    java=$(resolve_java) || return 1

    configs=$(cd "${TLC_CONFIGS:-$dir/configs}" && pwd) || return 1
    logs=${TLC_LOGS:-$REPO_ROOT/artifacts/verification/$(basename "$dir")}
    mkdir -p "$logs" && logs=$(cd "$logs" && pwd) || return 1
    states=${TLC_STATES:-$logs}
    mkdir -p "$states" || return 1
    spec=$configs/$module.tla
    [[ -f $spec ]] || spec=$dir/model/$module.tla
    cfg=$configs/$config.cfg
    name=$config

    if [[ -n ${LIVE:-} ]]; then
        if [[ -z ${TLC_LIVE_PROPERTIES:-} ]]; then
            echo "FAIL: $(basename "$dir") states no liveness properties for LIVE (TLC_LIVE_PROPERTIES)" >&2
            return 1
        fi
        name=${config}Live
        live=(-lncheck final)
        if [[ -n ${TLC_LIVE_MODULE:-} ]]; then
            # A module that adds the liveness definitions to the specification's own.
            printf -- '---- MODULE %s ----\nEXTENDS %s, %s\n====\n' "${module}Live" "$module" "$TLC_LIVE_MODULE" \
                > "$logs/${module}Live.tla"
            spec=$logs/${module}Live.tla
        fi
        # The configuration's own properties stay, each named once beside the added ones.
        awk -v added="${TLC_LIVE_PROPERTIES:-}" -v spec="${TLC_LIVE_SPEC:-FairSpec}" '
            /^SPECIFICATION/ { print "SPECIFICATION " spec; next }
            /^SYMMETRY/ { next }
            /^PROPERTIES/ { section = 1; for (i = 2; i <= NF; i++) keep($i); next }
            section && /^[ \t]/ { for (i = 1; i <= NF; i++) keep($i); next }
            { section = 0; print }
            function keep(p) { if (!(p in seen)) { seen[p] = 1; order[++n] = p } }
            END {
                split(added, extra, " ")
                for (i = 1; i in extra; i++) keep(extra[i])
                print "PROPERTIES"
                for (i = 1; i <= n; i++) print "    " order[i]
            }' "$cfg" > "$logs/$name.cfg"
        cfg=$logs/$name.cfg
    fi
    if [[ -n ${RULES:-} ]]; then
        name=$name-$RULES
        sed "s/Rules <- AllRules/Rules <- $RULES/" "$cfg" > "$logs/$name.cfg.tmp"
        mv "$logs/$name.cfg.tmp" "$logs/$name.cfg"
        cfg=$logs/$name.cfg
    fi
    if [[ -n ${HAZARDS:-} ]]; then
        name=$name-${HAZARDS//,/-}
        sed "s/Hazards = {}/Hazards = {$(sed 's/[^,][^,]*/"&"/g' <<<"$HAZARDS")}/" "$cfg" > "$logs/$name.cfg.tmp"
        mv "$logs/$name.cfg.tmp" "$logs/$name.cfg"
        cfg=$logs/$name.cfg
    fi
    if [[ -n ${ONLY:-} ]]; then
        local stated invariants="" properties="" word
        stated=$(awk '/^PROPERTIES/ { s = 1; for (i = 2; i <= NF; i++) print $i; next }
                      s && /^[ \t]/ { for (i = 1; i <= NF; i++) print $i; next } { s = 0 }' "$cfg")
        for word in $ONLY; do
            if grep -qxF "$word" <<<"$stated"; then
                properties+="$word "
            else
                invariants+="$word "
            fi
        done
        name=$name-${ONLY// /-}
        # A PROPERTIES section left with no name is dropped: TLC rejects an empty one.
        awk -v only="$invariants" -v props="$properties" '
            /^INVARIANTS/ { print; print "    TypeOK " only; skip = 1; next }
            /^PROPERTIES/ { if (props != "") { print; print "    " props } skip = 1; next }
            skip && /^[ \t]/ { next } { skip = 0; print }' "$cfg" > "$logs/$name.cfg.tmp"
        mv "$logs/$name.cfg.tmp" "$logs/$name.cfg"
        cfg=$logs/$name.cfg
    fi

    heap=${TLC_HEAP:-$(default_heap)}
    workers=${TLC_WORKERS:-$(default_workers)}
    log=$logs/$name.log
    status=0
    (
        cd "$configs" || exit 1
        "$java" -XX:+UseParallelGC -Xmx"$heap" \
            -DTLA-Library="$configs:$dir/configs:$dir/model:$dir/properties:$dir/proof:$tools/tlaps/lib/tlapm/stdlib" \
            -cp "$tools/tla2tools.jar" tlc2.TLC -workers "$workers" -noGenerateSpecTE \
            -metadir "$states/states-$name" -config "$cfg" "${live[@]}" "$@" "$spec"
    ) > "$log" 2>&1 || status=$?
    # The states directory is only TLC's working store.
    rm -rf "$states/states-$name"
    grep -E '^Error: |^State [0-9]+: <|states generated,|Model checking completed|The depth of the complete|Finished in' "$log" \
        | sed -E 's/^(State [0-9]+: <[A-Za-z0-9_]+(\([^)]*\))?).*/\1>/'
    echo "exit $status, log $log"
    return $status
}

# Runs `tlc.sh MODEL CONFIG [ARGUMENT...]` and appends to RESULTS one line saying whether
# it ended as EXPECTED: `none` for a complete search without a violation, else a pattern
# (`grep -Ex`) of property names one of which is reported violated, where `Temporal` stands
# for a violation of temporal properties TLC does not name.
#   tlc_expect MODEL RESULTS LABEL CONFIG EXPECTED [ARGUMENT...]
tlc_expect() {
    local model=$1 results=$2 label=$3 config=$4 expected=$5 output violated
    shift 5
    output=$("$VERIFICATION_SCRIPTS/tlc.sh" "$model" "$config" "$@" 2>&1)
    violated=$(sed -nE 's/^Error: (Invariant|Temporal property|Action property) (.*) (is|was) violated.*/\2/p' <<<"$output" | head -1)
    if [[ -z $violated ]] && grep -q '^Error: Temporal properties were violated' <<<"$output"; then
        violated=Temporal
    fi

    if [[ $expected == none ]]; then
        if grep -q 'Model checking completed. No error has been found.' <<<"$output"; then
            echo "ok    $label: $(grep 'distinct states found' <<<"$output" | tail -1)" >> "$results"
        else
            echo "FAIL  $label: expected a complete search, got: ${violated:-$(tail -1 <<<"$output")}" >> "$results"
        fi
    elif [[ -n $violated ]] && grep -Eqx "$expected" <<<"$violated"; then
        echo "ok    $label: $violated in $(grep -c '^State [0-9]*:' <<<"$output") states" >> "$results"
    else
        echo "FAIL  $label: expected $expected, got: ${violated:-no violation}" >> "$results"
    fi
}
