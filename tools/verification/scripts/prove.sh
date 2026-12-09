#!/bin/bash
# Generic parameterized TLAPS proof runner for any model under `tools/verification/`.
#   prove.sh MODEL [--capped [FROM TO]] [MODULE...]
set -euo pipefail

if (($# < 1)); then
    echo "usage: prove.sh MODEL [--capped [FROM TO]] [MODULE...]" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
VERIF_DIR=$(cd "$SCRIPTS_DIR/.." && pwd)
source "$SCRIPTS_DIR/env.sh"

model=$1
shift
model_dir="$VERIF_DIR/$model"

capped=0
range=()
if (($#)) && [[ $1 == "--capped" ]]; then
    capped=1
    shift
    if (($# >= 3)) && [[ $2 =~ ^[0-9]+$ && $3 =~ ^[0-9]+$ ]]; then
        range=(--toolbox "$2" "$3")
        modules=("$1")
        shift 3
    fi
fi

eval "$(python3 "$SCRIPTS_DIR/runner.py" proof-env "$model")"
if [[ ${#modules[@]:-0} -eq 0 ]]; then
    if (($#)); then
        modules=("$@")
    else
        modules=("${PROOF_MODULES[@]}")
    fi
fi

if ((capped == 0)); then
    tlaps_prove "$model_dir" "${PROOF_OPTIONS[@]}" -- "${modules[@]}"
    exit $?
fi

# Memory- and disk-capped mode: runs each proof module in its own session and kills it
# if session RSS exceeds CAP_GB, MemAvailable falls below FLOOR_GB, or root disk drops
# below DISK_FLOOR_GB.
tools=$(resolve_tla_tools)
java=$(resolve_java)
export PATH="$tools/tlaps/bin:$(dirname "$java"):$PATH"
ulimit -c 0

cap_kb=$(( ${CAP_GB:-160} * 1024 * 1024 ))
floor_kb=$(( ${FLOOR_GB:-320} * 1024 * 1024 ))
disk_floor_gb=${DISK_FLOOR_GB:-10}
disk_start_gb=${DISK_START_GB:-$(( disk_floor_gb + 5 ))}
disk_floor_kb=$(( disk_floor_gb * 1024 * 1024 ))
disk_start_kb=$(( disk_start_gb * 1024 * 1024 ))
logs=${TLAPS_LOGS:-$REPO_ROOT/artifacts/verification/$model/tlaps}
mkdir -p "$logs"
export TMPDIR=${TLAPS_TMPDIR:-$logs/tmp}
mkdir -p "$TMPDIR"

avail_kb() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
disk_kb() { df -k --output=avail / | tail -1; }

overall=0
for module in "${modules[@]}"; do
    tag="${module}-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)"
    log="$logs/$tag.log"
    mem="$logs/$tag.mem"
    status_file="$logs/$tag.exit"

    if (( $(avail_kb) < floor_kb + cap_kb / 2 )); then
        echo "refused: MemAvailable $(avail_kb) kB" | tee "$status_file"
        exit 2
    fi
    if (( $(disk_kb) < disk_start_kb )); then
        echo "refused: root disk has $(disk_kb) kB available (need ${disk_start_gb} GB)" | tee "$status_file"
        exit 2
    fi
    if ! parsed=$(tla_parse "$model_dir" "$module"); then
        printf '%s\n' "$parsed" | tee "$status_file"
        overall=1
        continue
    fi

    (
        cd "$model_dir/proof" || exit 1
        exec setsid tlapm -I ../model -I ../properties \
            --threads "${TLAPS_THREADS:-16}" --stretch "${TLAPS_STRETCH:-4}" \
            "${PROOF_OPTIONS[@]}" "${range[@]}" \
            --solver "$VERIFICATION_SCRIPTS/z3-capped.sh \"\$file\"" \
            "$module.tla" > "$log" 2>&1
    ) &
    pid=$!
    echo "$tag pid $pid" >&2

    peak=0
    reason=
    while kill -0 "$pid" 2>/dev/null; do
        total=0
        while read -r rss _; do
            [[ -n $rss ]] && total=$(( total + rss ))
        done < <(ps -s "$pid" -o rss=,comm= 2>/dev/null || true)
        (( total > peak )) && peak=$total
        if (( total > cap_kb )); then
            reason="session RSS $total kB over the cap"
        elif (( $(avail_kb) < floor_kb )); then
            reason="MemAvailable $(avail_kb) kB under the floor"
        elif (( $(disk_kb) < disk_floor_kb )); then
            reason="root disk available $(disk_kb) kB under ${disk_floor_gb} GB"
        fi
        if [[ -n $reason ]]; then
            pkill -KILL -s "$pid" 2>/dev/null || true
            break
        fi
        sleep 3
    done
    rc=0
    wait "$pid" || rc=$?
    pkill -KILL -s "$pid" 2>/dev/null || true
    reap_provers "$module" "$model_dir"

    awk -v k="$peak" 'BEGIN {printf "peak_session_rss_gb %.1f\n", k / 1048576}' > "$mem"
    if [[ -n $reason ]]; then
        echo "killed: $reason" > "$status_file"
        overall=1
    else
        echo "$rc" > "$status_file"
        ((rc == 0)) || overall=1
    fi
    echo "$tag: exit $(cat "$status_file"); $(cat "$mem"); $(grep -E 'obligations? (proved|failed)' "$log" | tail -2 | tr '\n' ' ')"
done
exit "$overall"
