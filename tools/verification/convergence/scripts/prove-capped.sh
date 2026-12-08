#!/bin/bash
# Proves one module of proof/ with TLAPS under a memory watchdog, or the obligations of its lines
# FROM..TO only:
#   prove-capped.sh MODULE [FROM TO]
# A large module's tlapm grows to tens of gigabytes, so tlapm and every prover it starts run in
# their own session, and every 3 s the watchdog sums that session's resident memory. It kills the
# whole session when the sum exceeds CAP_GB (default 160), when the host's MemAvailable falls below
# FLOOR_GB (default 320) or when the root disk has less than DISK_FLOOR_GB (default 10) GB
# available: a proof never takes the host down. It refuses to start unless MemAvailable covers the
# floor plus half the cap and the root disk has DISK_START_GB (default DISK_FLOOR_GB + 5) GB
# available.
#
# THREADS (default 16), STRETCH (default 4) and Z3_MEMORY_MB (default 8000) set tlapm's threads,
# its timeout factor and each z3's cap. Writes, under TLAPS_LOGS (default
# artifacts/verification/convergence/tlaps of the repository), for the tag MODULE[-FROM-TO]-HOST-TIME:
#   <tag>.log   tlapm's output
#   <tag>.mem   the peak resident memory of the session, and per command
#   <tag>.exit  tlapm's status, or "killed: <reason>"
# Provers' temporary files go to TLAPS_TMPDIR (default <logs>/tmp), off the root disk.
set -u
module=$1 from=${2:-} to=${3:-}
here=$(cd "$(dirname "$0")/.." && pwd)
source "$here/../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
export Z3_MEMORY_MB=${Z3_MEMORY_MB:-8000}
ulimit -c 0

cap_kb=$(( ${CAP_GB:-160} * 1024 * 1024 ))
floor_kb=$(( ${FLOOR_GB:-320} * 1024 * 1024 ))
disk_floor_gb=${DISK_FLOOR_GB:-10}
disk_start_gb=${DISK_START_GB:-$(( disk_floor_gb + 5 ))}
disk_floor_kb=$(( disk_floor_gb * 1024 * 1024 ))
disk_start_kb=$(( disk_start_gb * 1024 * 1024 ))
logs=${TLAPS_LOGS:-$REPO_ROOT/artifacts/verification/convergence/tlaps}
tag=$module${from:+-$from-$to}-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$logs"
log=$logs/$tag.log mem=$logs/$tag.mem status=$logs/$tag.exit
range=()
[ -n "$from" ] && range=(--toolbox "$from" "$to")

avail_kb() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
# The root disk holds /, /tmp and /root: its shortage evicts the host's pod.
disk_kb() { df -k --output=avail / | tail -1; }
if (( $(avail_kb) < floor_kb + cap_kb / 2 )); then
    echo "refused: MemAvailable $(avail_kb) kB" | tee "$status"
    exit 2
fi
if (( $(disk_kb) < disk_start_kb )); then
    echo "refused: root disk has $(disk_kb) kB available (need ${disk_start_gb} GB)" | tee "$status"
    exit 2
fi
export TMPDIR=${TLAPS_TMPDIR:-$logs/tmp}
mkdir -p "$TMPDIR"

# A module that SANY does not parse is not proved (`tla_parse` of env.sh).
if ! parsed=$(tla_parse "$here" "$module"); then
    printf '%s\n' "$parsed" | tee "$status"
    exit 1
fi

cd "$here/proof"
setsid tlapm -I ../model -I ../properties --threads "${THREADS:-16}" --stretch "${STRETCH:-4}" \
    --smt-logic ALL "${range[@]}" --solver "$VERIFICATION_SCRIPTS/z3-capped.sh \"\$file\"" "$module.tla" \
    > "$log" 2>&1 &
pid=$!
echo "$tag pid $pid" >&2

# setsid made tlapm the leader of a session that holds every prover it starts.
peak=0
declare -A command_peak
reason=
while kill -0 "$pid" 2>/dev/null; do
    total=0
    declare -A now=()
    while read -r rss comm; do
        total=$(( total + rss ))
        now[$comm]=$(( ${now[$comm]:-0} + rss ))
    done < <(ps -s "$pid" -o rss=,comm= 2>/dev/null)
    for c in "${!now[@]}"; do
        (( now[$c] > ${command_peak[$c]:-0} )) && command_peak[$c]=${now[$c]}
    done
    unset now
    (( total > peak )) && peak=$total
    if (( total > cap_kb )); then
        reason="session RSS $total kB over the cap"
    elif (( $(avail_kb) < floor_kb )); then
        reason="MemAvailable $(avail_kb) kB under the floor"
    elif (( $(disk_kb) < disk_floor_kb )); then
        reason="root disk available $(disk_kb) kB under ${disk_floor_gb} GB"
    fi
    if [ -n "$reason" ]; then
        pkill -KILL -s "$pid"
        break
    fi
    sleep 3
done
wait "$pid"
rc=$?
pkill -KILL -s "$pid" 2>/dev/null
reap_provers "$module" "$here"

{
    echo "peak_session_rss_gb $(awk -v k=$peak 'BEGIN {printf "%.1f", k / 1048576}')"
    for c in "${!command_peak[@]}"; do
        echo "peak_gb $c $(awk -v k=${command_peak[$c]} 'BEGIN {printf "%.1f", k / 1048576}')"
    done
} > "$mem"
if [ -n "$reason" ]; then echo "killed: $reason" > "$status"; else echo "$rc" > "$status"; fi
echo "$tag: exit $(cat "$status"); $(head -1 "$mem"); $(grep -E 'obligations? (proved|failed)' "$log" | tail -2 | tr '\n' ' ')"
