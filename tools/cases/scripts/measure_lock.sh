# The host's measurement lock, shared by every benchmark launcher of the host and by the
# evaluator (`evoserve-eval run`), so no two servers or harnesses measure on the host at once.
# Source this file and call `hold_measure_lock` before the first server or harness starts.
#
# EVOSERVE_MEASURE_LOCK names the lock: the host inventory's measurement lock on a measurement
# host, a GPU's lock on a test host. It is required; no launcher assumes a path.

# Holds the lock until the calling shell exits and exports EVOSERVE_MEASURE_LOCK for the
# evaluator, which takes the lock through the descriptor it inherits. A caller that already holds
# the lock and runs the launcher under it (`flock -x FILE launcher ...`) passes its descriptor: the
# lock is then taken through that descriptor without waiting, never on a second open of the file,
# which would wait for the caller forever. Otherwise the file is opened on descriptor 9 and the
# lock waited for.
hold_measure_lock() {
  : "${EVOSERVE_MEASURE_LOCK:?name the measurement lock of this host in EVOSERVE_MEASURE_LOCK}"
  export EVOSERVE_MEASURE_LOCK
  touch "$EVOSERVE_MEASURE_LOCK" || return 1
  local lock fd
  lock=$(readlink -f "$EVOSERVE_MEASURE_LOCK")
  for fd in /proc/$$/fd/*; do
    fd=${fd##*/}
    [ "$fd" -gt 2 ] || continue
    if [ "$(readlink -f "/proc/$$/fd/$fd" 2> /dev/null)" = "$lock" ] && flock -n -x "$fd"; then
      echo "measure_lock: holding $EVOSERVE_MEASURE_LOCK through the caller's descriptor $fd" >&2
      return 0
    fi
  done
  exec 9>> "$EVOSERVE_MEASURE_LOCK"
  echo "measure_lock: waiting for $EVOSERVE_MEASURE_LOCK" >&2
  flock -x 9 || return 1
  echo "measure_lock: holding $EVOSERVE_MEASURE_LOCK from $(date -u +%FT%TZ)" >&2
}
