#!/bin/bash
# Serves case 1's deployment (artifacts/cases/iteration/protocol.md) on one GB200 (rank-0 GPU 0):
#   serve.sh serve <package> [--ready-fd N]
#   serve.sh stats [package] [evoserve stats args...]
#
# On a fresh start (`--ready-fd`), copies `<package>` into a fresh git checkout at
# `$WORK/checkout`, installs `$WORK/bin/evoserve` so the harness and operator run literal
# `evoserve stats` / `evoserve serve` commands with the deployment's Lustre caches and update
# serialization lock, archives any earlier buffer-pool trace, and starts the daemon.
set -uo pipefail

REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${EVOSERVE_CASES_WORK:-$REPO/target/agents/cases}
TOOLS_BIN=${EVOSERVE_TOOLS_BIN:-/root/.cargo/bin:/workspace/tools/uv}
TREE=${EVOSERVE_TREE:?the export of the tree under test}
BIN=${EVOSERVE_BIN:-$TREE/target/release/evoserve}
WORK=$CASES_WORK/iteration
RUNTIME=/tmp/cases-iteration-run
GPU=${GPU:-0}

cmd=${1:-}
[ "$cmd" = serve ] || [ "$cmd" = stats ] || {
  echo "usage: serve.sh serve <package> [--ready-fd N] | serve.sh stats [package] [args...]" >&2
  exit 2
}
shift

mkdir -p "$WORK/tmp" "$WORK/cache" "$WORK/bin" "$RUNTIME"

run_env() {
  env PATH="$TOOLS_BIN:/usr/local/bin:/usr/bin:/bin" \
    TMPDIR="$WORK/tmp" \
    XDG_RUNTIME_DIR="$RUNTIME" \
    XDG_STATE_HOME="$WORK/state" \
    XDG_CACHE_HOME="$WORK/cache" \
    CARGO_BUILD_JOBS=48 \
    MAX_JOBS=16 \
    CUDA_VISIBLE_DEVICES="$GPU" "$@"
}

if [ "$cmd" = stats ]; then
  target=$WORK/checkout
  if [ $# -gt 0 ] && [ -d "$1" ]; then
    target=$(realpath "$1")
    shift
  fi
  cd /tmp
  exec run_env "$BIN" stats "$target" "$@"
fi

[ -n "${1:-}" ] || { echo "usage: serve.sh serve <package> [--ready-fd N]" >&2; exit 2; }
package=$(realpath "$1")
shift

start=0
for arg in "$@"; do
  [ "$arg" = --ready-fd ] && start=1
done

if [ $start = 1 ]; then
  # Stop any prior case-1 daemon on this host before starting fresh.
  pkill -TERM -f 'evoserve serve .*/target/agents/cases/iteration/' 2>/dev/null || true
  sleep 3
  for p in $(pgrep -f 'evoserve|/proc/self/exe' 2>/dev/null || true); do
    grep -qaF "$WORK/state" "/proc/$p/environ" 2>/dev/null && kill -9 "$p" 2>/dev/null || true
  done

  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  rm -rf "$WORK/state" "$RUNTIME/evoserve" "$WORK/checkout"
  mkdir -p "$WORK/state" "$WORK/tmp" "$WORK/cache" "$WORK/runs/$stamp/harness" \
    "$WORK/runs/$stamp/operator" "$RUNTIME"
  ln -sfn "$WORK/runs/$stamp" "$WORK/run"

  # Archive previous buffer-pool traces to Lustre and create a fresh trace dir for this run.
  if [ -d /var/tmp/cases-iteration/traces ]; then
    for old in $(ls /var/tmp/cases-iteration/traces 2>/dev/null); do
      mkdir -p "$WORK/traces/$old/$(uname -n)"
      cp -r "/var/tmp/cases-iteration/traces/$old/." "$WORK/traces/$old/$(uname -n)/"
      rm -rf "/var/tmp/cases-iteration/traces/$old"
    done
  fi
  mkdir -p "/var/tmp/cases-iteration/traces/$stamp"
  ln -sfn "/var/tmp/cases-iteration/traces/$stamp" /var/tmp/cases-iteration/trace
  echo "serve.sh: buffer pool trace /var/tmp/cases-iteration/traces/$stamp" >&2

  # Fresh git checkout for Qwen Code and operator edits.
  cp -a "$package" "$WORK/checkout"
  git -C "$WORK/checkout" init -q
  git -C "$WORK/checkout" config user.name "Case 1 Harness"
  git -C "$WORK/checkout" config user.email "case1@evoserve.local"
  git -C "$WORK/checkout" add -A
  git -C "$WORK/checkout" commit -q -m "Initial evoserve-qwen36 reference deployment"

  # Wrapper placed first on Qwen Code's PATH so `evoserve stats` and `evoserve serve`
  # target this deployment with serialized updates and shared Lustre compile caches.
  cat > "$WORK/bin/evoserve" <<WRAPPER
#!/bin/bash
set -uo pipefail
export PATH="$TOOLS_BIN:/usr/local/bin:/usr/bin:/bin"
export TMPDIR="$WORK/tmp"
export XDG_RUNTIME_DIR="$RUNTIME"
export XDG_STATE_HOME="$WORK/state"
export XDG_CACHE_HOME="$WORK/cache"
export CARGO_BUILD_JOBS=48
export MAX_JOBS=16
export CUDA_VISIBLE_DEVICES="$GPU"
sub=\${1:-}
if [ "\$sub" = stats ]; then
  shift
  if [ \$# -eq 0 ] || [[ "\${1:-}" == -* ]]; then
    exec "$BIN" stats "$WORK/checkout" "\$@"
  fi
  exec "$BIN" stats "\$@"
fi
if [ "\$sub" = serve ]; then
  shift
  exec flock "$WORK/update.lock" "$BIN" serve "\$@"
fi
exec "$BIN" "\$@"
WRAPPER
  chmod +x "$WORK/bin/evoserve"

  cd /tmp
  exec run_env "$BIN" serve "$WORK/checkout" "$@"
fi

# Apply an update against the running deployment, serialized via update.lock.
cd /tmp
for attempt in $(seq 1 30); do
  output=$(flock "$WORK/update.lock" env \
    PATH="$TOOLS_BIN:/usr/local/bin:/usr/bin:/bin" \
    TMPDIR="$WORK/tmp" \
    XDG_RUNTIME_DIR="$RUNTIME" \
    XDG_STATE_HOME="$WORK/state" \
    XDG_CACHE_HOME="$WORK/cache" \
    CARGO_BUILD_JOBS=48 \
    MAX_JOBS=16 \
    CUDA_VISIBLE_DEVICES="$GPU" \
    "$BIN" serve "$package" "$@" 2>&1)
  status=$?
  echo "$output"
  if [ $status -ne 0 ] && grep -qiE "in progress|409" <<< "$output"; then
    sleep 2
    continue
  fi
  exit $status
done
exit 1
