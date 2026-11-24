# The case studies' configuration, sourced by every launcher under tools/cases/ (README.md). It
# only assigns variables, so sourcing it twice is harmless; each one can be set beforehand.
#
#   EVOSERVE_ROOT           the repository (default: the checkout holding this file)
#   EVOSERVE_ARTIFACTS_DIR  where results and run records go (default: $EVOSERVE_ROOT/artifacts)
#   EVOSERVE_CASES_WORK     the shared work tree: tree exports, environments, caches, logs, state
#                           (default: $EVOSERVE_ROOT/target/cases); every process a launcher starts
#                           carries a TMPDIR under it, which is how the serial runner finds them
#   EVOSERVE_CASES_STATE    host-local state at the same path on every host: buffer-pool traces,
#                           transfer calibrations, compiled modules (default: /var/tmp/evoserve-cases)
#   EVOSERVE_TOOLS_BIN      an optional PATH prefix holding cargo and uv
#   EVOSERVE_MODELS_DIR     the directory of the local checkpoints (required where a case reads one)
#   EVOSERVE_HOSTS          `<primary>,<secondary>`: the hosts of a two-host case (required there)
#   HF_HUB_CACHE            the Hugging Face Hub cache (default: Hugging Face's own)
EVOSERVE_ROOT=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
EVOSERVE_ARTIFACTS_DIR=${EVOSERVE_ARTIFACTS_DIR:-$EVOSERVE_ROOT/artifacts}
EVOSERVE_CASES_WORK=${EVOSERVE_CASES_WORK:-$EVOSERVE_ROOT/target/cases}
EVOSERVE_CASES_STATE=${EVOSERVE_CASES_STATE:-/var/tmp/evoserve-cases}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}
if [ -n "${EVOSERVE_TOOLS_BIN:-}" ]; then
  case ":$PATH:" in
    *":$EVOSERVE_TOOLS_BIN:"*) ;;
    *) PATH=$EVOSERVE_TOOLS_BIN:$PATH ;;
  esac
fi

# The directory of the local checkpoints; fails with the remedy when it is unset.
models_dir() {
  echo "${EVOSERVE_MODELS_DIR:?set EVOSERVE_MODELS_DIR to the directory of the local checkpoints}"
}

# Sets PRIMARY_HOST and SECONDARY_HOST from EVOSERVE_HOSTS (`<primary>,<secondary>`), failing
# with the remedy when it does not name two hosts.
case_hosts() {
  IFS=',' read -r PRIMARY_HOST SECONDARY_HOST <<< "${EVOSERVE_HOSTS:-}"
  if [ -z "${PRIMARY_HOST:-}" ] || [ -z "${SECONDARY_HOST:-}" ]; then
    echo "set EVOSERVE_HOSTS to the two hosts of the case, <primary>,<secondary>" >&2
    return 1
  fi
}
