#!/bin/bash
# Checks that a Storage Server's switchover can hand each buffer pool of a run over at any point:
# every deployment's trace in TRACE_DIR (written by a Storage Server whose settings state
# `buffer_pool_trace = TRACE_DIR`) is replayed on a new Rust buffer pool, and after every EVERY-th
# input the pool is handed over as a switchover does: its image is restored into a second pool,
# which acts on the trace's next SPAN inputs beside the first (`buffer-pool-verify handover`).
# After each input both pools must send their queue pairs the same completions and questions in
# the same order and wait for the same answers, and the restored pool's image must be the image
# it was restored from. A difference names the input after which the pool was handed over and the
# first input at which the two pools differ, the input a successor's replay would act on
# otherwise than its predecessor did. Prints the tool's verdict line per trace and exits non-zero
# at the first difference.
#   handover.sh TRACE_DIR [EVERY [SPAN]]
# EVERY defaults to 1000 inputs and SPAN to 2000; a switchover's log holds the inputs of the few
# seconds between its snapshot and its boundary, some ten thousand inputs on a loaded server.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../../scripts/env.sh"
trace=$(cd "$1" && pwd)
every=${2:-1000}
span=${3:-2000}
cd "$here/../../../.."
exec cargo run --release -p storage-server --features verification --bin buffer-pool-verify -- \
    handover "$trace" --every "$every" --span "$span"
