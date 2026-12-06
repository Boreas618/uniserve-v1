#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: ExecProof
# (`KvExecutor` X1 to X4 and `Rising`), SeqOpsProof, then `KvScheduler`
# (SchedBase, the five inductive step modules, and SchedProof covering S1 to
# S5), then CoreProof (the core scheduler of `model/Scheduler.tla`: C1 to C4,
# R1 to R3 and S2), then ShortageReliefProof (SR1 to SR4, `UnitsConserved`) and
# StorePacingProof (SP1 to SP4). Its obligations are many and small: 8 threads,
# a timeout factor of 2, and z3 capped at 8 GB and 30 s per obligation by default.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
export TLAPS_THREADS=${TLAPS_THREADS:-8} TLAPS_STRETCH=${TLAPS_STRETCH:-2}
export Z3_MEMORY_MB=${Z3_MEMORY_MB:-8000} Z3_SECONDS=${Z3_SECONDS:-30}
modules=(
    ExecProof SeqOpsProof SchedBase SchedStepEnv SchedStepPool SchedStepApply SchedStepChoose
    SchedStepInstall SchedProof CoreProof ShortageReliefProof DualArenaReliefProof StorePacingProof DrainWaveProof
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" --smt-logic ALL -- "${modules[@]}"
