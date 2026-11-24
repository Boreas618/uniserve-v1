# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. A run that times out or stops at a bound is INCONCLUSIVE. Runs are on rank-1 (144 cores, 956 GB) with TLC 1.8.0 under JDK 21; TLC's states lie in `artifacts/verification/context-layer/` and are removed when a run ends. Parsing with SANY before a run is not a run and is not recorded.

## 1. The design's four configurations, first search, 2026-11-23

- **Model:** `Contexts` as first written. `MC_Text`: one appended context keyed by prefix, two requests whose prompts share their first block (B = 2, a record ends at 5 tokens), one draft a step, one lost step, one preemption, two declarations, five blocks. `MC_Hybrid`: one appended and one overwritten context, the same requests, one declaration, six blocks. `MC_Window`: an appended context with a window of two positions beside one declared `content`, two requests of different prefixes, no drafts. `MC_Handoff`: the hybrid declaration, one request, two groups of five blocks each, up to two changes of group. Every invariant of `ContextSafety` and the action properties `HandoffKeeps` and `FaultKeeps`.
- **Prediction:** each search completes with no violation, `MC_Handoff` under 10^5 distinct states, `MC_Text`, `MC_Window` and `MC_Hybrid` each between 10^5 and 10^7. Risk named: the first run of a new model reports a violation that is an error of the model (an operator applied outside its domain, a block freed twice in one action) rather than of the design; each such report is diagnosed and recorded before the next run.
- **Outcome:** each of the four searches stopped within its first five states at an error of the model, not of the design: TLC cannot compare a step's record, a key or a position's content with the string that stood for "none" (`Coherent` and `Isolated` failed to evaluate). The step is now a record with `on` false when none is under way (`NoStep`), and an empty key and an empty position are the empty sequence (`Nothing`).

## 2. The four configurations with comparable sentinels, 2026-11-23

- **Model:** as entry 1, with `NoStep` and `Nothing`.
- **Prediction:** as entry 1: each search completes with no violation, `MC_Handoff` under 10^5 distinct states, the others between 10^5 and 10^7. Risk named: another error of the model, diagnosed and recorded before the next run.
- **Outcome:** `MC_Window`, `MC_Text` and `MC_Hybrid` as predicted: each search completed with no violation. `MC_Window` 293,105 states generated, 29,640 distinct, depth 31, in 8 s; `MC_Text` 4,214,278 generated, 744,147 distinct, depth 30, in 1 min 43 s; `MC_Hybrid` 2,373,401 generated, 488,086 distinct, depth 33, in 1 min 38 s, each on 16 workers. `MC_Window` is below the 10^5 predicted: with no drafts, a step's only choice is its size. `MC_Handoff` stopped at an error of the model after a request's first commit: `Move` freed the source's private blocks with the string for "none" as their key, where every other action writes `Nothing`, and TLC cannot compare the two. `Move` now writes `Nothing`; no other configuration enables `Move` (`MaxMoves = 0`), so their results stand.

## 3. The handoff, an encoding keyed by content, the hazards and the witnesses, 2026-11-23

- **Model:** as entry 2 with `Move` writing `Nothing`. `MC_Handoff` as entry 1. `MC_Content`: one appended context declared `content` alone, two requests of different prefixes whose blocks share inputs (`<<b, b, a, b>>` and `<<a, b, a>>`), four blocks, no drafts. Hazards, each alone with every invariant and both action properties: `CommitAll`, `ReclaimHeld`, `Versionless`, `PreemptStep`, `FaultReleases` on `MC_Text`; `KeepLive`, `SnapshotDraft`, `MapDeepest`, `FaultKeep` on `MC_Hybrid`; `WindowEarly` on `MC_Window`; `MoveAppended` on `MC_Handoff`. Witnesses, each alone with `TypeOK`: `NoHit`, `NoRejected`, `NoDone`, `NoDeduplicated`, `NoReclaimed`, `NoReplaced`, `NoFaultCommit` on `MC_Text`; `NoSnapshotHit`, `NoFaultCommit` on `MC_Hybrid`; `NoWindow`, `NoHit` on `MC_Window`; `NoHit` on `MC_Content`; `NoMovedCommit` on `MC_Handoff`.
- **Prediction:** `MC_Handoff` and `MC_Content` complete with no violation, `MC_Handoff` under 10^5 distinct states and `MC_Content` under 10^4. Each hazard violates the property `suite.sh` states for it: `CommitAll` `Coherent` (a rejected draft's position is kept and read as the record's); `KeepLive` `Coherent` (the gated delta value absorbed a rejected draft); `SnapshotDraft` `Snapshotted` (a snapshot keyed by a prefix with a rejected draft); `ReclaimHeld` `Retained`, `Isolated` or `Coherent` (a held block reclaimed and given to another); `WindowEarly` `Retained`; `MapDeepest` `Retained` or `Coherent` (a snapshot survives the reclaimed attention block it was taken with, and the request starts past the positions it holds); `FaultKeep` `Coherent`; `Versionless` `Keyed` or `Coherent` (after the declaration changes, a block of the earlier one is mapped under the same key); `PreemptStep` `Isolated` or `Coherent` (the preempted step writes blocks given to another); `MoveAppended` `HandoffKeeps`; `FaultReleases` `FaultKeeps`. Every witness is violated, each within twenty states.
- **Outcome:** as predicted for every run; four behaviours are shorter than the mechanisms named. `MC_Handoff` completed: 31,518 states generated, 9,636 distinct, depth 23, in 3 s. `MC_Content` completed: 2,254 generated, 622 distinct, depth 15, in 1 s. Hazards, with the length of the shortest behaviour: `CommitAll` `Coherent` in 5 states; `KeepLive` `Coherent` in 8; `SnapshotDraft` `Snapshotted` in 7; `ReclaimHeld` `Coherent` in 6, at the reclaim itself (the request's committed block is freed under it, before any other request takes it); `WindowEarly` `Retained` in 5; `MapDeepest` `Coherent` in 6, without a reclaim: the first request commits its first block and skips the snapshot for want of room taken by no one (a skip the design allows), so the second request's attention context reaches depth 2 and its gated delta context depth 0, and the hazard starts it at 2 over a value of depth 0; `FaultKeep` `Coherent` in 5; `Versionless` `Keyed` in 6: after the declaration changes, the first block published under the versionless key holds the new declaration's content while its key names the old one's; `PreemptStep` `Isolated` in 4, at the preemption (the step under way holds blocks the request no longer holds); `MoveAppended` `HandoffKeeps` in 6; `FaultReleases` `FaultKeeps` in 4. Witnesses, each violated: `NoReplaced` in 2 states, `NoDone` 5, `NoHit` 6 (`MC_Text`), `NoReclaimed` 6, `NoRejected` 7, `NoDeduplicated` 9, `NoFaultCommit` 10 (`MC_Text` and `MC_Hybrid`), `NoSnapshotHit` 6, `NoWindow` 10, `NoHit` 7 (`MC_Window`), `NoHit` 6 (`MC_Content`, the second request mapping the block of the first's second position pair, keyed by its inputs alone), `NoMovedCommit` 9.

## 4. Two hybrid requests over two groups (`MC_Groups`), 2026-11-23

- **Model:** as entry 3. `MC_Groups`: the hybrid declaration, two requests whose prompts share their first block, each arriving on a group of its own (five blocks each, eight in all), one draft a step, one change of group, no lost step, no preemption: a request handed to the other group brings its blocks and snapshots where the other request publishes its own, so `Move` maps a block the destination holds under the same key or copies it. Every invariant of `ContextSafety` and both action properties.
- **Prediction:** the search completes with no violation, with between 10^6 and 10^8 distinct states, within 30 minutes on 64 workers. Risk named: the search runs past 30 minutes; it is then INCONCLUSIVE and its bounds are cut in the next entry.
- **Outcome:** the search completed with no violation: 323,857 states generated, 59,237 distinct, in 6 min 53 s on 64 workers. As predicted for the properties, not for the size, which is below the range: each group's five blocks leave a request handed to the other group room only while the other holds few, and the symmetry over eight blocks folds the many ways of taking free blocks into one.

## 5. A change of group reached among two requests (`MC_Groups`), 2026-11-23

- **Model:** as entry 4. The witness `NoMovedCommit` alone with `TypeOK`.
- **Prediction:** violated within twenty states: a request with positions moves to the other group, where its blocks are copied or mapped, and commits a step there.
- **Outcome:** `NoMovedCommit` is violated in 10 states, but not by the behaviour predicted: the first request moves to the other group with its positions and the second request, which never moved, commits. The history named that some request moved, not which, so the witness held for any commit after any move. The history now names the request that moved and the request that kept its positions over a lost step, so `NoMovedCommit` and `NoFaultCommit` are reached only by that request's own commit.

## 6. The whole suite with the history by request (`suite.sh`), 2026-11-23

- **Model:** as entry 5, with `seen` naming the request of a move and of positions kept over a lost step (as the strings `"moved" \o r` and `"faultKept" \o r`, beside the other strings of the history). A first launch of this suite, with the names as pairs, was stopped before any result: TLC cannot compare a pair with the history's strings. The suite: the six configurations of the design (`MC_Groups` added), the eleven hazards, every witness (`NoMovedCommit` on `MC_Groups` added).
- **Prediction:** every line of the suite is `ok`: the configurations complete with no violation and the distinct states of entries 2 to 4 within a factor of two (the history by request separates states that differ only in which request moved); each hazard violates the property stated for it with the behaviour of entry 3; `NoMovedCommit` on `MC_Groups` is violated by the moved request's own commit, within twelve states.
- **Outcome:** as predicted: every one of the suite's 31 lines is `ok`. The configurations complete with no violation: `MC_Text` 1,340,658 distinct states (7,473,612 generated) in 3 min 15 s, `MC_Hybrid` 729,773 in 2 min 30 s, `MC_Window` 41,125 in 20 s, `MC_Handoff` 9,636 in 3 s, `MC_Content` 622 in 1 s, `MC_Groups` 58,727 in 10 min 18 s (most of it before the first state: the symmetry's 40,320 permutations of eight blocks), each within a factor of two of entries 2 to 4. Each hazard violates the property stated for it; `MoveAppended` now in 3 states (the first admission's move, which drops the request's value at once). `NoMovedCommit` on `MC_Groups` is violated in 9 states by the moved request's own commit: it commits its first block, moves to the other group, and computes and commits a step there.

## 7. Unbounded TLAPS proof, TLC regression suite, and unbounded Verus code proof, 2026-11-25

- **Scope:**
  1. Unbounded TLAPS safety proof of `Contexts.tla` across all 5 proof modules (`ContextProof`, `ContextStep1`, `ContextStep2`, `ContextStep3`, `ContextStep`) covering `Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded`, `HandoffKeeps`, and `FaultKeeps` under `Assumptions == Design /\ Sizes`.
  2. Full TLC suite regression check (`design` + `hazards` + `witnesses`, 31 checks) after rewriting `Contexts.tla` set comprehensions for TLAPS compatibility.
  3. Unbounded pure-Rust Verus proof in `verus/contexts.rs` (`#![forbid(unsafe_code)]`, `RequestState::{Waiting, Running, Done}` with zero `Phase` identifiers per `specs/core.md` §1/§9) aligned 1:1 with `Contexts.tla` across all 11 operations (`new`, `add_request`, `admit`, `pick`, `forward`, `commit`, `preempt`, `reclaim`, `replace`, `fault`, `move_group`).
- **Commands:**
  - TLAPS: `TLAPS_THREADS=8 tools/verification/context-layer/scripts/prove.sh`
  - TLC: `TLC_WORKERS=12 TLC_HEAP=24g tools/verification/context-layer/scripts/suite.sh design` and `TLC_WORKERS=12 TLC_HEAP=24g tools/verification/context-layer/scripts/suite.sh hazards witnesses`
  - Verus: `tools/verification/context-layer/scripts/verus.sh`
- **Outcome:**
  - **TLAPS — 5/5 modules passed, 5,672/5,672 obligations proved, 0 failed (`PROVE_RC=0`):**
    - `ContextProof`: `All 641 obligations proved.` (`tools/verification/context-layer/proof/ContextProof.log`)
    - `ContextStep1` (`StepAdmit`, `StepPick`, `StepForward`): `All 1678 obligations proved.` (`tools/verification/context-layer/proof/ContextStep1.log`)
    - `ContextStep2` (`StepCommit`): `All 1534 obligations proved.` (`tools/verification/context-layer/proof/ContextStep2.log`)
    - `ContextStep3` (`ReleaseAllPreserves`, `StepPreempt`, `StepReplace`, `StepReclaim`, `StepFault`, `StepMove`): `All 1628 obligations proved.` (`tools/verification/context-layer/proof/ContextStep3.log`)
    - `ContextStep` (`Stutter`, `Step`, `Invariant`, `Safe`, `HandoffSafe`, `FaultSafe`): `All 191 obligations proved.` (`tools/verification/context-layer/proof/ContextStep.log`)
  - **TLC — 31/31 checks `ok` (0 violations on design, 11/11 hazards caught, 14/14 witnesses reached):**
    - Design (`artifacts/verification/context-layer/suite/suite.txt`): `MC_Content` 2,254 generated / 622 distinct; `MC_Handoff` 31,518 / 9,636; `MC_Window` 361,449 / 41,125; `MC_Hybrid` 3,443,699 / 729,773; `MC_Text` 7,473,612 / 1,340,658; `MC_Groups` 321,535 / 58,727 (exact match with entry 6 distinct counts).
    - Hazards & witnesses (`artifacts/verification/context-layer/suite-hw.txt`): all 25/25 `ok`.
  - **Verus — `verification results:: 267 verified, 0 errors` (`VERUS_RC=0`):**
    - Source: `tools/verification/context-layer/verus/contexts.rs` (12,127 lines, 0 matches for `grep -ni "phase"`).
    - Log: `artifacts/verification/context-layer/verus-contexts.log`.
    - Establishes `wf()` preservation across all 11 operations, C1–C6 safety (`lemma_wf_implies_safety`), C7 `HandoffKeeps` on `move_group`, and C8 `FaultKeeps` on `fault`.

## 8. Implementation trace alignment (`trace.py`) and `contexts.rs` divergence fixes, 2026-11-25

- **Scope:** End-to-end trace alignment of `core/src/contexts.rs` (`Contexts`) against `model/Contexts.tla` via `model/ContextsTrace.tla` and `scripts/trace.py`, driven by `core/tests/trace_alignment.rs` (`export_contexts_traces` and `shared_harness_replay_and_mutation_across_core_machines`), plus Verus re-verification (`scripts/verus.sh`).
- **Divergences found and fixed in `core/src/contexts.rs`:**
  1. `Contexts::commit` previously truncated `r2` to `self.max_len` (`if r2.len() > self.max_len { r2.truncate(self.max_len); }`), dropping the newly sampled token when a speculative step accepted drafts up to `m == max_len`; this diverged from both `Contexts.tla` (`Prefix(s.inputs, m) \o <<NextToken(Prefix(s.inputs, m))>>`) and `verus/contexts.rs` (`r2_buf.push(next_token)`). Removed the truncation so `r2` retains the sampled token while `done = r2.len() >= self.max_len`.
  2. `Contexts::commit` previously mutated `self.blocks[b].state = BlockState::Shared` inside the append-publishing loop before completing `lookup` checks for later indices; refactored to plan clears, deduplications, and publications against pre-commit shared blocks before applying them atomically (matching `Contexts.tla` `dropped`/`dup`/`published` and `verus/contexts.rs` `commit_plan`).
  3. Added public read-only accessor `Contexts::committed_prefixes(&self)` so trace export reads `ever` directly from the machine without mirroring.
- **Decisions:**
  - Named trace-harness symbols `TraceStart` and `TraceAccepted` in `ContextsTrace.tla` to avoid clashing with `Contexts.tla`'s `Start(r, g)` and `Accepted(s, L)`; encoded `Requests`, `Groups`, and `Blocks` as string model identifiers (`"r0"`, `"g0"`, `"b0"`, ...) so TLC compares them homogeneously with `None == "none"` and concatenates `("moved" \o r)` / `("faultKept" \o r)`.
  - Aligned deterministic `NextToken(s) == ((Len(s) + last) % 4) + 1` over `Vocab = {1, 2, 3, 4}` in both Rust and `TraceRun.tla`, letting unmodified `Contexts.tla` actions independently verify draft acceptance, sampled tokens, and ghost `bval` coherence (`Coherent`, `Keyed`) at every step.
- **Commands:**
  - `.venv/bin/python tools/verification/context-layer/scripts/trace.py`
  - `VERUS_THREADS=8 tools/verification/context-layer/scripts/verus.sh`
- **Outcome:**
  - **Positive traces (4/4 accepted, 76 steps total, checking `TypeOK`, `Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded`, `HandoffKeeps`, `FaultKeeps`, and `TraceAccepted`):**
    - `pos_text_drafts_preempt_replace_fault`: ACCEPTED (26 steps, depth 27) — includes `m == max_len` speculative completion with `len(r2) = 7`.
    - `pos_hybrid_snapshots_fault`: ACCEPTED (20 steps, depth 21) — `Append` + `Overwrite` snapshots, copy-on-write, `Fault` before vs after `Forward`, rejected draft live rollback.
    - `pos_window_and_content`: ACCEPTED (15 steps, depth 16) — sliding-window eviction + `Reclaim` + `by_content` cross-prefix deduplication.
    - `pos_multi_group_handoff`: ACCEPTED (15 steps, depth 16) — waiting and running `Move` across two groups with shared dedup, private copy, and post-move commit.
  - **Negative tampered traces (5/5 explicitly rejected by TLC at exact violated step):**
    - `neg_window_early_drop`: REJECTED at step 4 (`Commit`).
    - `neg_reclaim_held`: REJECTED at step 9 (`Reclaim`).
    - `neg_fault_keep_overwritten`: REJECTED at step 10 (`Fault`).
    - `neg_commit_rejected_draft`: REJECTED at step 12 (`Commit`).
    - `neg_move_drops_progress`: REJECTED at step 12 (`Move`).
  - **Verus (`scripts/verus.sh`):** `verification results:: 267 verified, 0 errors` (`artifacts/verification/context-layer/verus-contexts.log`).
  - **Artifacts:** `artifacts/verification/context-layer/trace-alignment/summary.json` and per-scenario TLC logs under `artifacts/verification/context-layer/trace-alignment/runs/*/TraceRun.log`.

## 9. In-place Verus verification, bidirectional TLC → Rust replay (`tlc_drive.py`), and dual-side Rust hazards (`rust_hazards.py`), 2026-11-26

- **Scope:**
  1. **In-place Verus proof:** `tools/verification/context-layer/verus/` was deleted; shipped `core/src/contexts.rs` (`Contexts` implementing `Machine`) is now verified directly in place via `scripts/verus.sh` (**549 verified, 0 errors**, zero `assume`/`admit`/`external_body`/`unsafe`/`serde`, 1-to-1 TLA+ action `spec fn`s matching `model/Contexts.tla`, unbounded C1–C8 safety proved).
  2. **Bidirectional TLC → Rust replay (`scripts/tlc_drive.py`):** generates genuine TLC `-simulate` behaviours (`30 traces × depth 35` per config, `SYMMETRY` stripped for simulation startup while preserving `Spec`, all `CONSTANTS`, all `INVARIANTS`, and both `PROPERTIES`) across all 6 design configs (`MC_Text`, `MC_Hybrid`, `MC_Window`, `MC_Content`, `MC_Handoff`, `MC_Groups`), compiles an isolated minimal `evoserve_core` crate (`collections`, `machine`, `contexts`) in a temp dir with `rustc --edition=2024 -C panic=abort` against cached `vstd`/`verus_builtin`/`verus_builtin_macros` rlibs, drives shipped `Contexts` step-by-step via `Machine::take` / `drain`, and asserts item-for-item `Vec<Output>` agreement, full post-state agreement (including live block-ID bijection and exact slot-by-slot `bval`), `Contexts::check().is_ok()`, and C1–C8 at every step.
  3. **Dual-side Rust hazards (`scripts/rust_hazards.py`):** tests the unmutated baseline (all C1–C8 workloads + Verus single-function baseline on `Contexts::commit_install_running`) and all 11 hazards from `suite.sh` via exact verbatim guard mutations (`count == 1`) in a temporary copy of shipped `core/src/contexts.rs` (10 direct `rustc` runtime exec-guard mutations plus `KeepLive` verified via both Verus falsification of `Contexts::commit_install_running`, verbatim sibling guard check in `backends/engine/src/runner/step/speculation.rs`, and coupled runtime counterexample).
  4. **Suite integration (`scripts/suite.sh`):** added `verus`, `trace`, `bidirectional`, and `rust-hazards` targets to default `parts` alongside `design`, `hazards`, and `witnesses`.
- **Commands:**
  - `tools/verification/context-layer/scripts/suite.sh bidirectional rust-hazards`
  - `.venv/bin/python -m ruff check --ignore E501 tools/verification/context-layer/scripts/tlc_drive.py tools/verification/context-layer/scripts/rust_hazards.py`
  - `git diff --check tools/verification/context-layer/`
- **Outcome:**
  - **Bidirectional TLC → Rust (`tlc_drive.py` — 6/6 configs `ok`, 180 traces, 3,908 steps, all 9/9 `Contexts.tla` actions covered, 0 mismatches):**
    - `MC_Content`: 30 traces, 527 steps, 5 actions (`Admit,Commit,Forward,Pick,Reclaim`), 0 mismatches
    - `MC_Groups`: 30 traces, 675 steps, 6 actions (`Admit,Commit,Forward,Move,Pick,Reclaim`), 0 mismatches
    - `MC_Handoff`: 30 traces, 372 steps, 7 actions (`Admit,Commit,Fault,Forward,Move,Pick,Reclaim`), 0 mismatches
    - `MC_Hybrid`: 30 traces, 710 steps, 7 actions (`Admit,Commit,Fault,Forward,Pick,Preempt,Reclaim`), 0 mismatches
    - `MC_Text`: 30 traces, 695 steps, 8 actions (`Admit,Commit,Fault,Forward,Pick,Preempt,Reclaim,Replace`), 0 mismatches
    - `MC_Window`: 30 traces, 929 steps, 7 actions (`Admit,Commit,Fault,Forward,Pick,Preempt,Reclaim`), 0 mismatches
  - **Dual-side Rust hazards (`rust_hazards.py` — baseline + Verus baseline + sibling guard + 11/11 hazards `ok`):**
    - `ok    engine-guards context-layer: 1 sibling speculation.rs guard verified verbatim`
    - `ok    rust-baseline context-layer-verus(Contexts::commit_install_running): verified (0 errors)`
    - `ok    rust-baseline context-layer: all safety properties hold`
    - `ok    rust-hazard context-layer CommitAll: Coherent`
    - ``ok    rust-hazard context-layer KeepLive: Coherent (runtime + Verus Contexts::commit_install_running rejected; backends/engine/src/runner/step/speculation.rs (`place_rows_` settle-to-`last`))``
    - `ok    rust-hazard context-layer SnapshotDraft: Snapshotted`
    - `ok    rust-hazard context-layer ReclaimHeld: Retained`
    - `ok    rust-hazard context-layer WindowEarly: Retained`
    - `ok    rust-hazard context-layer MapDeepest: Coherent`
    - `ok    rust-hazard context-layer FaultKeep: Coherent`
    - `ok    rust-hazard context-layer Versionless: Keyed`
    - `ok    rust-hazard context-layer PreemptStep: Isolated`
    - `ok    rust-hazard context-layer MoveAppended: HandoffKeeps`
    - `ok    rust-hazard context-layer FaultReleases: FaultKeeps`
  - **Total elapsed (`suite.sh bidirectional rust-hazards`):** `SUITE_RC=0` in 45s (`ruff check` passed with 0 diagnostics).

## 10. `Filled` and `Windowed`, their hazards, and a window that passes a running request's block, 2026-11-30

- **Model:** the positions-only `Contexts` with two hazards of `Commit`: `KeepFilled` (a commit leaves the private blocks the kept positions fill private) and `WindowLate` (a commit keeps holding the blocks the window passed). `ContextSafety` gains `Filled` (C13: an `own` cell of a running request lies past its committed positions, `k * B > n`) and `Windowed` (C14: a held cell of a running request's appended context is one its window still reads), each checked in every configuration; `core/src/contexts/spec.rs` states both in `req_inv`. `MC_Window`'s window goes from two positions to one: with blocks of two positions and records of at most five tokens, a request runs with at most three committed positions, where a window of two passes no block, so `Windowed` and the drop of a running request's passed blocks were vacuous there; a window of one passes block 1 from three committed positions on. Commands: `TLA_TOOLS=/workspace/dev/tools/tla timeout 5400 scripts/suite.sh design hazards` (logs in `artifacts/verification/context-layer/suite/`), then `scripts/tlc.sh MC_Window` with the window of one, alone and with `HAZARDS=WindowEarly`, `HAZARDS=WindowLate`, `ONLY=NoWindow`, `ONLY=NoHit` (logs in `artifacts/verification/context-layer/window-one/`).
- **Prediction:** recorded after the runs started, not before them: every configuration completes with no violation; `KeepFilled` violates `Filled` on `MC_Text` and `WindowLate` violates `Windowed` on `MC_Window`; every earlier hazard still violates the property `suite.sh` states for it.
- **Outcome:** `KeepFilled` violates `Filled` in 6 states. `WindowLate` on `MC_Window` with the window of two completed with no violation (4,337,878 distinct states), the hazard idle as the model states, which led to the window of one; there it violates `Windowed` in 14 states. Every earlier hazard reports its stated property (20 of 20; `WindowEarly` `Retained` in 14 states with the window of two, 10 with the window of one), and `NoWindow` (14 states) and `NoHit` (12) are still reached on `MC_Window`. Complete searches with no violation: `MC_Content` (165,297 generated, 28,782 distinct, depth 45, 7 s), `MC_Handoff` (17,193,627 / 2,439,449, depth 39, 2 min 14 s), `MC_Window` with the window of two (34,664,825 / 4,337,878, depth 62, 5 min 45 s; superseded), `MC_Window` with the window of one (47,388,805 / 5,572,438, depth 62, 15 min 12 s on 12 workers), `MC_Groups` (665,257,203 / 64,074,329, depth 46, 1 h 26 min on 24 workers). INCONCLUSIVE, stopped at the suite's 90-minute bound with no violation found: `MC_Text` (97,036,807 distinct states, BFS depth 29, 31,034,252 on the queue), `MC_Hybrid` (72,400,051, depth 33, 15,307,953 queued), `MC_Mtp` (49,123,104, depth 37, 7,431,501 queued). An exploratory search of `MC_Window` with records of six tokens and the window of two was stopped at 11,217,569 distinct states (depth 49) in favour of the window of one; under it, `WindowLate` violated `Windowed` in 18 states. The TLAPS proof in `proof/` states the earlier block-based model and covers neither property.

## 11. Unbounded TLAPS proof of the positions-only model with `Filled` and `Windowed`, 2026-11-30

- **Model:** the positions-only `Contexts` of entry 10 with `KeepFilled` and `WindowLate`, and `ContextSafety` with `Filled` and `Windowed`. `proof/` states `IndInv` for this model (`ContextInductive.tla`) and proves `Spec => []IndInv`, `Spec => []Safety` (`Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Placement`, `Reserved`, `Published`, `Released`, `Filled`, `Windowed`), `Spec => HandoffKeeps`, `Spec => FaultKeeps`, and `Spec => Recorded` under `Assumptions == Design /\ Sizes`. `Sizes` states `Ahead`, `After` and `MaxForgets`, that `Contexts` is finite (so the largest `ahead` exists), and the declaration rules: an overwritten context declares no `ahead`, `after` or `content`, and a `content` context no `after`. `Filled` and `Windowed` are conjuncts of `IndInv` as stated. Command: `EVOSERVE_TOOLS_DIR=/workspace/dev/tools TLAPS_THREADS=16 tools/verification/context-layer/scripts/prove.sh` (logs in `proof/<module>.log`).
- **Prediction:** none recorded; a proof run proves or fails each obligation.
- **Outcome:** `PROVE_RC=0`, 6,479/6,479 obligations proved, none omitted: `ContextProof` 1,795, `ContextStep1` 1,623, `ContextStep2` 1,255, `ContextStep3` 1,340, `ContextStep` 466.

## 12. The shipped positions-only `Contexts` against the model, 2026-11-30

- **Model and code:** the model of entries 10 and 11 with smaller bounds where a complete search otherwise ran for hours: `MC_Text` reuses no slot (`MaxForgets = 0`), `MC_Hybrid` preempts nothing (`MaxPreempts = 0`), and `MC_Mtp` loses no step (`MaxFaults = 0`); `ForgetRunning` and `NoReused` move to `MC_Mtp`, which reuses a slot. The shipped `core/src/contexts/` (`Contexts` implementing `Machine`, every operation verified in place) and its drivers: `core/tests/trace_alignment.rs` with `model/ContextsTrace.tla` and `scripts/trace.py`, `scripts/tlc_drive.py`, `scripts/rust_hazards.py`. Commands: `EVOSERVE_TOOLS_DIR=/workspace/dev/tools VERUS_THREADS=16 tools/verification/scripts/verus_core.sh`; `TLC_WORKERS=16 TLC_HEAP=32g scripts/tlc.sh MC_Text|MC_Hybrid|MC_Mtp` (logs in `artifacts/verification/context-layer/design/`); `scripts/suite.sh hazards witnesses` (logs in `artifacts/verification/context-layer/hw2/`); `PYTHON=.venv/bin/python scripts/suite.sh verus trace bidirectional rust-hazards` (logs in `artifacts/verification/context-layer/suite-final/` and `suite-py/`); `cargo test -p evoserve-core`.
- **Prediction:** none recorded before the runs.
- **Outcome:**
  - Verus: the whole crate `verification results:: 2819 verified, 0 errors` (4 min 41 s, 16 threads); `scripts/verus.sh`, the 11 modules of `core/src/contexts/`, 357 verified, 0 errors; no `assume`, `admit`, `external_body`, `unsafe` or `serde`.
  - TLC, complete searches with no violation: `MC_Mtp` (119,447,181 generated, 13,716,441 distinct, depth 54, 10 min 56 s on 16 workers), `MC_Hybrid` (670,040,131 / 75,018,865, depth 59, 1 h 3 min on 16 workers), `MC_Content`, `MC_Handoff`, `MC_Window` and `MC_Groups` are those of entry 10. INCONCLUSIVE: `MC_Text` was stopped after 3 h 4 min on 16 workers with no violation found (2,405,724,866 generated, 295,776,498 distinct, BFS depth 39, 28,472,213 states on the queue, which shrank by about 0.7 million every 15 minutes, too slowly to finish within its 4-hour bound). Hazards and witnesses: 47/47 `ok` (each of the 22 hazards violates its stated property, each of the 25 witnesses is reached).
  - Rust → TLC: 5/5 positive traces accepted (144 inputs), 9/9 tampered traces rejected at the tampered input.
  - TLC → Rust: 2,000 behaviours of depth 60 per configuration, 0 mismatches: `MC_Text` 45,792 steps, `MC_Hybrid` 40,002, `MC_Window` 39,826, `MC_Content` 31,902, `MC_Handoff` 23,133, `MC_Groups` 39,548, `MC_Mtp` 57,379.
  - Rust-side hazards: the baseline holds (13 workloads; Verus on the 11 modules, 357 verified, 0 errors; the engine's state-frame settle verified verbatim), and each of the 22 hazards breaks its stated property: by a runtime workload for `ReclaimHeld`, `WindowEarly`, `MapDeepest`, `Versionless`, `PreemptStep`, `MoveAppended`, `FaultReleases`, `ReserveLanded`, `DiscardKeeps`, `ForwardUnplaced`, `ForgetRunning`, `AheadUnreserved`, `AheadKept`, `KeyShort`, `KeepFilled`, `WindowLate`, and by Verus rejecting the mutated operation for `CommitAll`, `KeepLive`, `SnapshotDraft`, `FaultKeep`, `WithdrawRan`, `ShortPlaced`.
  - `cargo test -p evoserve-core`: 162 passed, 0 failed, including the 10,000-commit footprint test.

## 13. `Discard` of a waiting or idle request, 2026-11-30

- **Model and code:** `Discard(r)` is enabled for a waiting or running request whatever steps it has in flight (it required a running request with a step in flight), so that a request whose committed token met a stop fact, or that is cancelled, between steps or before its admission, ends in the context layer. `spec_discard` and the shipped `Contexts::discard` follow; `pick`, `withdraw`, `discard` and `forget` additionally guarantee that an enabled input is accepted (`spec_*_enabled ==> spec_*`), which the serving machine relies on.
- **Prediction:** none recorded before the runs.
- **Outcome:**
  - TLAPS: 6,479/6,479 obligations proved (`ContextProof` 1,795, `ContextStep1` 1,623, `ContextStep2` 1,255, `ContextStep3` 1,340, `ContextStep` 466).
  - Verus: `scripts/verus.sh`, 357 verified, 0 errors.
  - Hazards and witnesses (4 TLC runs of 4 workers at a time): all 22 hazards violate the property stated for them; all 25 witnesses are violated.
  - Rust -> TLC: 5/5 positive traces accepted (144 inputs), 9/9 tampered traces rejected.
  - TLC -> Rust: 2,000 behaviours per configuration, 0 mismatches. Behaviours are shorter than in entry 12 (`MC_Text` 12,893 steps, `MC_Hybrid` 10,226, `MC_Window` 9,839, `MC_Content` 9,410, `MC_Handoff` 6,428, `MC_Groups` 12,810, `MC_Mtp` 19,310), because a request now ends by `Discard` in most states.
  - The complete design searches (`suite.sh design`) were not rerun.

## 14. Inputs of a prompt keyed into the chain, 2026-11-30

- **Model and code:** the model is unchanged: its tokens are abstract, so a prompt whose input rows stand in the record as their identities is a record like any other, and the TLAPS proof of entry 13 covers it. `MC_Inputs` searches such prompts (two requests whose texts are the same and whose inputs differ, a context keyed by prefix and one keyed by content, `MaxForgets = 1`, `MaxPreempts = 1`). Hazard `RowsUnkeyed` is a definition override of `BlockKey` in that configuration (`InputBlockKey`): a key over the prompt's placeholder tokens instead of the rows' identities. The shipped layer chains each block with the words of every `Placeholder` that lies in it (where its rows start in the block, the first of them, how many, the input's digest: `keys::spec_rows`); a block with no input row chains its tokens alone, so the digests of text-only records are unchanged.
- **Prediction:** `MC_Inputs` holds every invariant; `RowsUnkeyed` violates `Keyed` (the first published block's content is not that of its key) and, searched against `Coherent` alone, a request with the other input maps the first request's block.
- **Outcome:**
  - `MC_Inputs`: 19,819,053 states generated, 2,256,245 distinct, depth 49, no violation (2 min, 8 workers).
  - `HAZARDS=RowsUnkeyed`: `Keyed` violated after `Admit`, `Pick`, `Placed`, `Forward`, `Commit` of `r1`; with `ONLY=Coherent`: `Coherent` violated at `Admit("r2")`, which maps `r1`'s block of input `x` under the masked key.
  - Witnesses `NoHit` (a reused slot maps the block of its input's rows it published) and `NoReused` are reached.
  - Logs: `artifacts/ownership/core-serving-rows/tlc/`.

## 15. The isolation key: `SaltIsolated`, 2026-11-30

- **Model and code:** each request slot names an isolation key (`Salt`: an adapter's identity, a client's cache salt), and every key carries it as a fifth component (`BlockKey(v, c, x, s, k)`, `SnapKey(v, c, x, s, d)` with `x = Salt[r]`); what a key names (`KeyContent`) depends on its first four components, so `Keyed` is unchanged. New invariant C15 `SaltIsolated`: every shared block a request holds is named under its own isolation key. Hazard `Saltless`: keys leave the isolation key out. New configuration `MC_Tenants`: the hybrid declaration, two requests of the same prompt under different isolation keys, a slot reused by the first client. Every other configuration gives all its requests one isolation key. TLAPS: `IsoInv` gains `SaltIsolated` (per request `SaltI` in `IsoI`), proved for every action. The shipped layer chains each request's record from the root of its salt (`keys::spec_chain_root(salt)`; a `content` block's tokens and rows chained from the same root), `Input::AddRequest` and `serving::Arrival` carry the salt, and `Contexts::salt_isolated` (C15 for the blocks of appended contexts) follows from `content_inv`. The drivers carry the salt: `tlc_drive.py` replays `MC_Tenants` too, `rust_hazards.py` has the `Saltless` mutation (the chain root without the salt) and a `tenants` workload, `trace.py` states the empty salt of the exported runs. Commands: `scripts/tlc.sh MC_Tenants` (alone and with `HAZARDS=Saltless`, `ONLY=NoHit|NoSnapshotHit|NoReused`), hazards and witnesses 4 runs of 4 workers at a time, `TLAPS_THREADS=16 scripts/prove.sh`, design searches one at a time with 16 workers, `scripts/tlc_drive.py`, `scripts/trace.py`, `scripts/rust_hazards.py`, `tools/verification/scripts/verus_core.sh`, `cargo test -p evoserve-core`. Logs in `artifacts/ownership/core-contexts-ext/`.
- **Prediction:** every configuration completes with no violation and with the distinct states of its earlier search (one isolation key changes no behaviour); `Saltless` violates `SaltIsolated` at the first block a request publishes and holds, since that key carries no isolation key.
- **Outcome:**
  - TLAPS: `PROVE_RC=0`, 6,548/6,548 obligations proved: `ContextProof` 1,808, `ContextStep1` 1,636, `ContextStep2` 1,286, `ContextStep3` 1,352, `ContextStep` 466.
  - TLC, complete with no violation: `MC_Tenants` 20,790,493 generated, 2,663,053 distinct, depth 45 (2 min, 8 workers); `MC_Content` 28,782 distinct, `MC_Handoff` 2,439,449, `MC_Mtp` 13,731,161, `MC_Window` 5,572,438 (the same distinct states as entries 10 and 12); `MC_Inputs` 2,256,245 distinct (as entry 14).
  - Hazards and witnesses: 51/51 `ok` (23 hazards, 28 witnesses); `Saltless` violates `SaltIsolated` in 6 states (`Commit("r1")` holds its published block under a key with no isolation key); on `MC_Tenants` `NoHit`, `NoSnapshotHit` and `NoReused` are reached by the first client's reused slot. On `MC_Inputs`, `RowsUnkeyed` still violates `Keyed` (and `Coherent` alone at `Admit("r2")`), `NoHit` and `NoReused` are reached.
  - TLC -> Rust: 2,000 behaviours per configuration, 8 configurations including `MC_Tenants` (19,329 steps), 0 mismatches. Rust -> TLC: 5/5 positive traces accepted (144 inputs), 9/9 tampered rejected.
  - Rust-side hazards: baseline holds (14 workloads); each of the 23 hazards breaks its stated property, `Saltless` by the `tenants` workload (`SaltIsolated`). The engine sibling guard of `KeepLive` reports 0 occurrences of its snippet in `backends/engine/src/runner/step/execute.rs`, as on `main` before this change.
  - Verus: the 11 modules of `core/src/contexts/` 368 verified, 0 errors; the whole crate 3,768 verified, 0 errors.

## 16. A change of declaration from the serving machine (`Replace`), 2026-11-30

- **Model and code:** `Replace` gains hazard `ReplaceInFlight` (a declaration changes while steps are in flight) and marks each waiting or running request whose record grew past its prompt (`"replaced" \o r`); `Admit` of a marked request is the witness `NoReplacedAdmitted` (a request that generated under the old declaration is admitted under the new one). Configuration `MC_Replace`: the hybrid declaration, two requests whose prompts share a block, one step in flight, one preemption and a second version. The shipped `Contexts::replace` is accepted whenever it is enabled (`spec_replace_enabled`, with the query `Contexts::replaceable`); the serving machine's `Input::Replace` refuses unless nothing is pending, reserved or on the device and `Contexts` takes the replacement, preempts every running request through its verified preemption, then replaces (`serving/ops.rs`, `lemma_replaced`: a preempted, ended or free slot keeps its agreements under the new declaration's tables). The other configurations declare one version (`Replace` disabled, and the new mark is reached only after it), so their searches are unchanged; `MC_Text`'s was not rerun.
- **Prediction:** none recorded before the runs.
- **Outcome:**
  - TLAPS (`prove.sh`): 6,482/6,482 obligations proved (`ContextProof` 1,795, `ContextStep1` 1,623, `ContextStep2` 1,255, `ContextStep3` 1,343, `ContextStep` 466).
  - TLC `MC_Replace` (8 workers): complete, 327,383,162 states generated, 41,068,957 distinct, depth 63, 35 min 3 s, no violation.
  - Hazards on `MC_Replace`: `ReplaceInFlight` violates `Released` (a request replaced with a step in flight holds it while waiting), `Versionless` violates `Keyed`. Witnesses on `MC_Replace`: `NoReplaced`, `NoReplacedAdmitted` (`Admit`, two steps, `Replace`, `Admit` of the same request), `NoHit`, `NoSnapshotHit` reached.
  - Verus (`--verify-module contexts::ops_basic contexts::machine serving::ops`): 156 verified, 0 errors.
  - Logs: `artifacts/ownership/core-replace-fault/tlc/MC_Replace*`, `artifacts/ownership/core-replace-fault/tlaps/replace-prove.out`.
