------------------------------ MODULE Sanitizer ------------------------------
(***************************************************************************)
(* Formal TLA+ model of `core/src/updater/sanitizer.rs` (`SanitizerMachine` *)
(* and `may_skip_calibration`), covering startup weight publication,       *)
(* overlapped early cross-epoch sanitization, `settle_warm` ordering,      *)
(* `Parked` / promotion gating, `HoldSanitizer` / `ReleaseHold` exclusion, *)
(* single-child concurrency, generation-resolution fencing, and sound lazy *)
(* `B/2` self-calibration skip.                                            *)
(*                                                                         *)
(* All 7 hazards switch off one production guard by name (`Hazards`):      *)
(*   - `ColdStartSpawnsSanitizer`         -> `NoColdStartEarlySanitizer`   *)
(*   - `EarlySanitizerUnpublishedWeights` -> `EarlySanitizerNeedsPublishedWeights` *)
(*   - `EarlySanitizerPastSettle`         -> `NoEarlySanitizerPastSettle`  *)
(*   - `PromoteUnsanitizedTarget`         -> `NoUnsanitizedTargetParked`   *)
(*   - `ConcurrentSanitizerRuns`          -> `AtMostOneSanitizerRun`       *)
(*   - `SanitizerWhileHeld`               -> `NoSanitizerWhileHeld`        *)
(*   - `LazySkipOnNonZeroDiff`            -> `SoundLazyCalibrationSkip`    *)
(***************************************************************************)
EXTENDS Naturals

CONSTANT Hazards

StartKinds == {"cold", "epoch_early", "epoch_serial"}
StartupPhases == {"loading", "weights_published", "settled_warm", "parked", "failed"}
EarlyStatuses == {"none", "running", "passed", "refused"}
RuntimeStates == {"idle", "running", "holding", "held", "closed"}
RunKinds == {"none", "verify", "succeed", "publish"}

VARIABLES
    startKind,          \* "cold" | "epoch_early" | "epoch_serial"
    startupPhase,       \* StartupPhases
    earlyStatus,        \* EarlyStatuses
    targetSanitized,    \* BOOLEAN
    runtime,            \* RuntimeStates
    runKind,            \* RunKinds
    activeChildren,     \* Nat (0 or 1 in design; 2 reachable under ConcurrentSanitizerRuns)
    resolving,          \* BOOLEAN (candidate generation commit/discard in flight)
    published,          \* BOOLEAN (Gen 0 GoldenRef published on host storage)
    skipChecked,        \* BOOLEAN (whether a lazy B/2 skip decision occurred)
    skipSound,          \* BOOLEAN (whether every lazy B/2 skip satisfied exact-zero & hard gates)
    ranCalibration,     \* BOOLEAN (witness helper: non-zero diff triggered B/2 calibration)
    verifiesDone        \* Nat (witness helper: multi-generation verification runs)

vars == <<startKind, startupPhase, earlyStatus, targetSanitized, runtime, runKind,
          activeChildren, resolving, published, skipChecked, skipSound,
          ranCalibration, verifiesDone>>

Init ==
    /\ startKind \in StartKinds
    /\ startupPhase = "loading"
    /\ earlyStatus = "none"
    /\ targetSanitized = FALSE
    /\ runtime = "idle"
    /\ runKind = "none"
    /\ activeChildren = 0
    /\ resolving = FALSE
    /\ published = FALSE
    /\ skipChecked = FALSE
    /\ skipSound = TRUE
    /\ ranCalibration = FALSE
    /\ verifiesDone = 0

\* 1. Local ranks finish publishing weights (`store.finish()`).
WeightsPublished ==
    /\ startupPhase = "loading"
    /\ startupPhase' = "weights_published"
    /\ UNCHANGED <<startKind, earlyStatus, targetSanitized, runtime, runKind,
                   activeChildren, resolving, published, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 2. Overlapped early cross-epoch sanitizer starts after weight publication.
BeginEarlySanitizer ==
    /\ earlyStatus = "none"
    /\ runtime = "idle"
    /\ (startKind = "epoch_early" \/ ("ColdStartSpawnsSanitizer" \in Hazards /\ startKind = "cold"))
    /\ (startupPhase = "weights_published"
        \/ ("EarlySanitizerUnpublishedWeights" \in Hazards /\ startupPhase = "loading"))
    /\ earlyStatus' = "running"
    /\ runtime' = "running"
    /\ runKind' = "succeed"
    /\ activeChildren' = activeChildren + 1
    /\ UNCHANGED <<startKind, startupPhase, targetSanitized, resolving, published,
                   skipChecked, skipSound, ranCalibration, verifiesDone>>

\* 3. Overlapped early cross-epoch sanitizer completes orderly userspace teardown.
FinishEarlySanitizer ==
    /\ earlyStatus = "running"
    /\ \E passed \in BOOLEAN, pub \in BOOLEAN :
         /\ earlyStatus' = IF passed THEN "passed" ELSE "refused"
         /\ targetSanitized' = (targetSanitized \/ passed)
         /\ published' = (published \/ pub)
         /\ runtime' = IF runtime = "holding" THEN "held" ELSE "idle"
         /\ runKind' = "none"
         /\ activeChildren' = IF activeChildren > 0 THEN activeChildren - 1 ELSE 0
    /\ UNCHANGED <<startKind, startupPhase, resolving, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 4. Engine enters `epoch::settle_warm`.
BeginSettleWarm ==
    /\ startupPhase = "weights_published"
    /\ ((earlyStatus # "running" /\ activeChildren = 0)
        \/ "EarlySanitizerPastSettle" \in Hazards)
    /\ startupPhase' = "settled_warm"
    /\ UNCHANGED <<startKind, earlyStatus, targetSanitized, runtime, runKind,
                   activeChildren, resolving, published, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 5. Engine reports `Parked` (making an epoch target eligible for promotion).
MarkParked ==
    /\ startupPhase = "settled_warm"
    /\ (earlyStatus # "running" \/ "EarlySanitizerPastSettle" \in Hazards)
    /\ ((startKind = "cold" \/ targetSanitized)
        \/ "PromoteUnsanitizedTarget" \in Hazards)
    /\ startupPhase' = "parked"
    /\ UNCHANGED <<startKind, earlyStatus, targetSanitized, runtime, runKind,
                   activeChildren, resolving, published, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 6. Startup fails before reaching `Parked`.
MarkStartFailed ==
    /\ startupPhase \in {"loading", "weights_published", "settled_warm"}
    /\ startupPhase' = "failed"
    /\ UNCHANGED <<startKind, earlyStatus, targetSanitized, runtime, runKind,
                   activeChildren, resolving, published, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 7. On-demand sanitizer run (`verify`, `succeed`, `publish`).
BeginRun ==
    /\ \E k \in {"verify", "succeed", "publish"} :
         /\ (k = "verify" => (~resolving /\ verifiesDone < 2))
         /\ (runtime = "idle"
             \/ ("ConcurrentSanitizerRuns" \in Hazards /\ runtime = "running" /\ activeChildren < 2)
             \/ ("SanitizerWhileHeld" \in Hazards /\ runtime \in {"held", "holding"} /\ activeChildren < 2))
         /\ runtime' = IF runtime \in {"held", "holding"} THEN runtime ELSE "running"
         /\ runKind' = k
         /\ activeChildren' = activeChildren + 1
    /\ UNCHANGED <<startKind, startupPhase, earlyStatus, targetSanitized, resolving,
                   published, skipChecked, skipSound, ranCalibration, verifiesDone>>

\* 8. On-demand sanitizer child completes orderly userspace teardown.
FinishRun ==
    /\ activeChildren > 0
    /\ earlyStatus # "running"
    /\ \E passed \in BOOLEAN, pub \in BOOLEAN :
         /\ targetSanitized' = (targetSanitized \/ (runKind = "succeed" /\ passed))
         /\ published' = (published \/ pub)
         /\ verifiesDone' = IF runKind = "verify" /\ verifiesDone < 2 THEN verifiesDone + 1 ELSE verifiesDone
         /\ activeChildren' = activeChildren - 1
         /\ runtime' = IF activeChildren - 1 > 0 THEN runtime
                       ELSE IF runtime = "holding" THEN "held"
                       ELSE IF runtime = "held" THEN "held"
                       ELSE "idle"
         /\ runKind' = IF activeChildren - 1 > 0 THEN runKind ELSE "none"
    /\ UNCHANGED <<startKind, startupPhase, earlyStatus, resolving,
                   skipChecked, skipSound, ranCalibration>>

\* 9. `HoldSanitizer { held: true }` requested by daemon updater.
RequestHold ==
    /\ runtime \in {"idle", "running"}
    /\ runtime' = IF runtime = "idle" THEN "held" ELSE "holding"
    /\ UNCHANGED <<startKind, startupPhase, earlyStatus, targetSanitized, runKind,
                   activeChildren, resolving, published, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 10. `HoldSanitizer { held: false }` released by daemon updater.
ReleaseHold ==
    /\ runtime \in {"held", "holding"}
    /\ runtime' = IF runtime = "held" THEN "idle" ELSE "running"
    /\ UNCHANGED <<startKind, startupPhase, earlyStatus, targetSanitized, runKind,
                   activeChildren, resolving, published, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 11. Candidate generation resolution fence (`BeginResolve` / `FinishResolve`).
ToggleResolve ==
    /\ resolving' = ~resolving
    /\ UNCHANGED <<startKind, startupPhase, earlyStatus, targetSanitized, runtime, runKind,
                   activeChildren, published, skipChecked, skipSound,
                   ranCalibration, verifiesDone>>

\* 12. Lazy `B/2` self-calibration skip decision (`may_skip_calibration`).
\* Sound iff `!reordered /\ dMaxZero /\ dMeanZero /\ flips = 0 /\ poison = 0 /\ nonFinite = 0 /\ ~mismatch /\ rows > 0`.
CheckLazyCalibrationSkip ==
    /\ activeChildren > 0
    /\ runKind \in {"verify", "succeed"}
    /\ \E reordered \in BOOLEAN, dMaxZero \in BOOLEAN, dMeanZero \in BOOLEAN,
          flipsZero \in BOOLEAN, hardGatesOk \in BOOLEAN, rowsPos \in BOOLEAN :
         LET sound == ~reordered /\ dMaxZero /\ dMeanZero /\ flipsZero /\ hardGatesOk /\ rowsPos
             skipped == IF "LazySkipOnNonZeroDiff" \in Hazards
                        THEN hardGatesOk /\ rowsPos /\ flipsZero
                        ELSE sound
         IN /\ skipChecked' = (skipChecked \/ skipped)
            /\ skipSound' = (skipSound /\ (skipped => sound))
            /\ ranCalibration' = (ranCalibration \/ ~skipped)
    /\ UNCHANGED <<startKind, startupPhase, earlyStatus, targetSanitized, runtime, runKind,
                   activeChildren, resolving, published, verifiesDone>>

\* 13. Permanent close (`Close`).
Close ==
    /\ runtime # "closed"
    /\ activeChildren = 0
    /\ earlyStatus' = IF earlyStatus = "running" THEN "refused" ELSE earlyStatus
    /\ runtime' = "closed"
    /\ runKind' = "none"
    /\ UNCHANGED <<startKind, startupPhase, targetSanitized, activeChildren, resolving,
                   published, skipChecked, skipSound, ranCalibration, verifiesDone>>

Next ==
    \/ WeightsPublished
    \/ BeginEarlySanitizer
    \/ FinishEarlySanitizer
    \/ BeginSettleWarm
    \/ MarkParked
    \/ MarkStartFailed
    \/ BeginRun
    \/ FinishRun
    \/ RequestHold
    \/ ReleaseHold
    \/ ToggleResolve
    \/ CheckLazyCalibrationSkip
    \/ Close

Spec == Init /\ [][Next]_vars

(***************************************************************************)
(* Type Invariant + 7 Core Safety Invariants (`core/src/updater/sanitizer.rs`) *)
(***************************************************************************)
TypeOK ==
    /\ startKind \in StartKinds
    /\ startupPhase \in StartupPhases
    /\ earlyStatus \in EarlyStatuses
    /\ targetSanitized \in BOOLEAN
    /\ runtime \in RuntimeStates
    /\ runKind \in RunKinds
    /\ activeChildren \in Nat
    /\ resolving \in BOOLEAN
    /\ published \in BOOLEAN
    /\ skipChecked \in BOOLEAN
    /\ skipSound \in BOOLEAN
    /\ ranCalibration \in BOOLEAN
    /\ verifiesDone \in Nat

NoColdStartEarlySanitizer ==
    startKind = "cold" => earlyStatus = "none"

EarlySanitizerNeedsPublishedWeights ==
    earlyStatus # "none" => startupPhase # "loading"

NoEarlySanitizerPastSettle ==
    startupPhase \in {"settled_warm", "parked"} => earlyStatus # "running"

NoUnsanitizedTargetParked ==
    (startKind # "cold" /\ startupPhase = "parked") => targetSanitized

AtMostOneSanitizerRun ==
    activeChildren <= 1

NoSanitizerWhileHeld ==
    runtime = "held" => activeChildren = 0

SoundLazyCalibrationSkip ==
    skipSound

(***************************************************************************)
(* Reachability Witnesses (each must be violated on the clean design)      *)
(***************************************************************************)
NoColdStartParked == ~(startKind = "cold" /\ startupPhase = "parked")
NoEarlyTargetParked == ~(startKind = "epoch_early" /\ earlyStatus = "passed" /\ startupPhase = "parked")
NoSerialTargetParked == ~(startKind = "epoch_serial" /\ targetSanitized /\ startupPhase = "parked")
NoHoldAfterActiveRun == ~(runtime = "held" /\ published)
NoLazyCalibrationSkip == ~skipChecked
NoNonZeroCalibrationRun == ~ranCalibration
NoMultiGenVerify == verifiesDone < 2

=============================================================================
