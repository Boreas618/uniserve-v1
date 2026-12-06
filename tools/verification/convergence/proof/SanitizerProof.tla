---------------------------- MODULE SanitizerProof ----------------------------
(***************************************************************************)
(* Unbounded TLAPS inductive safety proof of `Sanitizer.tla` under         *)
(* `Design == Hazards = {}`.                                               *)
(*                                                                         *)
(* Establishes:                                                            *)
(*   Spec => [](TypeOK                                                     *)
(*              /\ NoColdStartEarlySanitizer                               *)
(*              /\ EarlySanitizerNeedsPublishedWeights                     *)
(*              /\ NoEarlySanitizerPastSettle                              *)
(*              /\ NoUnsanitizedTargetParked                               *)
(*              /\ AtMostOneSanitizerRun                                   *)
(*              /\ NoSanitizerWhileHeld                                    *)
(*              /\ SoundLazyCalibrationSkip)                               *)
(***************************************************************************)
EXTENDS Sanitizer, TLAPS

Design == Hazards = {}

ASSUME Assumptions == Design

Safety ==
    /\ TypeOK
    /\ NoColdStartEarlySanitizer
    /\ EarlySanitizerNeedsPublishedWeights
    /\ NoEarlySanitizerPastSettle
    /\ NoUnsanitizedTargetParked
    /\ AtMostOneSanitizerRun
    /\ NoSanitizerWhileHeld
    /\ SoundLazyCalibrationSkip

CouplingInv ==
    /\ (activeChildren = 0 <=> runtime \in {"idle", "held", "closed"})
    /\ (activeChildren = 1 <=> runtime \in {"running", "holding"})
    /\ (earlyStatus = "running" => activeChildren = 1 /\ runtime \in {"running", "holding"})
    /\ (startKind # "epoch_early" => earlyStatus = "none")

IndInv == Safety /\ CouplingInv

(***************************************************************************)
(* Base case and safety projection.                                        *)
(***************************************************************************)

LEMMA InitImpliesIndInv == Init => IndInv
    BY DEF Init, IndInv, Safety, CouplingInv, TypeOK,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA IndInvImpliesSafety == IndInv => Safety
    BY DEF IndInv

(***************************************************************************)
(* Per-action inductive preservation lemmas.                               *)
(***************************************************************************)

LEMMA WeightsPublishedPreserves ==
    ASSUME IndInv, WeightsPublished
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, WeightsPublished,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA BeginEarlySanitizerPreserves ==
    ASSUME IndInv, BeginEarlySanitizer
    PROVE  IndInv'
    BY Assumptions DEF Design, IndInv, Safety, CouplingInv, TypeOK, BeginEarlySanitizer,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA FinishEarlySanitizerPreserves ==
    ASSUME IndInv, FinishEarlySanitizer
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, FinishEarlySanitizer,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA BeginSettleWarmPreserves ==
    ASSUME IndInv, BeginSettleWarm
    PROVE  IndInv'
    BY Assumptions DEF Design, IndInv, Safety, CouplingInv, TypeOK, BeginSettleWarm,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA MarkParkedPreserves ==
    ASSUME IndInv, MarkParked
    PROVE  IndInv'
    BY Assumptions DEF Design, IndInv, Safety, CouplingInv, TypeOK, MarkParked,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA MarkStartFailedPreserves ==
    ASSUME IndInv, MarkStartFailed
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, MarkStartFailed,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA BeginRunPreserves ==
    ASSUME IndInv, BeginRun
    PROVE  IndInv'
    BY Assumptions DEF Design, IndInv, Safety, CouplingInv, TypeOK, BeginRun,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA FinishRunPreserves ==
    ASSUME IndInv, FinishRun
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, FinishRun,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA RequestHoldPreserves ==
    ASSUME IndInv, RequestHold
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, RequestHold,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA ReleaseHoldPreserves ==
    ASSUME IndInv, ReleaseHold
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, ReleaseHold,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA ToggleResolvePreserves ==
    ASSUME IndInv, ToggleResolve
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, ToggleResolve,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA CheckLazyCalibrationSkipPreserves ==
    ASSUME IndInv, CheckLazyCalibrationSkip
    PROVE  IndInv'
    BY Assumptions DEF Design, IndInv, Safety, CouplingInv, TypeOK, CheckLazyCalibrationSkip,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA ClosePreserves ==
    ASSUME IndInv, Close
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, Close,
        StartKinds, StartupPhases, EarlyStatuses, RuntimeStates, RunKinds,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

LEMMA StutterPreserves ==
    ASSUME IndInv, UNCHANGED vars
    PROVE  IndInv'
    BY DEF IndInv, Safety, CouplingInv, TypeOK, vars,
        NoColdStartEarlySanitizer, EarlySanitizerNeedsPublishedWeights,
        NoEarlySanitizerPastSettle, NoUnsanitizedTargetParked,
        AtMostOneSanitizerRun, NoSanitizerWhileHeld, SoundLazyCalibrationSkip

(***************************************************************************)
(* Main safety theorem.                                                    *)
(***************************************************************************)

LEMMA NextPreserves ==
    ASSUME IndInv, [Next]_vars
    PROVE  IndInv'
    <1>1. CASE WeightsPublished
        BY <1>1, WeightsPublishedPreserves
    <1>2. CASE BeginEarlySanitizer
        BY <1>2, BeginEarlySanitizerPreserves
    <1>3. CASE FinishEarlySanitizer
        BY <1>3, FinishEarlySanitizerPreserves
    <1>4. CASE BeginSettleWarm
        BY <1>4, BeginSettleWarmPreserves
    <1>5. CASE MarkParked
        BY <1>5, MarkParkedPreserves
    <1>6. CASE MarkStartFailed
        BY <1>6, MarkStartFailedPreserves
    <1>7. CASE BeginRun
        BY <1>7, BeginRunPreserves
    <1>8. CASE FinishRun
        BY <1>8, FinishRunPreserves
    <1>9. CASE RequestHold
        BY <1>9, RequestHoldPreserves
    <1>10. CASE ReleaseHold
        BY <1>10, ReleaseHoldPreserves
    <1>11. CASE ToggleResolve
        BY <1>11, ToggleResolvePreserves
    <1>12. CASE CheckLazyCalibrationSkip
        BY <1>12, CheckLazyCalibrationSkipPreserves
    <1>13. CASE Close
        BY <1>13, ClosePreserves
    <1>14. CASE UNCHANGED vars
        BY <1>14, StutterPreserves
    <1> QED
        BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10,
           <1>11, <1>12, <1>13, <1>14 DEF Next

THEOREM SanitizerSafety == Spec => []Safety
    <1>1. Spec => []IndInv
        BY InitImpliesIndInv, NextPreserves, PTL DEF Spec
    <1> QED
        BY <1>1, IndInvImpliesSafety, PTL
=============================================================================
