------------------------------ MODULE SchedProof ----------------------------
(***************************************************************************)
(* Top-level TLAPS safety theorem for `KvScheduler` under `Design` (all    *)
(* hazards off) and `Sizes` (well-formed constants): every reachable state *)
(* satisfies `Safety` (S1 `Reads`, `Writes`, `NoDefect`; S2 `Batched`      *)
(* including the custom-schedule stall watchdog bound; S3 `FullStale`,     *)
(* `NoFullLoop`; S4 `Stamps`; S5 `NoStoreLoop`) for any `Check`-passing    *)
(* schedule response.                                                      *)
(***************************************************************************)
EXTENDS SchedStepEnv, SchedStepPool, SchedStepInstall

THEOREM SchedNextInv == SchedIndInv /\ Next => SchedIndInv'
  BY StepStep, PickRefusedStep, PoolTakeStep, PoolDueStep, FinishStep, StampStep, EnvironmentStep
  DEF Next

THEOREM SchedSafe == Spec => []Safety
  <1>1. Init => SchedIndInv BY SchedInitInv
  <1>2. SchedIndInv /\ [Next]_vars => SchedIndInv'
    <2> SUFFICES ASSUME SchedIndInv, [Next]_vars PROVE SchedIndInv' OBVIOUS
    <2>1. CASE Next BY <2>1, SchedNextInv
    <2>2. CASE UNCHANGED vars BY <2>2 DEF vars, SchedIndInv
    <2> QED BY <2>1, <2>2
  <1>3. Spec => []SchedIndInv BY <1>1, <1>2, PTL DEF Spec
  <1>4. SchedIndInv => Safety BY SchedInvSafe
  <1> QED BY <1>3, <1>4, PTL
=============================================================================
