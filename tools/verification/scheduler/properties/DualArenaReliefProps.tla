------------------------ MODULE DualArenaReliefProps ------------------------
(***************************************************************************)
(* Properties and reachability witnesses of `DualArenaRelief`:             *)
(*                                                                         *)
(*   - `DualArenaReliefIsolation`: an `rw` shortage never evicts `ro`      *)
(*     cached blocks and never credits `ro` evictions toward `rw` room.    *)
(*   - `NoZeroPagePreemption`: no candidate with `heldRw = 0` is ever      *)
(*     preempted.                                                          *)
(*   - `NoZeroPlacedBusySpin`: `withheldDue` is never TRUE while zero rows *)
(*     of the open answer are placed (`openPlaced = 0`).                   *)
(*   - `DecodeProgress`: under `FairSpec`, every decode continuation       *)
(*     reaches `"done"` even while growing prefills repeatedly hit         *)
(*     shortage before `GrowthArrives`.                                    *)
(***************************************************************************)
EXTENDS DualArenaRelief

TypeOK ==
    /\ rwFree \in 0..RwUnits
    /\ roCached \in 0..RoUnits
    /\ heldRw \in [Reqs -> 0..RwUnits]
    /\ st \in [Reqs -> {"ready", "short_wait", "preempted", "done"}]
    /\ growing \in BOOLEAN
    /\ openPlaced \in 0..2
    /\ openUnplaced \in 0..2
    /\ withheldDue \in BOOLEAN
    /\ badRoEvict \in BOOLEAN
    /\ badRoCredit \in BOOLEAN
    /\ badZeroPreempt \in BOOLEAN
    /\ badZeroSpin \in BOOLEAN
    /\ didPreempt \in BOOLEAN
    /\ didParkAndWake \in BOOLEAN

DualArenaReliefIsolation ==
    /\ ~badRoEvict
    /\ ~badRoCredit
    /\ roCached = RoCachedInit

NoZeroPagePreemption == ~badZeroPreempt

NoZeroPlacedBusySpin ==
    /\ ~badZeroSpin
    /\ (openPlaced = 0 => ~withheldDue)

Safety ==
    /\ DualArenaReliefIsolation
    /\ NoZeroPagePreemption
    /\ NoZeroPlacedBusySpin

\* Symmetry-free liveness under `FairSpec` (`Progress` alias for `LIVE=1 tlc.sh`).
DecodeProgress == \A r \in Reqs : IsDecode[r] => <>(st[r] = "done")
Progress == DecodeProgress

\* Reachability witnesses (each violated under the design).
NoDualPreempt == ~didPreempt
NoParkAndWake == ~didParkAndWake
NoWithheldDue == ~withheldDue
NoDecodeDone == \E r \in Reqs : IsDecode[r] /\ st[r] # "done"
=============================================================================
