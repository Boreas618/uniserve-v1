-------------------------- MODULE RegistryLiveness --------------------------
(***************************************************************************)
(* Liveness properties of Registry (checked without symmetry in TLC).      *)
(*                                                                         *)
(* - EndCall(i) is weakly fair: every active call returns.                 *)
(* - EndStep is strongly fair: a step reaches a step boundary whenever     *)
(*   active calls reach a quiescent point (QuiescentCalls: the step loop   *)
(*   does not sustain an unbounded overlapping storm of invocations across *)
(*   multiple instances; for a single instance WF(EndCall) already gives   *)
(*   QuiescentCalls unconditionally).                                      *)
(* - Commit/Rollback and Switch/AbortPrepare are strongly fair: at step    *)
(*   boundaries, pending update transitions are not starved forever by     *)
(*   repeated BeginStep steps.                                             *)
(***************************************************************************)
EXTENDS RegistrySafety

FairSpec ==
    /\ Spec
    /\ \A i \in Instances : WF_vars(EndCall(i))
    /\ SF_vars(EndStep)
    /\ SF_vars(Commit \/ Rollback)
    /\ SF_vars(Switch \/ AbortPrepare)

QuiescentCalls == []<>(\A i \in Instances : ~inCall[i])

\* Every active call eventually returns (unconditional under WF(EndCall)).
CallEnds == \A i \in Instances : inCall[i] ~> ~inCall[i]

\* Every started step eventually reaches a step boundary (under QuiescentCalls).
StepEnds == QuiescentCalls => (stepActive ~> ~stepActive)

\* Every trial eventually commits or rolls back (under QuiescentCalls).
TrialDecides == QuiescentCalls => ((updatePhase = "trial") ~> (updatePhase = "idle"))

\* Every prepare eventually switches or aborts (under QuiescentCalls).
PrepareCompletes == QuiescentCalls => ((updatePhase = "preparing") ~> (updatePhase # "preparing"))
=============================================================================
