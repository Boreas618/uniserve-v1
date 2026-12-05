------------------------ MODULE RequestEventsLiveness ------------------------
(***************************************************************************)
(* Progress of `RequestEvents` under weak fairness of every engine's       *)
(* progress and of the consumer's own steps; drains, losses, execs,        *)
(* keep-alive expiries and cancellations are the environment's, bounded by *)
(* the configuration and never forced.                                     *)
(***************************************************************************)
EXTENDS RequestEventsSafety

FairSpec ==
    /\ Spec
    /\ WF_vars(ConsumerStep)
    /\ \A l \in 1..LifeBound : WF_vars(l \in DOMAIN lives /\ EngineStep(l))

\* E7: every request eventually ends.
E7_RequestEnds == <>(cons.term # NONE)
=============================================================================
