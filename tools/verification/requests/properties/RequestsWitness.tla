-------------------------- MODULE RequestsWitness ---------------------------
(***************************************************************************)
(* Non-vacuity witnesses for Requests: TLC must violate each invariant.    *)
(***************************************************************************)
EXTENDS RequestsSafety

NoAdmitted == lastEvent # "Admitted"
NoMounted == lastEvent # "Mounted"
NoLaunched == lastEvent # "Launched"
NoRankDone == lastEvent # "RankDone"
NoCtxCommitted == lastEvent # "CtxCommitted"
NoPosCommitted == lastEvent # "PosCommitted"
NoTokenCommitted == lastEvent # "TokenCommitted"
NoRequestDone == lastEvent # "RequestDone"
NoEngineLost == lastEvent # "EngineLost"
NoEngineRestarted == lastEvent # "EngineRestarted"
NoResumedAfterLoss == lastEvent # "ResumedAfterLoss"
NoTokenAfterLoss == lastEvent # "TokenAfterLoss"
NoDoneAfterLoss == lastEvent # "DoneAfterLoss"
NoStopped == lastEvent # "Stopped"
NoMapped == lastEvent # "Mapped"
NoDiscarded == lastEvent # "Discarded"
NoForgotten == lastEvent # "Forgotten"
NoPreempted == lastEvent # "Preempted"
NoRemounted == lastEvent # "Remounted"
NoTokenAfterPreempt == lastEvent # "TokenAfterPreempt"
NoLost == lastEvent # "Lost"
=============================================================================
