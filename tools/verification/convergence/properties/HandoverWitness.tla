--------------------------- MODULE HandoverWitness ---------------------------
(* Behaviours the planned handover must reach, each stated as never         *)
(* happening.                                                               *)
EXTENDS HandoverSafety

\* The handover completes: the new node leads, and the old node ended with nothing left.
NoHandover == daemons[Old] # "ended"
\* A request under way crosses the handover on its epoch.
NoKeptAcross == \A q \in Requests : took[q] # "keep"
\* A request the take migrated from its record continues on the epoch the new leader routes to.
NoMigratedAcross == ~\E q \in Requests : took[q] = "migrate" /\ req[q].st = "running"
\* The new leader routes a request that arrives after the take.
NoRoutedByNew == ~(handoff = "taken" /\ \E q \in Requests : took[q] = "none" /\ req[q].st = "running")
\* The old node stops a process it still ran before it releases its storage.
NoOldReaped == reaped = {}
=============================================================================
