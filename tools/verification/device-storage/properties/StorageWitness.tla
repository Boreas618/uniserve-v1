--------------------------- MODULE StorageWitness ---------------------------
(***************************************************************************)
(* Behaviours the design must reach, each stated as never happening so that *)
(* TLC reports one: a search that finds none would make the properties      *)
(* vacuous there.                                                           *)
(***************************************************************************)
EXTENDS StorageSafety

\* A new head's claim stands after a shoot-down of a previous claim's process.
NoClaimAnew == ~(step.kind = "claim" /\ dep[step.d].claim > 1 /\ \E p \in Procs : shot[p] = "done")
\* A standby is promoted over a writer it superseded.
NoPromotion == ~\E id \in Ids : Exists(id) /\ Cardinality(ten[id].wrote) > 1
\* A quota's usage reaches its limit.
NoFullQuota == \A d \in Deployments, g \in Gpus : HasLimit(d, g) => Usage(d, g) < Limit(d, g)
\* A task ends after its Transfer Server was lost.
NoLostTask == ~\E t \in Tasks : task[t].st = "lost"
\* A restart in place hands over with tensors retained and a reservation kept.
NoHandover == ~(step.kind = "handover" /\ \E id \in Ids : Exists(id))
\* A cancelled task ends with chunks left.
NoCancelledEnd == ~\E t \in Tasks : task[t].st = "done" /\ task[t].cancel /\ task[t].left > 0
\* A lower-priority task waits while a higher one copies.
NoOvertaking == ~\E t, u \in Tasks : task[t].inflight /\ Queued(u) /\ task[u].prio < task[t].prio /\ task[u].left = Chunks
=============================================================================
