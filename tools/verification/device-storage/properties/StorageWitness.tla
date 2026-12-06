--------------------------- MODULE StorageWitness ---------------------------
(***************************************************************************)
(* Behaviours the design must reach, each stated as never happening so that *)
(* TLC reports one: a search that finds none would make the properties      *)
(* vacuous there.                                                           *)
(***************************************************************************)
EXTENDS StorageSafety

\* A new head's claim stands after a shoot-down of a previous claim's process.
NoClaimAnew == ~(\E d \in Deployments : dep[d].claim > 1 /\ \E p \in Procs : shot[p] = "done")
\* A later generation of a scope takes an exclusive tensor over from a writer whose fence
\* ended (a fence takes its process out of `wrote`, so the tensor's past writers never number two).
NoTakeover == ~\E id \in Ids : Exists(id) /\ ten[id].acc = "x" /\ ten[id].writer \in Procs
                  /\ \E q \in Procs : shot[q] = "done" /\ Scope(q) = Scope(ten[id].writer)
                                      /\ ProcOf[q].gen < ProcOf[ten[id].writer].gen
\* A quota's usage reaches its limit.
NoFullQuota == \A d \in Deployments, g \in Gpus : HasLimit(d, g) => Usage(d, g) < Limit(d, g)
\* A task ends after its Transfer Server was lost.
NoLostTask == ~\E t \in Tasks : task[t].st = "lost"
\* A restart in place hands over with tensors retained and a reservation kept.
NoHandover == ~(rs.handed > 0 /\ \E id \in Ids : Exists(id))
\* A cancelled task ends with chunks left.
NoCancelledEnd == ~\E t \in Tasks : task[t].st = "done" /\ task[t].cancel /\ task[t].left > 0
\* A lower-priority task waits while a higher one copies.
NoOvertaking == ~\E t, u \in Tasks : task[t].inflight /\ Queued(u) /\ task[u].prio < task[t].prio /\ task[u].left = Chunks
\* An allocation's allocator reports the size it observed.
NoAllocated == ~\E s \in Storages : sto[s].on /\ sto[s].st = "allocated"
\* Two tensors lie packed in one storage.
NoPacked == ~\E s \in Storages : \E id, other \in Ids :
                id # other /\ Exists(id) /\ Exists(other) /\ ten[id].sto = s /\ ten[other].sto = s
\* An offload's host copy holds the tensors it relocated.
NoRelocation == ~\E id \in Ids : Exists(id) /\ sto[ten[id].sto].origin # None
\* The server forgets a process nothing refers to.
NoPrune == ~\E p \in Procs : proc[p].st = "gone"
\* A derived tensor is published.
NoDerived == ~\E t \in Tasks : task[t].dst = "published"
\* A derivation that names no source of this host (its copies read another host) publishes.
NoRemoteDerived == ~\E t \in Tasks : task[t].dst = "published" /\ task[t].regions = {}
\* A derivation fails with chunks left that no one cancelled: its Transfer Server was lost mid-copy.
NoLostDerive == ~\E t \in Tasks : task[t].dst = "failed" /\ task[t].left > 0 /\ ~task[t].cancel
\* A session opened under the claim closes after its opener's connection closed.
NoSessionClosing == ~\E k \in Sessions : sess[k].on /\ sess[k].closing /\ ~hconn[sess[k].opener]
\* What the server counts on a calibrated GPU reaches its room.
NoFullRoom == \A g \in Gpus : room[g].on => DeviceUsage(g) < room[g].bytes
\* A process reserves an item outside its quota beside a quota its limit already fills: the
\* outside item lies in the GPU's room alone.
NoOutsideBeside == ~\E p \in Procs, g \in Gpus, i \in OutsideItems :
                       /\ res[p][<<g, i>>] > 0 /\ HasLimit(Dep(p), g)
                       /\ Usage(Dep(p), g) + res[p][<<g, i>>] > Limit(Dep(p), g)
\* A worker holds two granted pending allocations at the same location.
NoBatchAllocated == ~\E s1, s2 \in Storages :
                        /\ s1 # s2
                        /\ sto[s1].on /\ sto[s1].st = "allocated"
                        /\ sto[s2].on /\ sto[s2].st = "allocated"
                        /\ sto[s1].holder = sto[s2].holder /\ sto[s1].loc = sto[s2].loc
\* A deployment's outside-quota worker usage reaches its stated outside cap.
NoFullOutside == \A d \in Deployments, g \in Gpus :
                     outsideLimits[<<d, g>>] > 0 => OutsideUsage(d, g) < outsideLimits[<<d, g>>]
=============================================================================
