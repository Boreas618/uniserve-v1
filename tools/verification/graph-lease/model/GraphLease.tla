----------------------------- MODULE GraphLease -----------------------------
(***************************************************************************)
(* Captured graphs and the device memory they address: leases, replays in  *)
(* flight, owners' releases and the retiring list.                         *)
(*                                                                         *)
(* An owner maps a range of device addresses and may give it back. A       *)
(* capture records the ranges its nodes address, each in the mapping that  *)
(* held its addresses then, and holds a lease of each (`platform::Lease`). *)
(* A replay is queued on the stream and uses the ranges when the device    *)
(* passes it. A graph's drop records a point behind its last replay; its   *)
(* leases return once the point is observed (`CudaRecording`'s drop). An   *)
(* owner that gave a range back unmaps it only once no lease of it is held *)
(* (`Lender::idle`); until then the range is retiring and keeps its        *)
(* addresses, which a new mapping takes only after the unmap.              *)
(*                                                                         *)
(* One stream carries every replay and point, so a point covers every     *)
(* replay queued before it. Device-side indices into a mapped range are    *)
(* outside the model: a lease keeps a range mapped, it does not make an    *)
(* index correct.                                                          *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Ranges,      \* ranges of device addresses an owner maps
    Graphs,      \* captured graphs
    MaxReplays,  \* bound on the replays issued
    MaxMaps,     \* bound on the mappings of a range's addresses
    Hazards      \* active hazard names ({} for the design)

VARIABLES
    mapped,    \* [Ranges -> BOOLEAN]: the range's addresses are mapped
    epoch,     \* [Ranges -> 0..MaxMaps]: which mapping of the range's addresses holds them
    owned,     \* [Ranges -> BOOLEAN]: the owner keeps the range (it has not given it back)
    gstate,    \* [Graphs -> {"none", "live", "dropped", "gone"}]
    names,     \* [Graphs -> SUBSET (Ranges \X Nat)]: the ranges its nodes address, with the mapping
    leases,    \* [Graphs -> SUBSET Ranges]: the ranges the graph holds a lease of
    launched,  \* [Graphs -> BOOLEAN]: the graph was replayed at least once
    observed,  \* [Graphs -> BOOLEAN]: the point its drop recorded was observed
    queue,     \* the stream: a sequence of replays and points
    replays    \* the replays issued so far

vars == <<mapped, epoch, owned, gstate, names, leases, launched, observed, queue, replays>>

Items == [kind : {"replay", "point"}, g : Graphs]

TypeOK ==
    /\ mapped \in [Ranges -> BOOLEAN]
    /\ epoch \in [Ranges -> 0..MaxMaps]
    /\ owned \in [Ranges -> BOOLEAN]
    /\ gstate \in [Graphs -> {"none", "live", "dropped", "gone"}]
    /\ names \in [Graphs -> SUBSET (Ranges \X (0..MaxMaps))]
    /\ leases \in [Graphs -> SUBSET Ranges]
    /\ launched \in [Graphs -> BOOLEAN]
    /\ observed \in [Graphs -> BOOLEAN]
    /\ queue \in Seq(Items)
    /\ replays \in 0..MaxReplays

\* The ranges some graph holds a lease of.
Leased(r) == \E g \in Graphs : r \in leases[g]

Init ==
    /\ mapped = [r \in Ranges |-> TRUE]
    /\ epoch = [r \in Ranges |-> 0]
    /\ owned = [r \in Ranges |-> TRUE]
    /\ gstate = [g \in Graphs |-> "none"]
    /\ names = [g \in Graphs |-> {}]
    /\ leases = [g \in Graphs |-> {}]
    /\ launched = [g \in Graphs |-> FALSE]
    /\ observed = [g \in Graphs |-> FALSE]
    /\ queue = << >>
    /\ replays = 0

\* A capture of graph g over the ranges S, each mapped and kept by its owner: it records each with
\* the mapping that holds its addresses and holds a lease of each. Hazard `MissingLease`: one range
\* the nodes address is not leased (a raw address reached the capture).
Capture(g, S) ==
    /\ gstate[g] = "none"
    /\ S # {}
    /\ \A r \in S : mapped[r] /\ owned[r]
    /\ gstate' = [gstate EXCEPT ![g] = "live"]
    /\ names' = [names EXCEPT ![g] = {<<r, epoch[r]>> : r \in S}]
    /\ leases' = [leases EXCEPT ![g] =
                    IF "MissingLease" \in Hazards THEN S \ {CHOOSE r \in S : TRUE} ELSE S]
    /\ UNCHANGED <<mapped, epoch, owned, launched, observed, queue, replays>>

\* A replay of a live graph queued on the stream.
Launch(g) ==
    /\ gstate[g] = "live"
    /\ replays < MaxReplays
    /\ queue' = Append(queue, [kind |-> "replay", g |-> g])
    /\ launched' = [launched EXCEPT ![g] = TRUE]
    /\ replays' = replays + 1
    /\ UNCHANGED <<mapped, epoch, owned, gstate, names, leases, observed>>

\* The graph's drop: a point recorded behind its last replay, or nothing to wait for when it never
\* replayed.
Drop(g) ==
    /\ gstate[g] = "live"
    /\ gstate' = [gstate EXCEPT ![g] = "dropped"]
    /\ IF launched[g]
          THEN /\ queue' = Append(queue, [kind |-> "point", g |-> g])
               /\ UNCHANGED observed
          ELSE /\ observed' = [observed EXCEPT ![g] = TRUE]
               /\ UNCHANGED queue
    /\ UNCHANGED <<mapped, epoch, owned, names, leases, launched, replays>>

\* The device passes the stream's first item: a replay uses its ranges, a point is observed.
Pass ==
    /\ queue # << >>
    /\ LET item == Head(queue) IN
          observed' = IF item.kind = "point"
                         THEN [observed EXCEPT ![item.g] = TRUE]
                         ELSE observed
    /\ queue' = Tail(queue)
    /\ UNCHANGED <<mapped, epoch, owned, gstate, names, leases, launched, replays>>

\* The reclaimer returns a dropped graph's leases once its point was observed. Hazard `EarlyDrop`:
\* the leases return at the drop, before the point.
Return(g) ==
    /\ gstate[g] = "dropped"
    /\ observed[g] \/ "EarlyDrop" \in Hazards
    /\ gstate' = [gstate EXCEPT ![g] = "gone"]
    /\ leases' = [leases EXCEPT ![g] = {}]
    /\ UNCHANGED <<mapped, epoch, owned, names, launched, observed, queue, replays>>

\* The owner gives the range back (a commit, a rollback, a release of a model's weights): from
\* here it is retiring until it is unmapped.
GiveBack(r) ==
    /\ mapped[r] /\ owned[r]
    /\ owned' = [owned EXCEPT ![r] = FALSE]
    /\ UNCHANGED <<mapped, epoch, gstate, names, leases, launched, observed, queue, replays>>

\* A retiring range is unmapped once no lease of it is held. Hazard `IgnoreLeases`: the owner
\* unmaps on its own release, whatever holds the range (a release keyed to a message).
Release(r) ==
    /\ mapped[r] /\ ~owned[r]
    /\ ~Leased(r) \/ "IgnoreLeases" \in Hazards
    /\ mapped' = [mapped EXCEPT ![r] = FALSE]
    /\ UNCHANGED <<epoch, owned, gstate, names, leases, launched, observed, queue, replays>>

\* The range's addresses are mapped again, for a new owner: only after the unmap.
Remap(r) ==
    /\ ~mapped[r]
    /\ epoch[r] < MaxMaps
    /\ mapped' = [mapped EXCEPT ![r] = TRUE]
    /\ epoch' = [epoch EXCEPT ![r] = @ + 1]
    /\ owned' = [owned EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<gstate, names, leases, launched, observed, queue, replays>>

Next ==
    \/ \E g \in Graphs, S \in SUBSET Ranges : Capture(g, S)
    \/ \E g \in Graphs : Launch(g) \/ Drop(g) \/ Return(g)
    \/ Pass
    \/ \E r \in Ranges : GiveBack(r) \/ Release(r) \/ Remap(r)

Spec == Init /\ [][Next]_vars

\* Every queued replay passes, every graph is dropped in the end, every observed drop returns its
\* leases, and every retiring range no lease holds is unmapped.
FairSpec ==
    /\ Spec
    /\ WF_vars(Pass)
    /\ \A g \in Graphs : WF_vars(Drop(g)) /\ WF_vars(Return(g))
    /\ \A r \in Ranges : WF_vars(Release(r))

-----------------------------------------------------------------------------
(* Properties.                                                             *)

\* The ranges a graph addresses are mapped, by the mapping it captured.
Addressable(g) == \A n \in names[g] : mapped[n[1]] /\ epoch[n[1]] = n[2]

\* No range is unmapped, nor mapped again for another owner, while a graph that can replay over
\* it exists or a replay of it is queued.
NoUnmappedUse ==
    /\ \A g \in Graphs : gstate[g] = "live" => Addressable(g)
    /\ \A i \in 1..Len(queue) : queue[i].kind = "replay" => Addressable(queue[i].g)

\* A range its owner gave back is unmapped in the end.
RetiredReleased == \A r \in Ranges : (mapped[r] /\ ~owned[r]) ~> ~mapped[r]

-----------------------------------------------------------------------------
(* Witnesses: each is violated in the design, so the behaviours it rules  *)
(* out are reachable.                                                      *)

\* A range given back waits while a graph holds a lease of it.
NoRetiringWhileLeased == ~\E r \in Ranges : mapped[r] /\ ~owned[r] /\ Leased(r)

\* A dropped graph waits for a replay still queued.
NoDropBeforeLastReplay ==
    ~\E g \in Graphs : gstate[g] = "dropped" /\ \E i \in 1..Len(queue) : queue[i].g = g

\* A range's addresses are mapped again after the unmap of a range a graph had addressed.
NoRemapAfterGraph == ~\E r \in Ranges, g \in Graphs : epoch[r] > 0 /\ \E e \in 0..MaxMaps : <<r, e>> \in names[g]
=============================================================================
