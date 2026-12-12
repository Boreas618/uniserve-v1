------------------------------ MODULE Handover ------------------------------
(***************************************************************************)
(* The Storage Server's answer to the demands of a deployment's epoch for  *)
(* device memory that a leaving epoch of the deployment holds on one GPU   *)
(* (`core/src/device_storage/handover.rs`, Storage Protocol version 62).   *)
(*                                                                         *)
(* The leaving epoch states a release plan: its region tail segments and   *)
(* step-page chunks, each with its bytes, the requests that hold pages in  *)
(* it, and its chain. The objects of one chain (a region's tail segments,  *)
(* tail first) release in plan order; an object of no chain (a step-page   *)
(* chunk, `chain = "none"`) releases as soon as no request holds it,       *)
(* whatever holds the objects before it. A plan may cover only part of     *)
(* what the epoch holds; the epoch extends it when asked. The server       *)
(* answers each demand with a grant (free quota plus the objects that      *)
(* release now, in plan order), a hand over of a holder of the first       *)
(* object requests hold, or a refusal with the exact shortfall once the    *)
(* plan is complete; it asks for more plan when the known part ends first. *)
(* A hand over of a request whose pages are lent to the demanding epoch's  *)
(* import stages the request through the host, so it never waits for that *)
(* import.                                                                 *)
(*                                                                         *)
(* Liveness (`DemandFinality`): every demand is eventually granted or      *)
(* refused, assuming only that the server answers waiting demands, that    *)
(* the leaving epoch carries out the commands it receives and extends its  *)
(* plan when asked, and that an import completes once its demand is        *)
(* granted. No deadline or expiry stands in for progress.                  *)
(*                                                                         *)
(* Safety: a chain's objects are released in plan order (`ChainOrder`);    *)
(* every byte a grant releases is booked, to the demand granted or to the  *)
(* free quota (`Booked`); and a demand the free quota and the chunks no    *)
(* request holds can serve is served without waiting for the objects       *)
(* before them (`ChunksReleaseNow`).                                       *)
(*                                                                         *)
(* Hazard `WaitForImport`: a hand over of a request lent to an import      *)
(* waits for the import to complete instead of staging through the host.  *)
(* A demand for the import's own memory then waits for itself, and         *)
(* `DemandFinality` fails.                                                 *)
(*                                                                         *)
(* Hazard `InOrder`: every object releases in plan order, a chunk too, as  *)
(* if the plan were one chain. A chunk no request holds then waits behind  *)
(* a held tail segment, and `ChunksReleaseNow` fails.                      *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Demands,    \* the demands of the new epoch
    Need,       \* Need[d]: the bytes demand d asks for
    ImportOf,   \* ImportOf[d]: the request whose import demand d makes room for, or "none"
    FullPlan,   \* every object the leaving epoch can release before it retires: [bytes, holders, chain]
    Lent,       \* the requests whose pages are lent to the demanding epoch's imports
    Known0,     \* the objects the first plan covers
    Free0,      \* the bytes of the quota free at the start
    Hazards

Objects == 1..Len(FullPlan)
Reqs == UNION {FullPlan[i].holders : i \in Objects}

VARIABLES
    known,      \* the objects the plans covered so far: FullPlan[1..known]
    released,   \* the objects grants released
    holders,    \* holders[i]: the requests that still hold pages in object i
    free,       \* the free bytes of the quota
    waiting,    \* the demands without a final answer
    granted,
    refused,
    handing     \* the requests whose hand over is commanded and not yet done

vars == <<known, released, holders, free, waiting, granted, refused, handing>>

Init ==
    /\ known = Known0
    /\ released = {}
    /\ holders = [i \in Objects |-> FullPlan[i].holders]
    /\ free = Free0
    /\ waiting = Demands
    /\ granted = {}
    /\ refused = {}
    /\ handing = {}

\* The bytes of the objects of the sequence s, and of the set S.
RECURSIVE SeqBytes(_)
SeqBytes(s) == IF s = <<>> THEN 0 ELSE FullPlan[Head(s)].bytes + SeqBytes(Tail(s))

RECURSIVE SetBytes(_)
SetBytes(S) ==
    IF S = {} THEN 0 ELSE LET i == CHOOSE i \in S : TRUE IN FullPlan[i].bytes + SetBytes(S \ {i})

\* The bytes the demands of the set S asked for.
RECURSIVE Needs(_)
Needs(S) == IF S = {} THEN 0 ELSE LET d == CHOOSE d \in S : TRUE IN Need[d] + Needs(S \ {d})

\* The known objects not yet released.
Planned == {i \in 1..known : i \notin released}

\* Object i waits for object j before it: j is of its chain, or every object waits for every
\* object before it under `InOrder`.
Waits(i, j) ==
    \/ "InOrder" \in Hazards
    \/ (FullPlan[i].chain # "none" /\ FullPlan[j].chain = FullPlan[i].chain)

\* Object i releases now: no request holds it, and no planned object before it that it waits for
\* has holders.
Ready(i) ==
    /\ i \in Planned
    /\ holders[i] = {}
    /\ \A j \in Planned : (j < i /\ Waits(i, j)) => holders[j] = {}

\* The objects that release now, in plan order.
ReadySeq == SelectSeq([i \in 1..known |-> i], Ready)

Holds(d) == free + SeqBytes(ReadySeq) >= Need[d]

\* The fewest objects that release now that, with the free bytes, hold the demand.
Taken(d) ==
    CHOOSE n \in 0..Len(ReadySeq) :
        /\ free + SeqBytes(SubSeq(ReadySeq, 1, n)) >= Need[d]
        /\ \A m \in 0..(n - 1) : free + SeqBytes(SubSeq(ReadySeq, 1, m)) < Need[d]

\* The first planned object requests hold, or known + 1 when there is none.
Held == {i \in Planned : holders[i] # {}}
NextObject == IF Held = {} THEN known + 1 ELSE CHOOSE i \in Held : \A j \in Held : i <= j

Grant(d) ==
    /\ d \in waiting
    /\ Holds(d)
    /\ LET taken == SubSeq(ReadySeq, 1, Taken(d)) IN
        /\ free' = free + SeqBytes(taken) - Need[d]
        /\ released' = released \cup {taken[m] : m \in 1..Len(taken)}
    /\ waiting' = waiting \ {d}
    /\ granted' = granted \cup {d}
    /\ UNCHANGED <<known, holders, refused, handing>>

Hand(d) ==
    /\ d \in waiting
    /\ ~Holds(d)
    /\ NextObject <= known
    /\ \E r \in holders[NextObject] \ handing :
        handing' = handing \cup {r}
    /\ UNCHANGED <<known, released, holders, free, waiting, granted, refused>>

\* The known plan ended before the demand is met: ask for its next part.
Extend(d) ==
    /\ d \in waiting
    /\ ~Holds(d)
    /\ NextObject > known
    /\ known < Len(FullPlan)
    /\ known' = known + 1
    /\ UNCHANGED <<released, holders, free, waiting, granted, refused, handing>>

Refuse(d) ==
    /\ d \in waiting
    /\ ~Holds(d)
    /\ NextObject > known
    /\ known = Len(FullPlan)
    /\ waiting' = waiting \ {d}
    /\ refused' = refused \cup {d}
    /\ UNCHANGED <<known, released, holders, free, granted, handing>>

Answer(d) == Grant(d) \/ Hand(d) \/ Extend(d) \/ Refuse(d)

\* An import completes once the demand that makes room for it is granted.
ImportDone(r) == \E d \in granted : ImportOf[d] = r

Without(r) == [i \in Objects |-> holders[i] \ {r}]

\* The leaving epoch carries out a commanded hand over: the request leaves every object. A request
\* lent to an import is staged through the host, unless the hazard makes it wait for the import.
Handed(r) ==
    /\ r \in handing
    /\ ("WaitForImport" \in Hazards /\ r \in Lent) => ImportDone(r)
    /\ holders' = Without(r)
    /\ handing' = handing \ {r}
    /\ UNCHANGED <<known, released, free, waiting, granted, refused>>

\* An import that completes returns its lent pages.
ImportReturns(r) ==
    /\ r \in Lent
    /\ ImportDone(r)
    /\ \E i \in Objects : r \in holders[i]
    /\ holders' = Without(r)
    /\ UNCHANGED <<known, released, free, waiting, granted, refused, handing>>

Next ==
    \/ \E d \in Demands : Answer(d)
    \/ \E r \in Reqs : Handed(r) \/ ImportReturns(r)

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ \A d \in Demands : WF_vars(Answer(d))
    /\ \A r \in Reqs : WF_vars(Handed(r)) /\ WF_vars(ImportReturns(r))

-----------------------------------------------------------------------------
TypeOK ==
    /\ known <= Len(FullPlan)
    /\ released \subseteq 1..known
    /\ free \in Nat
    /\ waiting \cup granted \cup refused = Demands
    /\ waiting \cap (granted \cup refused) = {}
    /\ granted \cap refused = {}
    /\ handing \subseteq Reqs

\* A chain's objects are released in plan order.
ChainOrder ==
    \A i \in released, j \in Objects :
        (j < i /\ FullPlan[i].chain # "none" /\ FullPlan[j].chain = FullPlan[i].chain)
            => j \in released

\* Every byte released is booked: to a demand granted, or to the free quota.
Booked == Free0 + SetBytes(released) = free + Needs(granted)

\* The chunks no request holds that are planned and not released.
FreeChunks == {i \in Planned : FullPlan[i].chain = "none" /\ holders[i] = {}}

\* A demand the free quota and the chunks no request holds can serve is served now, whatever holds
\* the objects before the chunks.
ChunksReleaseNow == \A d \in waiting : free + SetBytes(FreeChunks) >= Need[d] => Holds(d)

\* Every waiting demand has an action that answers it or a command it waits for.
NoStuckDemand ==
    \A d \in waiting :
        \/ ENABLED Answer(d)
        \/ \E r \in handing : ENABLED Handed(r)

Safety == TypeOK /\ ChainOrder /\ Booked

DemandFinality == \A d \in Demands : d \in waiting ~> (d \in granted \/ d \in refused)
=============================================================================
