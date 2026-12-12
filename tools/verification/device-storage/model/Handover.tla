------------------------------ MODULE Handover ------------------------------
(***************************************************************************)
(* The Storage Server's answer to the demands of a deployment's epoch for  *)
(* device memory that a leaving epoch of the deployment holds on one GPU   *)
(* (`core/src/device_storage/handover.rs`, Storage Protocol version 62).   *)
(*                                                                         *)
(* The leaving epoch states a release plan: its region tail segments and   *)
(* step-page chunks tail first, each with its bytes and the requests that  *)
(* hold pages in it. A plan may cover only part of what the epoch holds;   *)
(* the epoch extends it toward the regions' heads when asked. The server   *)
(* answers each demand with a grant (free quota plus the leading objects   *)
(* no request holds), a hand over of a holder of the next object, or a     *)
(* refusal with the exact shortfall once the plan is complete; it asks for *)
(* more plan when the known part ends first. A hand over of a request      *)
(* whose pages are lent to the demanding epoch's import stages the request *)
(* through the host, so it never waits for that import.                    *)
(*                                                                         *)
(* Liveness (`DemandFinality`): every demand is eventually granted or      *)
(* refused, assuming only that the server answers waiting demands, that    *)
(* the leaving epoch carries out the commands it receives and extends its  *)
(* plan when asked, and that an import completes once its demand is        *)
(* granted. No deadline or expiry stands in for progress.                  *)
(*                                                                         *)
(* Hazard `WaitForImport`: a hand over of a request lent to an import      *)
(* waits for the import to complete instead of staging through the host.  *)
(* A demand for the import's own memory then waits for itself, and         *)
(* `DemandFinality` fails.                                                 *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Demands,    \* the demands of the new epoch
    Need,       \* Need[d]: the bytes demand d asks for
    ImportOf,   \* ImportOf[d]: the request whose import demand d makes room for, or "none"
    FullPlan,   \* every object the leaving epoch can release before it retires: [bytes, holders]
    Lent,       \* the requests whose pages are lent to the demanding epoch's imports
    Known0,     \* the objects the first plan covers
    Free0,      \* the bytes of the quota free at the start
    Hazards

Objects == 1..Len(FullPlan)
Reqs == UNION {FullPlan[i].holders : i \in Objects}

VARIABLES
    known,      \* the objects the plans covered so far: FullPlan[1..known]
    start,      \* the objects grants released: FullPlan[1..start]
    holders,    \* holders[i]: the requests that still hold pages in object i
    free,       \* the free bytes of the quota
    waiting,    \* the demands without a final answer
    granted,
    refused,
    handing     \* the requests whose hand over is commanded and not yet done

vars == <<known, start, holders, free, waiting, granted, refused, handing>>

Init ==
    /\ known = Known0
    /\ start = 0
    /\ holders = [i \in Objects |-> FullPlan[i].holders]
    /\ free = Free0
    /\ waiting = Demands
    /\ granted = {}
    /\ refused = {}
    /\ handing = {}

\* The bytes of objects s+1 .. s+n.
RECURSIVE Bytes(_, _)
Bytes(s, n) == IF n = 0 THEN 0 ELSE Bytes(s, n - 1) + FullPlan[s + n].bytes

\* The leading known objects after the released ones that no request holds.
FreeRun ==
    CHOOSE n \in 0..(known - start) :
        /\ \A m \in 1..n : holders[start + m] = {}
        /\ (n = known - start \/ holders[start + n + 1] # {})

Holds(d) == free + Bytes(start, FreeRun) >= Need[d]

\* The fewest leading objects that, with the free bytes, hold the demand.
Taken(d) ==
    CHOOSE n \in 0..FreeRun :
        free + Bytes(start, n) >= Need[d] /\ \A m \in 0..(n - 1) : free + Bytes(start, m) < Need[d]

\* The first known object after the leading run, if any.
NextObject == start + FreeRun + 1

Grant(d) ==
    /\ d \in waiting
    /\ Holds(d)
    /\ free' = free + Bytes(start, Taken(d)) - Need[d]
    /\ start' = start + Taken(d)
    /\ waiting' = waiting \ {d}
    /\ granted' = granted \cup {d}
    /\ UNCHANGED <<known, holders, refused, handing>>

Hand(d) ==
    /\ d \in waiting
    /\ ~Holds(d)
    /\ NextObject <= known
    /\ \E r \in holders[NextObject] \ handing :
        handing' = handing \cup {r}
    /\ UNCHANGED <<known, start, holders, free, waiting, granted, refused>>

\* The known plan ended before the demand is met: ask for its next part.
Extend(d) ==
    /\ d \in waiting
    /\ ~Holds(d)
    /\ NextObject > known
    /\ known < Len(FullPlan)
    /\ known' = known + 1
    /\ UNCHANGED <<start, holders, free, waiting, granted, refused, handing>>

Refuse(d) ==
    /\ d \in waiting
    /\ ~Holds(d)
    /\ NextObject > known
    /\ known = Len(FullPlan)
    /\ waiting' = waiting \ {d}
    /\ refused' = refused \cup {d}
    /\ UNCHANGED <<known, start, holders, free, granted, handing>>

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
    /\ UNCHANGED <<known, start, free, waiting, granted, refused>>

\* An import that completes returns its lent pages.
ImportReturns(r) ==
    /\ r \in Lent
    /\ ImportDone(r)
    /\ \E i \in Objects : r \in holders[i]
    /\ holders' = Without(r)
    /\ UNCHANGED <<known, start, free, waiting, granted, refused, handing>>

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
    /\ start <= known /\ known <= Len(FullPlan)
    /\ free \in Nat
    /\ waiting \cup granted \cup refused = Demands
    /\ waiting \cap (granted \cup refused) = {}
    /\ granted \cap refused = {}
    /\ handing \subseteq Reqs

\* Every waiting demand has an action that answers it or a command it waits for.
NoStuckDemand ==
    \A d \in waiting :
        \/ ENABLED Answer(d)
        \/ \E r \in handing : ENABLED Handed(r)

Safety == TypeOK

DemandFinality == \A d \in Demands : d \in waiting ~> (d \in granted \/ d \in refused)
=============================================================================
