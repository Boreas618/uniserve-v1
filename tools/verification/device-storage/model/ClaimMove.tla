------------------------------ MODULE ClaimMove ------------------------------
(***************************************************************************)
(* A deployment's claim moving to another connection of its head           *)
(* (`Request::TakeClaim`, `ClaimClient::upgrade`): what the server sends   *)
(* the claim's holder reaches the daemon once each and in order across the *)
(* move.                                                                   *)
(*                                                                         *)
(* The server sends each event to the connection that holds the claim when *)
(* it sends it. The daemon asks for the move with no request in flight;    *)
(* the server moves the claim at once and answers on the new connection,   *)
(* and ends the old connection's sending side once it wrote everything it  *)
(* owed it. The daemon, once answered, reads the old connection to its end *)
(* before it takes anything from the new one.                              *)
(*                                                                         *)
(* Hazards: `EarlyEnd` ends the old connection without writing what it was *)
(* owed; `EarlySwitch` has the daemon take the new connection's events     *)
(* before the old connection's end.                                        *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS
    Events,   \* the events the server sends the claim's holder, each once
    Hazards

VARIABLES
    sent,     \* Seq(Events): the events the server sent, in order
    old,      \* Seq(Events): what the old connection carries to the daemon
    oldOpen,  \* whether the old connection's sending side is open
    new,      \* Seq(Events): what the new connection carries to the daemon
    holder,   \* "old" or "new": the connection that holds the claim
    daemon,   \* "old", "draining" (answered, reading the old connection) or "new"
    read      \* Seq(Events): the events the daemon took, in order

vars == <<sent, old, oldOpen, new, holder, daemon, read>>

Range(s) == {s[i] : i \in DOMAIN s}

TypeOK ==
    /\ sent \in Seq(Events) /\ old \in Seq(Events) /\ new \in Seq(Events) /\ read \in Seq(Events)
    /\ oldOpen \in BOOLEAN
    /\ holder \in {"old", "new"}
    /\ daemon \in {"old", "draining", "new"}

Init ==
    /\ sent = <<>> /\ old = <<>> /\ new = <<>> /\ read = <<>>
    /\ oldOpen = TRUE /\ holder = "old" /\ daemon = "old"

(* The server sends an event to the connection that holds the claim.       *)
Send(e) ==
    /\ e \notin Range(sent)
    /\ sent' = Append(sent, e)
    /\ IF holder = "old"
       THEN old' = Append(old, e) /\ UNCHANGED new
       ELSE new' = Append(new, e) /\ UNCHANGED old
    /\ UNCHANGED <<oldOpen, holder, daemon, read>>

(* The new connection takes the claim over: the server moves it and        *)
(* answers there; the daemon, answered, drains the old connection.         *)
Move ==
    /\ holder = "old" /\ daemon = "old"
    /\ holder' = "new" /\ daemon' = "draining"
    /\ UNCHANGED <<sent, old, oldOpen, new, read>>

(* The server ends the old connection's sending side once its buffer       *)
(* emptied: what it carries stays ahead of the end.                        *)
End ==
    /\ holder = "new" /\ oldOpen
    /\ oldOpen' = FALSE
    /\ IF "EarlyEnd" \in Hazards THEN old' = <<>> ELSE UNCHANGED old
    /\ UNCHANGED <<sent, new, holder, daemon, read>>

(* The daemon takes an event from the connection it reads.                 *)
ReadOld ==
    /\ daemon \in {"old", "draining"} /\ old # <<>>
    /\ read' = Append(read, Head(old)) /\ old' = Tail(old)
    /\ UNCHANGED <<sent, oldOpen, new, holder, daemon>>

(* The daemon reaches the old connection's end and goes on with the new.   *)
Switch ==
    /\ daemon = "draining"
    /\ \/ old = <<>> /\ ~oldOpen
       \/ "EarlySwitch" \in Hazards
    /\ daemon' = "new"
    /\ UNCHANGED <<sent, old, oldOpen, new, holder, read>>

ReadNew ==
    /\ daemon = "new" /\ new # <<>>
    /\ read' = Append(read, Head(new)) /\ new' = Tail(new)
    /\ UNCHANGED <<sent, old, oldOpen, holder, daemon>>

Next ==
    \/ \E e \in Events : Send(e)
    \/ Move \/ End \/ ReadOld \/ Switch \/ ReadNew

Fairness == WF_vars(Move) /\ WF_vars(End) /\ WF_vars(ReadOld) /\ WF_vars(Switch) /\ WF_vars(ReadNew)

Spec == Init /\ [][Next]_vars
FairSpec == Spec /\ Fairness

(* The daemon takes the events in the order the server sent them, each     *)
(* once: what it took is a prefix of what was sent.                        *)
Delivered ==
    /\ Len(read) <= Len(sent)
    /\ \A i \in 1..Len(read) : read[i] = sent[i]

(* Every event sent reaches the daemon.                                    *)
AllDelivered == <>[](read = sent /\ daemon = "new")
=============================================================================
