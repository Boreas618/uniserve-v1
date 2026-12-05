---------------------------- MODULE ClientRelease ----------------------------
(***************************************************************************)
(* The daemon's release of a previous epoch's engine client at the end of *)
(* an epoch update (`backends/daemon/src/leader/updates/follow.rs`,       *)
(* `follow_epoch` and `release_drained`), with the engine's drain         *)
(* (`backends/engine/src/process/mod.rs`), the client's request link and  *)
(* its end (`backends/daemon/src/engine/client/mod.rs`: `file`,           *)
(* `end_link`, `detach`, `EngineClient::drained`).                        *)
(*                                                                         *)
(* An engine serves its requests over its request link and reports its    *)
(* state over its process connection: two connections. On a drain the     *)
(* engine writes each running request's migratable end to the request     *)
(* link and then reports `Drained` on the process connection. The daemon  *)
(* reads the two independently: over TCP the report can arrive while the  *)
(* ends are still in transit. The update commits once the core reads the  *)
(* report (with no trial, at once) and stops the previous epoch's engine. *)
(* The update's reference is the client's last once the moved replicas'   *)
(* holds route to the targets; dropping it detaches the client, whose     *)
(* process another connection supervises (`EngineClient::detach`), and    *)
(* the link's end then answers every request still in flight with an      *)
(* error, while the ends in transit are never read.                       *)
(*                                                                         *)
(* `link` is the request link's content written and not yet filed: the    *)
(* network, the socket buffers and the reader, in order. `reports` is the *)
(* process connection's. `pending` is the client's table of requests in   *)
(* flight (`in_flight`), `req` what each request's consumer ends with.    *)
(* With `ReportOnLink` the report travels on the request link behind the  *)
(* ends, as one ordered channel: the abstraction the RequestEvents model  *)
(* makes, under which no report overtakes an end.                         *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS
    Requests,       \* the requests in flight on the previous epoch's engine at the update
    ReportOnLink,   \* whether `Drained` travels behind the ends on the request link
    Finishes,       \* whether a request may finish on the engine before the drain reaches it
    Hazards         \* {} or {"ReleaseAtCommit"}: the update lets go at its commit

VARIABLES
    eng,        \* each request at the engine: "run", or "ended" once its terminal is written
    engState,   \* the engine: "serving", "draining", "reported" (Drained sent), "stopped"
    link,       \* the request link's frames written and not yet read
    reports,    \* the process connection's reports written and not yet read
    linkUp,     \* the client's link: "open", "detached" (by the client), "ended" (by the engine)
    pending,    \* the client's requests in flight
    req,        \* each request's consumer: "engine", "migrating", "done", "error"
    phase,      \* the update: "switching", "drained" (the core read Drained), "committed"
    released    \* whether the update let go of the client

vars == <<eng, engState, link, reports, linkUp, pending, req, phase, released>>

\* A request link frame: a request's terminal event (`Fin`ished or `Mig`ratable), the engine's
\* report that it drained (only with ReportOnLink), or the link's close after the engine reported
\* that it stopped (`Eof`, the end proven).
NoReq == "none"
Frame(r, ev) == [r |-> r, ev |-> ev]
Frames == [r : Requests \cup {NoReq}, ev : {"Fin", "Mig", "Drained", "Eof"}]

TypeOK ==
    /\ eng \in [Requests -> {"run", "ended"}]
    /\ engState \in {"serving", "draining", "reported", "stopped"}
    /\ link \in Seq(Frames)
    /\ reports \in Seq({"Drained"})
    /\ linkUp \in {"open", "detached", "ended"}
    /\ pending \subseteq Requests
    /\ req \in [Requests -> {"engine", "migrating", "done", "error"}]
    /\ phase \in {"switching", "drained", "committed"}
    /\ released \in BOOLEAN

Init ==
    /\ eng = [r \in Requests |-> "run"]
    /\ engState = "serving"
    /\ link = <<>>
    /\ reports = <<>>
    /\ linkUp = "open"
    /\ pending = Requests
    /\ req = [r \in Requests |-> "engine"]
    /\ phase = "switching"
    /\ released = FALSE

(***************************************************************************)
(* The engine                                                              *)
(***************************************************************************)

\* A request finishes on the engine before the drain reaches it.
EFinish(r) ==
    /\ Finishes /\ engState = "serving" /\ eng[r] = "run"
    /\ eng' = [eng EXCEPT ![r] = "ended"]
    /\ link' = Append(link, Frame(r, "Fin"))
    /\ UNCHANGED <<engState, reports, linkUp, pending, req, phase, released>>

\* The update's switch drains the previous epoch's engine.
EDrain ==
    /\ engState = "serving"
    /\ engState' = "draining"
    /\ UNCHANGED <<eng, link, reports, linkUp, pending, req, phase, released>>

\* The drain ends a running request migratable, written to the request link.
EMigratable(r) ==
    /\ engState = "draining" /\ eng[r] = "run"
    /\ eng' = [eng EXCEPT ![r] = "ended"]
    /\ link' = Append(link, Frame(r, "Mig"))
    /\ UNCHANGED <<engState, reports, linkUp, pending, req, phase, released>>

\* Once every request's end is written (`outputs_sent`), the engine reports Drained: on the process
\* connection, or, with ReportOnLink, behind the ends.
EReport ==
    /\ engState = "draining" /\ \A r \in Requests : eng[r] = "ended"
    /\ engState' = "reported"
    /\ IF ReportOnLink
           THEN link' = Append(link, Frame(NoReq, "Drained")) /\ reports' = reports
           ELSE reports' = Append(reports, "Drained") /\ link' = link
    /\ UNCHANGED <<eng, linkUp, pending, req, phase, released>>

\* The committed update stops the engine (the updater's `Stop`): it reports that it stopped and its
\* request link closes behind everything it wrote.
EStop ==
    /\ phase = "committed" /\ engState = "reported"
    /\ engState' = "stopped"
    /\ link' = Append(link, Frame(NoReq, "Eof"))
    /\ UNCHANGED <<eng, reports, linkUp, pending, req, phase, released>>

(***************************************************************************)
(* The daemon                                                              *)
(***************************************************************************)

\* The client's reader takes the next frame of an open link. A terminal event is filed to its
\* request (`file`), which leaves the client's table. The close, the engine's stop reported, ends
\* the link with the end proven (`end_link`): every request still in flight migrates as lost.
LinkRead ==
    /\ linkUp = "open" /\ link # <<>>
    /\ link' = Tail(link)
    /\ LET f == Head(link) IN
       CASE f.ev \in {"Fin", "Mig"} ->
                /\ pending' = pending \ {f.r}
                /\ req' = IF f.r \in pending
                              THEN [req EXCEPT ![f.r] = IF f.ev = "Fin" THEN "done" ELSE "migrating"]
                              ELSE req
                /\ UNCHANGED <<linkUp, phase>>
         [] f.ev = "Drained" ->
                /\ phase' = IF phase = "switching" THEN "drained" ELSE phase
                /\ UNCHANGED <<linkUp, pending, req>>
         [] f.ev = "Eof" ->
                /\ linkUp' = "ended"
                /\ pending' = {}
                /\ req' = [r \in Requests |-> IF r \in pending THEN "migrating" ELSE req[r]]
                /\ UNCHANGED phase
    /\ UNCHANGED <<eng, engState, reports, released>>

\* The core reads the engine's report on the process connection.
ReportRead ==
    /\ reports # <<>>
    /\ reports' = Tail(reports)
    /\ phase' = IF phase = "switching" THEN "drained" ELSE phase
    /\ UNCHANGED <<eng, engState, link, linkUp, pending, req, released>>

\* The update commits once the previous epoch drained: with no trial, at once.
Commit ==
    /\ phase = "drained"
    /\ phase' = "committed"
    /\ UNCHANGED <<eng, engState, link, reports, linkUp, pending, req, released>>

\* `follow_epoch` ends and lets go of the retired client: once nothing is in flight on it
\* (`release_drained`), or, with ReleaseAtCommit, at once. Its reference is the last: an open link
\* is detached, its end answers every request in flight with an error, and what the link still
\* carries is never read.
Release ==
    /\ phase = "committed" /\ ~released
    /\ "ReleaseAtCommit" \in Hazards \/ pending = {}
    /\ released' = TRUE
    /\ IF linkUp = "open"
           THEN /\ linkUp' = "detached"
                /\ link' = <<>>
                /\ pending' = {}
                /\ req' = [r \in Requests |-> IF r \in pending THEN "error" ELSE req[r]]
           ELSE UNCHANGED <<linkUp, link, pending, req>>
    /\ UNCHANGED <<eng, engState, reports, phase>>

\* A migratable request continues on the update's target, which completes it (the continuation the
\* RequestEvents model states).
Continue(r) ==
    /\ req[r] = "migrating"
    /\ req' = [req EXCEPT ![r] = "done"]
    /\ UNCHANGED <<eng, engState, link, reports, linkUp, pending, phase, released>>

Next ==
    \/ \E r \in Requests : EFinish(r) \/ EMigratable(r) \/ Continue(r)
    \/ EDrain \/ EReport \/ EStop
    \/ LinkRead \/ ReportRead \/ Commit \/ Release

Spec == Init /\ [][Next]_vars

\* Every step but a request's own finish and the drain's start progresses: the drain is the
\* update's, which always drains the previous epoch.
FairSpec ==
    /\ Spec
    /\ \A r \in Requests : WF_vars(EMigratable(r)) /\ WF_vars(Continue(r))
    /\ WF_vars(EDrain) /\ WF_vars(EReport) /\ WF_vars(EStop)
    /\ WF_vars(LinkRead) /\ WF_vars(ReportRead) /\ WF_vars(Commit) /\ WF_vars(Release)

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)

\* R1: no request in flight at the update ends with an error: each finishes on the engine or
\* migrates (the engine ended it migratable, or its stop was proven).
R1_NoError == \A r \in Requests : req[r] # "error"

\* R2: every request ends complete.
R2_RequestsEnd == <>(\A r \in Requests : req[r] = "done")

\* R3: the update lets go of the client: the wait for nothing in flight ends.
R3_Released == <>released

\* The core reads Drained, and the update may commit, while a request's end is still in transit.
\* A witness: violated with two channels, an invariant with ReportOnLink.
ReportOvertakesEnd == phase # "switching" /\ \E i \in DOMAIN link : link[i].ev \in {"Fin", "Mig"}
NoReportOvertakesEnd == ~ReportOvertakesEnd
=============================================================================
