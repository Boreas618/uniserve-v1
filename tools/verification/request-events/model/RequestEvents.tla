---------------------------- MODULE RequestEvents ----------------------------
(***************************************************************************)
(* The daemon's cross-engine continuation of one token request             *)
(* (`backends/daemon/src/leader/migration.rs`, `RequestEvents`), with the  *)
(* engines that serve it, the engine connection's `EventStream`, the       *)
(* response that consumes it (`node/choices.rs`, `node/responses.rs`) and  *)
(* the daemon's exec, which hands the stream and the request's record to   *)
(* the next image (`Choices::hand_over`, `Migrator::take_over`).           *)
(*                                                                         *)
(* Engine requests ("lives"). Each submission of the request, the first    *)
(* and every continuation, is one life: an engine request with the record  *)
(* it was submitted with (`gen0` generated tokens, whether it scores its   *)
(* prompt, whether it hands its KV off) and the journal of events it       *)
(* emitted, grouped into units (`EventStream::same_step`), which the engine *)
(* keeps for a takeover (`process/requests.rs`, `RequestStream::replay`).  *)
(* A token's value is its generation index: every draw of a token request  *)
(* follows its seed and its position alone, so the sequence the consumer   *)
(* would read without any migration is 1, 2, .., MaxGen, and the prompt    *)
(* scores are those of positions 0, 1, .., PromptLen - 1.                  *)
(*                                                                         *)
(* The daemon stream `st` reads one life's journal: `cur` is              *)
(* `EventStream::consumed`, `open` its `open`, and `filed` whether the     *)
(* life's terminal event is (or will be) filed to this connection, which   *)
(* closes the stream's channel after it (`engine/client/mod.rs`, `file`). *)
(* `re` is the `RequestEvents` state, `mig` the migration that a `recv`    *)
(* future is carrying out (`RequestEvents::migrate`, between its awaits),  *)
(* and `cons` what the response's consumer received.                       *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    PromptLen,      \* the prompt's positions (>= 1)
    MaxGen,         \* the tokens the request generates; its Finished follows the last
    MaxChunk,       \* prompt positions one prefill step computes at most
    MaxMigrations,  \* `migration_config.max_migrations`
    Causes,         \* migration causes the engines may end the request with
    MaxEnds,        \* engine-caused migratable ends (drain, loss, failed transfer)
    MaxExecs,       \* daemon execs during the request
    MaxIdles,       \* keep-alive expiries of the response's wait (`NextEvent::Idle`)
    Cancels,        \* whether the consumer may drop the response (disconnect, deadline, peer)
    RouteFails,     \* whether `RequestHold::ready` or the route may fail a continuation
    DropRecord,     \* whether an image may pass a stream over without its record
    LifeBound,      \* the most lives a behaviour submits; fairness ranges over 1..LifeBound,
                    \* and `TypeOK` checks the bound, so a bound too small fails as a safety
                    \* violation instead of leaving a later life without fairness
    Hazards

NONE == "none"
AllCauses == {"Drain", "Transfer", "Loss", "Handoff"}
\* The causes counted against `max_migrations`.
Counted == {"Loss", "Transfer"}

Min2(a, b) == IF a < b THEN a ELSE b
Max2(a, b) == IF a > b THEN a ELSE b

\* One event of a life's journal: kind `k`, unit `u`, and its fields: `Sched` its cached
\* positions `a`; `Scores` the prompt positions `a .. b - 1`; `Commit` the position `a`;
\* `Tok` the token `a`; `Mig` the cause `c`; `Fin` and `Err` none.
Ev(k, u, a, b, c) == [k |-> k, u |-> u, a |-> a, b |-> b, c |-> c]
NoEv == Ev(NONE, 0, 0, 0, NONE)
Terminal(e) == e.k \in {"Fin", "Mig", "Err"}

VARIABLES
    lives,      \* the engine requests, in submission order
    nextUnit,   \* the last unit number any engine wrote
    committed,  \* the furthest position any engine committed for the request
    ends,       \* engine-caused migratable ends so far
    st,         \* the daemon's EventStream of the life serving now
    re,         \* RequestEvents
    mig,        \* the migration a `recv` future is carrying out
    cons,       \* the response's consumer
    execs,      \* daemon execs so far
    idles,      \* keep-alive expiries so far
    spent,      \* migrations counted against `max_migrations` over the request's whole life
    adopted     \* the number of lives when an image took the stream over without its record; 0 if none

vars == <<lives, nextUnit, committed, ends, st, re, mig, cons, execs, idles, spent, adopted>>

\* No migration in progress. `rec` is the record a migration's continuation was made from
\* (`continuation`), which the request's record becomes once the continuation is submitted.
NoRec == [score |-> FALSE, transfer |-> FALSE, resume |-> 0]
NoMig == [stage |-> NONE, cause |-> NONE, life |-> 0, rec |-> NoRec]

\* A life submitted with `gen0` generated tokens, asking for prompt scores (`score`), handing its
\* KV off (`transfer`), with the record's position `resume`. One that generated tokens continues
\* its decode (an engine scores no prompt of a record with tokens); one that scores its prompt
\* reads no cached prefix and computes it from its start; any other maps the blocks below the
\* record's position (`CacheResume::num_computed_tokens`), less the last prompt position, which
\* is always computed.
NewLife(gen0, score, transfer, resume) ==
    LET scored == score /\ gen0 = 0
        cached == IF scored THEN 0 ELSE Min2(resume, PromptLen - 1)
    IN [gen0 |-> gen0, score |-> scored, transfer |-> transfer /\ gen0 = 0,
        pos |-> IF gen0 > 0 THEN PromptLen ELSE cached, cached |-> cached, declared |-> resume,
        made |-> 0, status |-> "running", adm |-> FALSE, journal |-> <<>>]

-----------------------------------------------------------------------------
(* Engines *)

Running(l) == lives[l].status = "running"

\* The positions events commit: an admission's hit, a prompt commit, every position before a
\* published token.
CommitOf(e) ==
    CASE e.k = "Sched" -> e.a
      [] e.k = "Commit" -> e.a
      [] e.k = "Tok" -> PromptLen + e.a - 1
      [] OTHER -> 0

\* The furthest position the events `evs` commit, 0 for none.
MaxCommit(evs) ==
    CHOOSE m \in {0} \cup {CommitOf(evs[i]) : i \in DOMAIN evs} :
        \A i \in DOMAIN evs : CommitOf(evs[i]) <= m

\* A life writes `evs` as one unit; `drained` counts an engine-caused end. The action states the
\* life's own update.
Emit(evs, drained) ==
    /\ nextUnit' = nextUnit + 1
    /\ committed' = Max2(committed, MaxCommit(evs))
    /\ ends' = IF drained THEN ends + 1 ELSE ends

\* The terminal a step's unit may end with by a drain (`End::Evicted` appends it to the unit).
DrainEnds == IF "Drain" \in Causes /\ ends < MaxEnds THEN {NONE, "Drain"} ELSE {NONE}

EAdmit(l) ==
    /\ Running(l) /\ ~lives[l].adm
    /\ Emit(<<Ev("Sched", nextUnit + 1, lives[l].cached, 0, NONE)>>, FALSE)
    /\ lives' = [lives EXCEPT ![l].journal = @ \o <<Ev("Sched", nextUnit + 1, lives[l].cached, 0, NONE)>>,
                              ![l].adm = TRUE]
    /\ UNCHANGED <<st, re, mig, cons, execs, idles, spent, adopted>>

\* One prefill step of `n` positions: the scores of its chunk when the life scores its prompt,
\* then a commit of the prompt positions, or the first token when the prompt is complete. A
\* life that hands its KV off ends with the first token's unit (`End::Handed`).
EPrefill(l, n, endc) ==
    LET L == lives[l]
        u == nextUnit + 1
        b == Min2(L.pos + n, PromptLen)
        t == L.gen0 + L.made + 1
        scores == IF L.score THEN <<Ev("Scores", u, L.pos, b, NONE)>> ELSE <<>>
        last == b = PromptLen
        handed == last /\ L.transfer /\ t < MaxGen
        finished == last /\ t = MaxGen
        body == IF last THEN <<Ev("Tok", u, t, 0, NONE)>> ELSE <<Ev("Commit", u, b, 0, NONE)>>
        tail == CASE finished -> <<Ev("Fin", u, 0, 0, NONE)>>
                  [] handed -> <<Ev("Mig", u, 0, 0, "Handoff")>>
                  [] endc = "Drain" -> <<Ev("Mig", u, 0, 0, "Drain")>>
                  [] OTHER -> <<>>
    IN /\ Running(l) /\ L.adm /\ L.pos < PromptLen
       /\ endc \in DrainEnds
       /\ (endc = "Drain" => ~finished /\ ~handed)
       /\ Emit(scores \o body \o tail, endc = "Drain")
       /\ lives' = [lives EXCEPT ![l].journal = @ \o scores \o body \o tail,
                                 ![l].status = CASE finished -> "finished"
                                                 [] handed \/ endc = "Drain" -> "migratable"
                                                 [] OTHER -> "running",
                                 ![l].pos = b,
                                 ![l].made = IF last THEN @ + 1 ELSE @]
       /\ UNCHANGED <<st, re, mig, cons, execs, idles, spent, adopted>>

\* One decode step: a token, and the Finished after the last one.
EDecode(l, endc) ==
    LET L == lives[l]
        u == nextUnit + 1
        t == L.gen0 + L.made + 1
        finished == t = MaxGen
        evs == <<Ev("Tok", u, t, 0, NONE)>>
               \o (CASE finished -> <<Ev("Fin", u, 0, 0, NONE)>>
                     [] endc = "Drain" -> <<Ev("Mig", u, 0, 0, "Drain")>>
                     [] OTHER -> <<>>)
        status == CASE finished -> "finished" [] endc = "Drain" -> "migratable" [] OTHER -> "running"
    IN /\ Running(l) /\ L.adm /\ L.pos = PromptLen /\ t <= MaxGen
       /\ endc \in DrainEnds
       /\ (endc = "Drain" => ~finished)
       /\ Emit(evs, endc = "Drain")
       /\ lives' = [lives EXCEPT ![l].journal = @ \o evs, ![l].status = status, ![l].made = @ + 1]
       /\ UNCHANGED <<st, re, mig, cons, execs, idles, spent, adopted>>

\* The request leaves its engine on its own: a drain of a queued or running request, a loss of
\* its workers (the connection's `end_link` files it), a failed transfer.
EEnd(l, c) ==
    /\ Running(l)
    /\ c \in Causes \ {"Handoff"}
    /\ ends < MaxEnds
    /\ Emit(<<Ev("Mig", nextUnit + 1, 0, 0, c)>>, TRUE)
    /\ lives' = [lives EXCEPT ![l].journal = @ \o <<Ev("Mig", nextUnit + 1, 0, 0, c)>>,
                              ![l].status = "migratable"]
    /\ UNCHANGED <<st, re, mig, cons, execs, idles, spent, adopted>>

EngineStep(l) ==
    \/ EAdmit(l)
    \/ \E n \in 1..MaxChunk : EPrefill(l, n, NONE)
    \/ EDecode(l, NONE)

EngineNext ==
    \E l \in DOMAIN lives :
        \/ EngineStep(l)
        \/ \E n \in 1..MaxChunk : EPrefill(l, n, "Drain")
        \/ EDecode(l, "Drain")
        \/ \E c \in Causes : EEnd(l, c)

-----------------------------------------------------------------------------
(* The daemon's stream and RequestEvents *)

\* `st.life = 0`: no stream, for a request an exec handed over with its migration pending
\* (`RequestEvents::stream` is `None`).
Jn == IF st.life = 0 THEN <<>> ELSE lives[st.life].journal
Avail == st.cur < Len(Jn)
NextEv == Jn[st.cur + 1]
\* The connection filed the life's terminal event and the stream took it: its channel is closed
\* and `poll_recv` returns `None`; with no stream, `poll_step` ends the same way.
Closed == st.life = 0 \/ (st.cur = Len(Jn) /\ Len(Jn) > 0 /\ Terminal(Jn[Len(Jn)]) /\ st.filed)

\* `EventStream::observe`: counts the event and finishes the stream on a terminal one.
TakeSt == [st EXCEPT !.cur = @ + 1, !.lastU = NextEv.u, !.open = @ /\ ~Terminal(NextEv)]

\* `RequestEvents::pends` and `unrepeated`: what the consumer receives of `e`, with the state.
Pends(r, e) ==
    CASE e.k = "Mig" /\ "KeepMigratable" \notin Hazards ->
            [r |-> [r EXCEPT !.pending = e.c], out |-> NoEv]
      [] e.k = "Commit" ->
            [r |-> [r EXCEPT !.num = Max2(@, e.a)], out |-> NoEv]
      [] e.k = "Sched" /\ r.resumed /\ (r.scheduled \/ "DropFirstScheduled" \in Hazards) ->
            [r |-> [r EXCEPT !.resumed = FALSE], out |-> NoEv]
      [] e.k = "Scores" /\ r.rep > 0 /\ "KeepRepeatedScores" \notin Hazards ->
            LET d == Min2(r.rep, e.b - e.a)
            IN [r |-> [r EXCEPT !.rep = @ - d],
                out |-> IF e.a + d < e.b THEN [e EXCEPT !.a = e.a + d] ELSE NoEv]
      [] OTHER -> [r |-> r, out |-> e]

\* `RequestEvents::observe` (with `keep` and `finish`) of a delivered event.
Observe(r, e) ==
    CASE e.k = "Sched" -> [r EXCEPT !.scheduled = TRUE, !.num = Max2(@, e.a)]
      [] e.k = "Scores" -> [r EXCEPT !.pp = @ + (e.b - e.a)]
      [] e.k = "Tok" ->
            IF r.hasRec
            THEN [r EXCEPT !.toks = Append(@, e.a),
                           !.num = Max2(@, PromptLen + Len(r.toks)
                                           + (IF "ReachPastToken" \in Hazards THEN 1 ELSE 0))]
            ELSE r
      [] Terminal(e) -> [r EXCEPT !.open = FALSE, !.hasRec = FALSE]
      [] OTHER -> r

\* What the consumer holds after receiving `e`; a terminal event ends the choice
\* (`Choices::deliver`).
Receive(c, e, phase) ==
    [c EXCEPT
        !.toks = IF e.k = "Tok" THEN Append(@, e.a) ELSE @,
        !.scores = IF e.k = "Scores" THEN @ \o [i \in 1..(e.b - e.a) |-> e.a + i - 1] ELSE @,
        !.nsched = IF e.k = "Sched" THEN @ + 1 ELSE @,
        !.migs = IF e.k = "Mig" THEN @ + 1 ELSE @,
        !.terms = IF Terminal(e) THEN @ + 1 ELSE @,
        !.term = CASE e.k = "Fin" -> "Finished" [] e.k = "Err" -> "Error"
                   [] e.k = "Mig" -> "Migratable" [] OTHER -> @,
        !.phase = IF Terminal(e) THEN "done" ELSE phase]

\* The Error the stream ends with when the request does not migrate (`migrate`'s `Err`, which
\* `next_event` delivers).
Fail(r) ==
    LET e == Ev("Err", 0, 0, 0, NONE)
    IN /\ re' = Observe(r, e)
       /\ cons' = Receive(cons, e, "done")
       /\ mig' = NoMig

\* Dropping the `recv` future in the middle of a migration: a submission waiting for its
\* acceptance drops its new stream, which cancels the new life (`EngineClient::submit`).
AbandonLives ==
    IF mig.stage = "accept" /\ lives[mig.life].status = "running"
    THEN [lives EXCEPT ![mig.life].status = "cancelled"]
    ELSE lives

-----------------------------------------------------------------------------
(* The consumer: `Choices::recv` (`poll_step`, then `recv` for a migration), the response's
   batch of one step (`same_step`) and its format, and the environment's pause, keep-alive
   expiry and cancellation of the response's wait. *)

Live == cons.term = NONE

\* `poll_step` (or `next_event`'s `stream.recv`) takes the next event.
PollTake ==
    /\ Live /\ cons.phase \in {"top", "poll"}
    /\ re.pending = NONE /\ Avail
    /\ LET p == Pends(re, NextEv)
       IN /\ st' = TakeSt
          /\ IF p.out = NoEv
             THEN re' = p.r /\ cons' = [cons EXCEPT !.phase = "poll"]
             ELSE re' = Observe(p.r, p.out) /\ cons' = Receive(cons, p.out, "batch")
    /\ UNCHANGED <<lives, nextUnit, committed, ends, mig, execs, idles, spent, adopted>>

\* The stream's channel closed with no event for the consumer: `poll_step` returns
\* `Step::Ended` (`next_event` `None`), and the choice ends without a terminal event
\* (`Choices::ended`).
PollEnded ==
    /\ Live /\ cons.phase \in {"top", "poll"}
    /\ re.pending = NONE /\ ~Avail /\ Closed
    /\ re' = [re EXCEPT !.open = FALSE, !.hasRec = FALSE]
    /\ cons' = [cons EXCEPT !.term = "Ended", !.phase = "done"]
    /\ UNCHANGED <<lives, nextUnit, committed, ends, st, mig, execs, idles, spent, adopted>>

\* Nothing to take yet: the poll is pending.
PollWait ==
    /\ Live /\ cons.phase = "poll"
    /\ re.pending = NONE /\ ~Avail /\ ~Closed
    /\ cons' = [cons EXCEPT !.phase = "top"]
    /\ UNCHANGED <<lives, nextUnit, committed, ends, st, re, mig, execs, idles, spent, adopted>>

\* `Step::Migrate`, then `recv`: `next_event` carries the pending migration out, and `migrate`
\* checks, in the same poll, whether the request migrates. The migration stays pending until
\* its continuation is submitted (`MigAccept`) or refused (`Fail`). Under the hazard
\* `DropPendingOnAbandon` it is taken out of the request's events here (`pending.take()`) and
\* counted at once, so that only the `recv` future carrying it out holds it. A request with no
\* record or no hold (one an image took over without its record) does not migrate
\* (`let (Some(record), Some(hold))`); the hazard `MigrateWithoutRecord` removes that guard.
Dropping == "DropPendingOnAbandon" \in Hazards
MigStart ==
    /\ Live /\ cons.phase \in {"top", "poll"}
    /\ re.pending # NONE
    /\ LET c == re.pending
           r0 == [re EXCEPT !.pending = NONE]
       IN IF ~re.open
             \/ ((~re.hasRec \/ ~re.hold) /\ "MigrateWithoutRecord" \notin Hazards)
             \/ (c \in Counted /\ re.counted >= MaxMigrations /\ "SkipBudget" \notin Hazards)
          THEN Fail(r0) /\ UNCHANGED spent
          ELSE /\ re' = IF Dropping
                         THEN [r0 EXCEPT !.counted = IF c \in Counted THEN @ + 1 ELSE @]
                         ELSE re
               /\ spent' = IF Dropping /\ c \in Counted THEN spent + 1 ELSE spent
               /\ mig' = [stage |-> "ready", cause |-> c, life |-> 0, rec |-> NoRec]
               /\ cons' = [cons EXCEPT !.phase = "mig"]
    /\ UNCHANGED <<lives, nextUnit, committed, ends, st, execs, idles, adopted>>

\* The hold (a drain's or a failed transfer's) or the route (a loss's or a handoff's) yields an
\* engine, `continuation` makes the record the continuation, and the client submits it: the new
\* life exists, its stream waits for the acceptance. Or no engine will serve: the request ends
\* with an Error.
MigReady ==
    /\ Live /\ cons.phase = "mig" /\ mig.stage = "ready"
    /\ \/ RouteFails /\ Fail([re EXCEPT !.pending = NONE]) /\ UNCHANGED <<lives, spent>>
       \/ LET c == mig.cause
              r1 == [re EXCEPT !.score = IF Len(re.toks) > 0 THEN FALSE ELSE @,
                               !.transfer = IF c = "Handoff" THEN FALSE ELSE @,
                               !.resume = Max2(@, re.num)]
              \* A continuation the schedule routes as a new request (one lost before its first
              \* token) hands its KV off when its route names a decode replica.
              routed == IF c = "Loss" /\ Len(re.toks) = 0 /\ "Handoff" \in Causes
                        THEN BOOLEAN
                        ELSE IF c \in {"Loss", "Handoff"} THEN {FALSE} ELSE {r1.transfer}
          IN \E tr \in routed :
                LET r2 == [r1 EXCEPT !.transfer = tr]
                    gen0 == IF "ForgetTokens" \in Hazards THEN 0 ELSE Len(r2.toks)
                IN /\ lives' = Append(lives, NewLife(gen0, r2.score, r2.transfer, r2.resume))
                   /\ mig' = [mig EXCEPT !.stage = "accept", !.life = Len(lives) + 1,
                                         !.rec = [score |-> r2.score, transfer |-> r2.transfer,
                                                  resume |-> r2.resume]]
                   /\ UNCHANGED <<re, cons, spent>>
    /\ UNCHANGED <<nextUnit, committed, ends, st, execs, idles, adopted>>

\* The acceptance arrives: the continuation is submitted, so the record becomes the one it was
\* made from, a counted cause is counted and the migration is no longer pending; `continue_on`
\* goes on with the new life's stream, whose prompt scores repeat those the consumer received,
\* and `resumed` is set.
MigAccept ==
    /\ Live /\ cons.phase = "mig" /\ mig.stage = "accept"
    /\ LET counted == ~Dropping /\ mig.cause \in Counted
       IN /\ re' = [re EXCEPT !.score = mig.rec.score, !.transfer = mig.rec.transfer,
                              !.resume = mig.rec.resume, !.pending = NONE,
                              !.counted = IF counted THEN @ + 1 ELSE @,
                              !.rep = re.pp, !.resumed = TRUE]
          /\ spent' = IF counted THEN spent + 1 ELSE spent
    /\ st' = [life |-> mig.life, cur |-> 0, open |-> TRUE, filed |-> TRUE, lastU |-> 0]
    /\ mig' = NoMig
    /\ cons' = [cons EXCEPT !.phase = "top"]
    \* The previous life's stream, dropped here, ended with its migratable event.
    /\ lives' = IF st.life # 0 /\ st.open /\ Running(st.life)
                THEN [lives EXCEPT ![st.life].status = "cancelled"]
                ELSE lives
    /\ UNCHANGED <<nextUnit, committed, ends, execs, idles, adopted>>

\* The response batches the rest of the step's unit (`same_step`), which stops at a pending
\* migration.
Batch ==
    /\ Live /\ cons.phase = "batch"
    /\ IF re.pending # NONE \/ ~Avail \/ NextEv.u # st.lastU
       THEN /\ cons' = [cons EXCEPT !.phase = "fmt"]
            /\ UNCHANGED <<st, re>>
       ELSE LET p == Pends(re, NextEv)
            IN /\ st' = TakeSt
               /\ IF p.out = NoEv
                  THEN re' = p.r /\ UNCHANGED cons
                  ELSE re' = Observe(p.r, p.out) /\ cons' = Receive(cons, p.out, "batch")
    /\ UNCHANGED <<lives, nextUnit, committed, ends, mig, execs, idles, spent, adopted>>

\* The step is formatted and written; the response head is out.
Fmt ==
    /\ Live /\ cons.phase = "fmt"
    /\ cons' = [cons EXCEPT !.phase = "top", !.wrote = TRUE]
    /\ UNCHANGED <<lives, nextUnit, committed, ends, st, re, mig, execs, idles, spent, adopted>>

ConsumerStep == PollTake \/ PollEnded \/ PollWait \/ MigStart \/ MigReady \/ MigAccept \/ Batch \/ Fmt

\* The stream waited its keep-alive (`NextEvent::Idle`): `tokio::time::timeout` drops the `recv`
\* future, with the migration it was carrying out, and the response waits again.
Idle ==
    /\ Live /\ cons.phase = "mig" /\ cons.wrote
    /\ idles < MaxIdles
    /\ lives' = AbandonLives
    /\ mig' = NoMig
    /\ cons' = [cons EXCEPT !.phase = "top"]
    /\ idles' = idles + 1
    /\ UNCHANGED <<nextUnit, committed, ends, st, re, execs, spent, adopted>>

\* The consumer drops the response (a disconnect, the head's deadline, the peer): every open
\* choice is cancelled (`RequestEvents::cancel`, `EventStream::cancel_at_consumed_prefix`).
Cancel ==
    /\ Cancels /\ Live /\ cons.phase \in {"top", "mig", "fmt"}
    /\ LET l1 == AbandonLives
       IN lives' = IF st.life # 0 /\ st.open /\ l1[st.life].status = "running"
                      /\ "CancelSkipsEngine" \notin Hazards
                   THEN [l1 EXCEPT ![st.life].status = "cancelled"]
                   ELSE l1
    /\ st' = [st EXCEPT !.open = FALSE]
    /\ re' = [re EXCEPT !.open = FALSE, !.hasRec = FALSE, !.pending = NONE]
    /\ mig' = NoMig
    /\ cons' = [cons EXCEPT !.term = "Cancelled", !.phase = "done"]
    /\ UNCHANGED <<nextUnit, committed, ends, execs, idles, spent, adopted>>

\* A daemon exec: the pause reaches the response at the top of its loop or in its wait (the
\* biased `select!` drops the `recv` future, with any migration it was carrying out); the image
\* hands the request over (`RequestEvents::hand_over`): its record (`record`), what its events
\* carry (`Continuity`: the pending migration, whether the consumer read the scheduling, the
\* prompt positions it received and those the stream still drops, the migrations counted), and
\* the engine stream at the events the consumer took, unless a migration is pending, whose
\* engine ended the request. The next image takes it over (`Migrator::take_over`): a pending
\* migration with no stream, else the engine's stream (`EngineClient::take_over`), whose
\* journal past that position the engine replays.
\*
\* The hazards restore what an image carried before: `DropPendingOnAbandon` hands the stream
\* over past its migratable event with no migration (the `recv` future held it), and the
\* consumer's scheduling as `consumed > 0`; `ResetPositionsOnExec` carries no prompt positions;
\* `ResetCountOnExec` no count.
Exec ==
    /\ Live /\ cons.phase \in {"top", "mig"}
    /\ execs < MaxExecs
    /\ re.open
    /\ st.life # 0 \/ re.pending # NONE
    /\ LET l1 == AbandonLives
           kept == IF DropRecord THEN {re.hasRec, FALSE} ELSE {re.hasRec}
           resume == Max2(re.resume, re.num)
           \* What survives the image: under `DropPendingOnAbandon` a migration the dropped
           \* future carried out is lost with it.
           pending == IF Dropping THEN NONE ELSE re.pending
           scheduled == IF Dropping THEN st.cur > 0 ELSE re.scheduled
       IN \E withRecord \in kept :
            /\ lives' = l1
            \* The engine replays the journal past `cur` to the new front, and files there the
            \* events the life writes from now on.
            /\ st' = IF pending # NONE
                     THEN [life |-> 0, cur |-> 0, open |-> TRUE, filed |-> TRUE, lastU |-> 0]
                     ELSE [life |-> st.life, cur |-> st.cur, open |-> TRUE,
                           filed |-> l1[st.life].status = "running" \/ st.cur < Len(Jn),
                           lastU |-> 0]
            /\ re' = [hasRec |-> withRecord,
                      toks |-> IF withRecord THEN re.toks ELSE <<>>,
                      score |-> re.score, transfer |-> re.transfer,
                      resume |-> IF withRecord THEN resume ELSE 0,
                      num |-> IF withRecord THEN resume ELSE 0,
                      hold |-> withRecord,
                      counted |-> IF "ResetCountOnExec" \in Hazards THEN 0 ELSE re.counted,
                      pending |-> pending,
                      resumed |-> scheduled, scheduled |-> scheduled,
                      pp |-> IF "ResetPositionsOnExec" \in Hazards THEN 0 ELSE re.pp,
                      rep |-> IF "ResetPositionsOnExec" \in Hazards THEN 0 ELSE re.rep,
                      open |-> TRUE]
            /\ adopted' = IF ~withRecord /\ adopted = 0 THEN Len(lives) ELSE adopted
    /\ mig' = NoMig
    /\ cons' = [cons EXCEPT !.phase = "top"]
    /\ execs' = execs + 1
    /\ UNCHANGED <<nextUnit, committed, ends, idles, spent>>

-----------------------------------------------------------------------------

Init ==
    /\ \E score \in BOOLEAN, transfer \in (IF "Handoff" \in Causes THEN BOOLEAN ELSE {FALSE}) :
        /\ lives = <<NewLife(0, score, transfer, 0)>>
        /\ re = [hasRec |-> TRUE, toks |-> <<>>, score |-> score, transfer |-> transfer,
                 resume |-> 0, num |-> 0, hold |-> TRUE, counted |-> 0, pending |-> NONE,
                 resumed |-> FALSE, scheduled |-> FALSE, pp |-> 0, rep |-> 0, open |-> TRUE]
        /\ cons = [toks |-> <<>>, scores |-> <<>>, nsched |-> 0, migs |-> 0, terms |-> 0,
                   term |-> NONE, phase |-> "top", wrote |-> FALSE, asked |-> score]
    /\ nextUnit = 0
    /\ committed = 0
    /\ ends = 0
    /\ st = [life |-> 1, cur |-> 0, open |-> TRUE, filed |-> TRUE, lastU |-> 0]
    /\ mig = NoMig
    /\ execs = 0
    /\ idles = 0
    /\ spent = 0
    /\ adopted = 0

Next ==
    \/ EngineNext
    \/ ConsumerStep
    \/ Idle
    \/ Cancel
    \/ Exec

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------

Phases == {"top", "poll", "mig", "batch", "fmt", "done"}
Terms == {NONE, "Finished", "Error", "Ended", "Cancelled", "Migratable"}
Statuses == {"running", "finished", "migratable", "cancelled"}

TypeOK ==
    /\ lives \in Seq([gen0 : Nat, score : BOOLEAN, transfer : BOOLEAN, pos : Nat, cached : Nat,
                      declared : Nat, made : Nat, status : Statuses, adm : BOOLEAN,
                      journal : Seq([k : STRING, u : Nat, a : Nat, b : Nat, c : STRING])])
    /\ Len(lives) \in 1..LifeBound
    /\ st.life \in {0} \cup DOMAIN lives /\ st.cur \in 0..Len(Jn)
    /\ re.pending \in {NONE} \cup AllCauses
    /\ mig.stage \in {NONE, "ready", "accept"}
    /\ cons.phase \in Phases /\ cons.term \in Terms
    /\ committed \in Nat /\ spent \in Nat
=============================================================================
