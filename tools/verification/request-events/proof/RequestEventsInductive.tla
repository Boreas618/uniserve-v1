----------------------- MODULE RequestEventsInductive ------------------------
(***************************************************************************)
(* Inductive invariant `IndInv` of RequestEvents under `Design`            *)
(* (`Hazards = {}`) and `Sizes`. It implies E2_NoMigratable,               *)
(* E2_OneTerminal, E3 and E6. `TypeOK`'s bound on the lives of a behaviour *)
(* (`LifeBound`) is a device of the model checker's fairness and is not    *)
(* part of it.                                                             *)
(***************************************************************************)
EXTENDS RequestEventsSafety

Design == Hazards = {}

Sizes ==
    /\ PromptLen \in Nat /\ PromptLen >= 1
    /\ MaxGen \in Nat /\ MaxGen >= 1
    /\ MaxChunk \in Nat
    /\ MaxMigrations \in Nat
    /\ Causes \subseteq AllCauses
    /\ MaxEnds \in Nat /\ MaxExecs \in Nat /\ MaxIdles \in Nat
    /\ Cancels \in BOOLEAN /\ RouteFails \in BOOLEAN /\ DropRecord \in BOOLEAN

EvKinds == {"Sched", "Scores", "Commit", "Tok", "Mig", "Fin", "Err", NONE}
CauseVals == {NONE} \cup AllCauses
EvRec == [k : EvKinds, u : Nat, a : Nat, b : Nat, c : CauseVals]
LifeRec == [gen0 : Nat, score : BOOLEAN, transfer : BOOLEAN, pos : Nat, cached : Nat,
            declared : Nat, made : Nat, status : Statuses, adm : BOOLEAN, journal : Seq(EvRec)]
StRec == [life : Nat, cur : Nat, open : BOOLEAN, filed : BOOLEAN, lastU : Nat]
RecRec == [score : BOOLEAN, transfer : BOOLEAN, resume : Nat]
ReRec == [hasRec : BOOLEAN, toks : Seq(Nat), score : BOOLEAN, transfer : BOOLEAN, resume : Nat,
          num : Nat, hold : BOOLEAN, counted : Nat, pending : CauseVals, resumed : BOOLEAN,
          scheduled : BOOLEAN, pp : Nat, rep : Nat, open : BOOLEAN]
MigRec == [stage : {NONE, "ready", "accept"}, cause : CauseVals, life : Nat, rec : RecRec]
ConsRec == [toks : Seq(Nat), scores : Seq(Nat), nsched : Nat, migs : Nat, terms : Nat,
            term : Terms, phase : Phases, wrote : BOOLEAN, asked : BOOLEAN]

Last == Len(lives)
Runs(l) == lives[l].status = "running"

\* The types of the state, and the events an engine writes: no Error, no empty event, a chunk of
\* scores of at least one position, a migratable end with its cause.
TypeInv ==
    /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1
    /\ st \in StRec /\ st.life \in 0..Len(lives) /\ st.cur \in 0..Len(Jn)
    /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
    /\ nextUnit \in Nat /\ ends \in Nat /\ execs \in Nat /\ idles \in Nat
    /\ spent \in Nat /\ adopted \in Nat
    /\ \A l \in 1..Len(lives) : \A i \in 1..Len(lives[l].journal) :
          LET e == lives[l].journal[i]
          IN /\ e.k \in {"Sched", "Scores", "Commit", "Tok", "Mig", "Fin"}
             /\ (e.k = "Scores" => e.a < e.b)
             /\ (e.k = "Mig" => e.c \in AllCauses)

\* A migration in progress belongs to the response's `recv` (`mig`), carries the pending
\* migration, and was admitted by the budget.
MigInv ==
    /\ mig.stage # NONE => cons.phase = "mig" /\ re.pending = mig.cause /\ re.pending # NONE
    /\ cons.phase = "mig" => mig.stage # NONE
    /\ spent = re.counted /\ re.counted <= MaxMigrations
    /\ mig.stage # NONE /\ mig.cause \in Counted => re.counted < MaxMigrations

\* The consumer counted one terminal event exactly when its response ended with one.
TermInv ==
    /\ cons.migs = 0
    /\ cons.terms = IF cons.term \in {"Finished", "Error", "Migratable"} THEN 1 ELSE 0

\* Only the last life may run, with no terminal event in its journal; the stream reads the last
\* life unless a migration is pending or accepted; an accepted continuation is the last life; the
\* last life no longer runs while a migration is pending and not accepted; no stream means a
\* pending migration; a stream that took its terminal event reads a life that no longer runs.
LifeInv ==
    /\ \A l \in 1..Len(lives) :
          Runs(l) => /\ l = Last
                     /\ \A i \in 1..Len(lives[l].journal) : ~Terminal(lives[l].journal[i])
    /\ cons.term = NONE /\ st.life # 0 /\ mig.stage # "accept" /\ re.pending = NONE
           => st.life = Last
    /\ mig.stage = "accept" => mig.life = Last /\ st.life # Last
    /\ st.life = 0 /\ cons.term = NONE => re.pending # NONE
    /\ re.pending # NONE /\ mig.stage # "accept" => ~Runs(Last)
    /\ st.life # 0 /\ ~st.open => ~Runs(st.life)

IndInv ==
    /\ TypeInv
    /\ MigInv
    /\ TermInv
    /\ LifeInv
    /\ E3_NoOrphan

-----------------------------------------------------------------------------
(* The invariants that give E1 (tokens and scores), E2_EndsWithTerminal, E2_ScheduledFirst, E4
   and E5: what every journal holds (`Journal`), and what the stream, the request's events and the
   consumer hold of it (`OrderInv`, `TokInv`, `ScoreInv`, `CommitInv`). *)

\* A life the engine admitted starts its journal with its scheduling; any other wrote nothing but
\* its migratable end.
OrderLife(L) ==
    IF L.adm
    THEN Len(L.journal) >= 1 /\ L.journal[1].k = "Sched"
    ELSE \A i \in 1..Len(L.journal) : L.journal[i].k = "Mig"

\* A life's tokens are `gen0 + 1 .. gen0 + made` in order, within `MaxGen`, and its Finished
\* follows the token `MaxGen`; a life still in its prompt generated nothing.
TokLife(L) ==
    LET J == L.journal
    IN /\ L.pos <= PromptLen
       /\ L.pos < PromptLen => L.gen0 = 0 /\ L.made = 0
       /\ L.gen0 + L.made <= MaxGen
       /\ \A i \in 1..Len(J) : J[i].k = "Tok" => L.gen0 < J[i].a /\ J[i].a <= L.gen0 + L.made
       /\ \A i, j \in 1..Len(J) : i < j /\ J[i].k = "Tok" /\ J[j].k = "Tok" => J[i].a < J[j].a
       /\ \A v \in (L.gen0 + 1)..(L.gen0 + L.made) : \E i \in 1..Len(J) : J[i].k = "Tok" /\ J[i].a = v
       /\ \A i \in 1..Len(J) : J[i].k = "Fin" => i >= 2 /\ J[i - 1].k = "Tok" /\ J[i - 1].a = MaxGen

\* A life's chunks of scores are its own (it scores its prompt), contiguous from position 0 and
\* below its prefill's position, which a chunk reaches; its tokens follow the chunk that reaches
\* the prompt's end.
ScoreLife(L) ==
    LET J == L.journal
    IN /\ \A i \in 1..Len(J) :
             J[i].k = "Scores" =>
                /\ L.score
                /\ J[i].b <= L.pos
                /\ J[i].a = 0 \/ \E j \in 1..(i - 1) : J[j].k = "Scores" /\ J[j].b = J[i].a
       /\ \A i, j \in 1..Len(J) : i < j /\ J[i].k = "Scores" /\ J[j].k = "Scores" => J[i].b <= J[j].a
       /\ L.score /\ L.pos > 0 => \E j \in 1..Len(J) : J[j].k = "Scores" /\ J[j].b = L.pos
       /\ L.score =>
             \A i \in 1..Len(J) :
                J[i].k = "Tok" => \E j \in 1..(i - 1) : J[j].k = "Scores" /\ J[j].b = PromptLen

\* A life's events and its declared position commit at most `committed`.
CommitLife(L) ==
    /\ \A i \in 1..Len(L.journal) : CommitOf(L.journal[i]) <= committed
    /\ L.declared <= committed

Journal(L) == OrderLife(L) /\ TokLife(L) /\ ScoreLife(L) /\ CommitLife(L)
JournalInv == \A l \in 1..Len(lives) : Journal(lives[l])

\* A stream that took a terminal event of a response still live has a migration pending; the
\* stream of an admitted life the consumer read from has passed its scheduling, and the consumer
\* read a scheduling before any token; a request taken over without its record keeps no record
\* and its last engine.
OrderInv ==
    /\ cons.term # "Ended"
    /\ st.life # 0 /\ st.cur >= 1 /\ cons.term = NONE /\ Terminal(Jn[st.cur]) => re.pending # NONE
    /\ st.life # 0 /\ st.cur >= 1 /\ lives[st.life].adm => re.scheduled
    /\ re.scheduled => cons.nsched > 0
    /\ Len(cons.toks) > 0 => cons.nsched > 0
    /\ adopted # 0 => ~re.hasRec /\ Len(lives) = adopted /\ mig.stage = NONE

\* The consumer's tokens are `1 .. n`, the record's tokens while it has one, and the generated
\* tokens of an accepted continuation; the stream's life starts at most at `n` and reaches it, and
\* its journal holds the tokens up to `n` at the events the stream took and those after `n` past
\* them.
TokInv ==
    /\ E1_TokensExact
    /\ Len(cons.toks) <= MaxGen
    /\ E1_FinishedWhole
    /\ re.hasRec => re.toks = cons.toks
    /\ mig.stage # NONE => re.hasRec /\ re.hold /\ re.open
    /\ mig.stage = "accept" => lives[mig.life].gen0 = Len(cons.toks)
    /\ st.life # 0 =>
          /\ lives[st.life].gen0 <= Len(cons.toks)
          /\ Len(cons.toks) <= lives[st.life].gen0 + lives[st.life].made
          /\ \A i \in 1..st.cur : Jn[i].k = "Tok" => Jn[i].a <= Len(cons.toks)
          /\ \A i \in (st.cur + 1)..Len(Jn) : Jn[i].k = "Tok" => Jn[i].a > Len(cons.toks)

\* The consumer's scores are `0 .. pp - 1`; the stream's life passed position `pp - rep` at the
\* events the stream took, which the rest of its journal starts from; a request that asked for
\* scores has them all once it has a token, and until then its record and its stream's life score
\* the prompt.
ScoreInv ==
    /\ re.rep <= re.pp /\ re.pp <= PromptLen
    /\ cons.scores = [i \in 1..re.pp |-> i - 1]
    /\ st.life # 0 =>
          /\ \A i \in 1..st.cur : Jn[i].k = "Scores" => Jn[i].b + re.rep <= re.pp
          /\ \A i \in (st.cur + 1)..Len(Jn) : Jn[i].k = "Scores" => Jn[i].a + re.rep >= re.pp
          /\ lives[st.life].score => re.pp <= lives[st.life].pos + re.rep
    /\ cons.asked /\ Len(cons.toks) > 0 => re.pp = PromptLen
    /\ cons.asked /\ Len(cons.toks) = 0 /\ st.life # 0 => lives[st.life].score
    /\ Len(cons.toks) = 0 => re.score = cons.asked
    /\ mig.stage = "accept" /\ Len(cons.toks) = 0 =>
          /\ mig.rec.score = cons.asked
          /\ cons.asked => lives[mig.life].score

\* The record's positions are committed, and an accepted continuation's record states the
\* record's position.
CommitInv ==
    /\ committed \in Nat
    /\ re.num <= committed /\ re.resume <= committed
    /\ mig.stage = "accept" => mig.rec.resume = Max2(re.resume, re.num)

FullInv == IndInv /\ JournalInv /\ OrderInv /\ TokInv /\ ScoreInv /\ CommitInv
=============================================================================
