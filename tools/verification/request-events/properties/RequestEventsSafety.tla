------------------------- MODULE RequestEventsSafety -------------------------
(***************************************************************************)
(* What `RequestEvents` promises its consumer and the engines, stated by   *)
(* the code's own documentation (`leader/migration.rs`).                   *)
(***************************************************************************)
EXTENDS RequestEvents

\* E1: across drains, handoffs, losses, failed transfers and execs, the consumer's tokens are
\* the request's sequence without migration, with no token repeated or missing, and so are its
\* prompt scores (each position once, in order).
E1_TokensExact == cons.toks = [i \in 1..Len(cons.toks) |-> i]
E1_ScoresExact == cons.scores = [i \in 1..Len(cons.scores) |-> i - 1]
\* A request that finishes delivered its whole sequence, and every prompt score it asked for.
E1_FinishedWhole == cons.term = "Finished" => Len(cons.toks) = MaxGen
E1_ScoresWhole == cons.term = "Finished" /\ cons.asked => Len(cons.scores) = PromptLen

\* E2: an `Event::Migratable` never reaches the consumer, which receives at most one terminal
\* event; a request that ends otherwise than by its consumer's drop ends with that terminal
\* event (Finished, or the one Error of a request that does not migrate), never with a stream
\* that just stops.
E2_NoMigratable == cons.migs = 0
E2_OneTerminal == cons.terms <= 1
E2_EndsWithTerminal == cons.term # "Ended"
\* The consumer reads the request's scheduling before its first token (`resumed`).
E2_ScheduledFirst == Len(cons.toks) > 0 => cons.nsched > 0

\* E3: one engine serves the request at a time, and once the response ended no engine still
\* runs it: a drop before the terminal event cancels the request where it is served.
E3_OneServer == Cardinality({l \in DOMAIN lives : lives[l].status = "running"}) <= 1
E3_NoOrphan == cons.term # NONE => \A l \in DOMAIN lives : lives[l].status # "running"

\* E4: the position the record states (`num_computed_tokens`) never exceeds what an engine
\* committed, nor does any continuation's declared position, and it never goes back while the
\* record exists (`E4_PositionMonotone`).
E4_PositionCommitted ==
    /\ re.num <= committed
    /\ re.resume <= committed
    /\ \A l \in DOMAIN lives : lives[l].declared <= committed
E4_PositionMonotone ==
    [][re.hasRec' => (re.num' >= re.num /\ re.resume' >= re.resume)]_vars

\* E5: a request an image took over without its record is served only by the engine that
\* admitted it: no life is submitted after that takeover.
E5_AdoptedStays == adopted # 0 => Len(lives) = adopted

\* E6: a request survives `max_migrations` migrations caused by losses and failed transfers,
\* together, over its whole life, and fails on the next one.
E6_MigrationBudget == spent <= MaxMigrations

Safety ==
    /\ E1_TokensExact /\ E1_ScoresExact /\ E1_FinishedWhole /\ E1_ScoresWhole
    /\ E2_NoMigratable /\ E2_OneTerminal /\ E2_EndsWithTerminal /\ E2_ScheduledFirst
    /\ E3_OneServer /\ E3_NoOrphan
    /\ E4_PositionCommitted
    /\ E5_AdoptedStays
    /\ E6_MigrationBudget
=============================================================================
