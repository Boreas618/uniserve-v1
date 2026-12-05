------------------------ MODULE RequestEventsWitness -------------------------
(***************************************************************************)
(* Non-vacuity witnesses for RequestEvents: TLC must violate each one.     *)
(***************************************************************************)
EXTENDS RequestEventsSafety

Migrated == Len(lives) >= 2
\* The request finishes on an engine that continued it.
NoFinishedAfterMigration == ~(cons.term = "Finished" /\ st.life >= 2)
\* A request that scores its prompt left in the middle of its prefill and finished on the next
\* engine, which scored the prompt again (the stream dropped the repeated positions).
NoRescored == ~(cons.term = "Finished" /\ cons.asked /\ \E l \in DOMAIN lives : l >= 2 /\ lives[l].score)
\* A prefill replica handed the request's KV off and it finished on the decode replica.
NoHandedOff == ~(cons.term = "Finished" /\ \E l \in DOMAIN lives : lives[l].transfer /\ l < st.life)
\* A loss and a failed transfer each continued.
NoLossContinued == ~(Migrated /\ \E l \in DOMAIN lives : \E i \in DOMAIN lives[l].journal :
                        lives[l].journal[i].c = "Loss" /\ l < st.life)
\* The request fails on its migration budget or its route, with one Error.
NoError == cons.term # "Error"
NoCancelled == cons.term # "Cancelled"
\* A cancellation during a continuation's acceptance cancels the new engine request.
NoCancelledContinuation == ~(cons.term = "Cancelled" /\ \E l \in DOMAIN lives : l >= 2 /\ l # st.life /\ lives[l].status = "cancelled")
\* The request finishes after an exec took its stream over (with, and without, its record).
NoTakenOverFinish == ~(cons.term = "Finished" /\ execs > 0)
NoAdoptedEnd == ~(adopted # 0 /\ cons.term # NONE)
\* An exec took the stream over after a migration, and the request finished.
NoTakeoverAfterMigration == ~(cons.term = "Finished" /\ execs > 0 /\ st.life >= 2)
\* An exec handed a migration over that its consumer's response had not carried out.
NoPendingHandedOver == ~(execs > 0 /\ st.life = 0)
\* A migration whose `recv` a keep-alive's expiry dropped went on, and the request finished.
NoAbandonedThenFinished == ~(idles > 0 /\ cons.term = "Finished" /\ st.life >= 2)
=============================================================================
