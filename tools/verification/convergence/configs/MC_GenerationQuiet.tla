------------------------- MODULE MC_GenerationQuiet -------------------------
(* `MC_GenerationTwice` with nothing failing: no fault, loss or failed      *)
(* capture, and the operator may roll back the first update only, which    *)
(* then ends while its commands are still queued at the engines. The       *)
(* second update has no cause to roll back: it must not end rolled back     *)
(* (`NoCauselessRollback`), whatever reports the first update's commands    *)
(* cause after it ended.                                                    *)
EXTENDS MC_GenerationTwice

QuietNext ==
    \/ Apply
    \/ Decide("commit") \/ Decide("begin_trial")
    \/ d.u.n = 1 /\ Decide("rollback")
    \/ Wake
    \/ TakeEnd
    \/ \E x \in Executors : Perform(x)
    \/ \E l \in Launches :
          Receive(l) \/ PrepareEnds(l) \/ Greet(l) \/ Park(l)
          \/ GiveBack(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    \/ \E w \in Worlds : SwitchWhole(w) \/ SwitchEnds(w) \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)

\* The second update does not end rolled back.
NoCauselessRollback == ~\E k \in DOMAIN d.ended : d.ended[k] = <<2, "rolled_back">>
\* Witness: the second update commits.
NoSecondCommit == ~\E k \in DOMAIN d.ended : d.ended[k] = <<2, "committed">>
=============================================================================
