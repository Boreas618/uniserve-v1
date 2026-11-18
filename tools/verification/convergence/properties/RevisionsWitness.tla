-------------------------- MODULE RevisionsWitness --------------------------
(* Behaviours the revisions must reach, each stated as never happening.     *)
EXTENDS RevisionsSafety

\* A revision becomes current.
NoCurrent == d.cur = 0
\* A revision is abandoned by a leader that started again.
NoAbandoned == ~\E n \in DOMAIN d.revs : d.revs[n].result = "abandoned"
\* A second revision becomes current after one ended without converging.
NoCurrentAfterEnded == ~(d.cur >= 2 /\ \E n \in DOMAIN d.revs : d.revs[n].result = "rolled_back")
=============================================================================
