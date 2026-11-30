----------------------------- MODULE MC_Ownership -----------------------------
(* Two VMM chunks and two leases: exhaustive TLC check of the unified backend
   resource ownership spine (`ResourceOwnership.tla`), its 7 hazards, and its
   non-vacuity witnesses. *)
EXTENDS ResourceOwnership, TLC

CONSTANTS c1, c2, l1, l2

MCChunks == {c1, c2}
MCLeases == {l1, l2}

Sym == Permutations(MCChunks) \cup Permutations(MCLeases)
=============================================================================
