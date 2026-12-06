----------------------------- MODULE MC_Ownership -----------------------------
(* Two data VMM chunks, one GuardPage chunk, and two leases: exhaustive TLC
   check of the unified backend resource ownership spine plus batched
   `DualMapping` VMM transitions (`ResourceOwnership.tla`), its 9 hazards,
   and its non-vacuity witnesses. *)
EXTENDS ResourceOwnership, TLC

CONSTANTS c1, c2, g1, l1, l2

MCChunks == {c1, c2, g1}
MCGuardChunks == {g1}
MCLeases == {l1, l2}

Sym == Permutations({c1, c2}) \cup Permutations(MCLeases)
=============================================================================
