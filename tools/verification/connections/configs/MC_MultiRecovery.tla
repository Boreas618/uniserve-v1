------------------------- MODULE MC_MultiRecovery ---------------------------
EXTENDS ConnectionsInductive, ConnectionsWitness, TLC

CONSTANTS l1, l2, c1, c2, b1

MCListeners == {l1, l2}
MCConns == {c1, c2}
MCBytes == {b1}
MCMaxIn == 2
MCMaxOut == 2
MCMaxExecs == 1
MCMaxLosses == 1

ASSUME Sizes

Sym == Permutations(MCListeners) \cup Permutations(MCConns)
=============================================================================
