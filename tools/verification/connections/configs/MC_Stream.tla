---------------------------- MODULE MC_Stream -------------------------------
EXTENDS ConnectionsInductive, ConnectionsWitness, TLC

CONSTANTS l1, c1, c2, b1, b2

MCListeners == {l1}
MCConns == {c1, c2}
MCBytes == {b1, b2}
MCMaxIn == 2
MCMaxOut == 2
MCMaxExecs == 0
MCMaxLosses == 0

ASSUME Sizes

Sym == Permutations(MCConns) \cup Permutations(MCBytes)
=============================================================================
