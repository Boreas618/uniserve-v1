--------------------------- MODULE MC_Recovery ------------------------------
EXTENDS ConnectionsInductive, ConnectionsWitness, TLC

CONSTANTS l1, c1, b1, b2

MCListeners == {l1}
MCConns == {c1}
MCBytes == {b1, b2}
MCMaxIn == 2
MCMaxOut == 2
MCMaxExecs == 1
MCMaxLosses == 1

ASSUME Sizes

Sym == Permutations(MCBytes)
=============================================================================
