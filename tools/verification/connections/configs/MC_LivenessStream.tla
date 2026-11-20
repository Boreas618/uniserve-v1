------------------------- MODULE MC_LivenessStream --------------------------
EXTENDS ConnectionsInductive, ConnectionsLiveness, TLC

CONSTANTS l1, c1, c2, b1

MCListeners == {l1}
MCConns == {c1, c2}
MCBytes == {b1}
MCMaxIn == 2
MCMaxOut == 2
MCMaxExecs == 0
MCMaxLosses == 0

ASSUME Sizes
=============================================================================
