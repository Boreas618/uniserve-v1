--------------------------- MODULE MC_GraphLease ---------------------------
EXTENDS GraphLease, TLC

CONSTANTS r1, r2, g1, g2

MCRanges == {r1, r2}
MCGraphs == {g1, g2}
MCMaxReplays == 2
MCMaxMaps == 1
=============================================================================
