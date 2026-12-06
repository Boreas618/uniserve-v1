-------------------------- MODULE MC_ImportDedup ---------------------------
EXTENDS ImportDedupProps, TLC

SessionsVal == {"s1", "s2", "s3"}
OwnersVal == {"o1", "o2"}
SrcBlocksVal == {"b1"}
DstBlocksVal == {"d1", "d2"}
SrcOwnerVal == ("b1" :> "s1")
HazardsVal == {}

=============================================================================
