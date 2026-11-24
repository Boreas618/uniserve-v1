---------------------------- MODULE MC_Combined -----------------------------
EXTENDS RegistryInductive, RegistryWitness, TLC

CONSTANTS i1, i2, o1, o2, IF1, h1, h2, g1, g2, m1

MCInstances == {i1, i2}
MCObjects == {o1, o2}
MCSharedObjs == {o1}
MCInterfaces == {IF1}
MCObjIface == [o \in MCObjects |-> IF1]
MCExtents == {<<0, 1>>}
MCObjExtent == [o \in MCObjects |-> <<0, 1>>]
MCHandles == {h1, h2}
MCPaths == {"op", "op/a"}
MCDepth == [p \in MCPaths |-> IF p = "op" THEN 1 ELSE 2]
MCCovers == [p \in MCPaths |-> IF p = "op" THEN {"op", "op/a"} ELSE {"op/a"}]
MCRegIds == {g1, g2}
MCInitReg == g1
MCImpls == {m1}
MCInitTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCBaseTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCMaxStack == 2
MCHazards == {}

ASSUME Sizes

Sym == Permutations(MCInstances) \cup Permutations(MCHandles)
=============================================================================
