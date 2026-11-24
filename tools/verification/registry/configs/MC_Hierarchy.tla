---------------------------- MODULE MC_Hierarchy ----------------------------
EXTENDS RegistryInductive, RegistryWitness, TLC

CONSTANTS i1, o1, IF1, h1, g1, g2, g3, m1

MCInstances == {i1}
MCObjects == {o1}
MCSharedObjs == {o1}
MCInterfaces == {IF1}
MCObjIface == [o \in MCObjects |-> IF1]
MCExtents == {<<0, 1>>}
MCObjExtent == [o \in MCObjects |-> <<0, 1>>]
MCHandles == {h1}
MCPaths == {"op", "op/prefill", "op/decode"}
MCDepth == [p \in MCPaths |-> IF p = "op" THEN 1 ELSE 2]
MCCovers == [p \in MCPaths |->
                IF p = "op" THEN {"op", "op/prefill", "op/decode"}
                ELSE {p}]
MCRegIds == {g1, g2, g3}
MCInitReg == g1
MCImpls == {m1}
MCInitTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCBaseTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCMaxStack == 2
MCHazards == {}

ASSUME Sizes

Sym == Permutations({g2, g3})
=============================================================================
