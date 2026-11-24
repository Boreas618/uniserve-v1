------------------------ MODULE MC_LivenessHierarchy ------------------------
EXTENDS RegistryInductive, RegistryLiveness, TLC

CONSTANTS i1, o1, IF1, h1, g1, g2, m1

MCInstances == {i1}
MCObjects == {o1}
MCSharedObjs == {o1}
MCInterfaces == {IF1}
MCObjIface == [o \in MCObjects |-> IF1]
MCExtents == {<<0, 1>>}
MCObjExtent == [o \in MCObjects |-> <<0, 1>>]
MCHandles == {h1}
MCPaths == {"op", "op/prefill"}
MCDepth == [p \in MCPaths |-> IF p = "op" THEN 1 ELSE 2]
MCCovers == [p \in MCPaths |-> IF p = "op" THEN {"op", "op/prefill"} ELSE {"op/prefill"}]
MCRegIds == {g1, g2}
MCInitReg == g1
MCImpls == {m1}
MCInitTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCBaseTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCMaxStack == 2

ASSUME Sizes
=============================================================================
