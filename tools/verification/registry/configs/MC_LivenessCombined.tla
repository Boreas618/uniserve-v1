------------------------ MODULE MC_LivenessCombined -------------------------
EXTENDS RegistryInductive, RegistryLiveness, TLC

CONSTANTS i1, i2, o1, IF1, h1, g1, g2, m1

MCInstances == {i1, i2}
MCObjects == {o1}
MCSharedObjs == {}
MCInterfaces == {IF1}
MCObjIface == [o \in MCObjects |-> IF1]
MCExtents == {<<0, 1>>}
MCObjExtent == [o \in MCObjects |-> <<0, 1>>]
MCHandles == {h1}
MCPaths == {"op", "op/a"}
MCDepth == [p \in MCPaths |-> IF p = "op" THEN 1 ELSE 2]
MCCovers == [p \in MCPaths |-> IF p = "op" THEN {"op", "op/a"} ELSE {"op/a"}]
MCRegIds == {g1, g2}
MCInitReg == g1
MCImpls == {m1}
MCInitTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCBaseTable == [p \in MCPaths |-> IF p = "op" THEN <<m1>> ELSE <<>>]
MCMaxStack == 1

ASSUME Sizes
=============================================================================
