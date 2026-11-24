----------------------------- MODULE MC_Handles -----------------------------
EXTENDS RegistryInductive, RegistryWitness, TLC

CONSTANTS i1, i2, o1, o2, IF1, IF2, h1, h2, g1, m1

MCInstances == {i1, i2}
MCObjects == {o1, o2}
MCSharedObjs == {o1}
MCInterfaces == {IF1, IF2}
MCObjIface == [o \in MCObjects |-> IF o = o1 THEN IF1 ELSE IF2]
\* Two bytes: o1 has both, o2 only the first; a view may name either byte of o1.
MCExtents == {<<0, 2>>, <<0, 1>>, <<1, 1>>}
MCObjExtent == [o \in MCObjects |-> IF o = o1 THEN <<0, 2>> ELSE <<0, 1>>]
MCHandles == {h1, h2}
MCPaths == {"op"}
MCDepth == [p \in MCPaths |-> 1]
MCCovers == [p \in MCPaths |-> {p}]
MCRegIds == {g1}
MCInitReg == g1
MCImpls == {m1}
MCInitTable == [p \in MCPaths |-> <<m1>>]
MCBaseTable == [p \in MCPaths |-> <<m1>>]
MCMaxStack == 1
MCHazards == {}

ASSUME Sizes

Sym == Permutations(MCInstances) \cup Permutations(MCHandles)
=============================================================================
