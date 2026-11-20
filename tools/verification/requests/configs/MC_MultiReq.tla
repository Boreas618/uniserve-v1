---------------------------- MODULE MC_MultiReq -----------------------------
EXTENDS RequestsInductive, RequestsWitness, TLC

CONSTANTS q1, q2, r1, r2, t1, s1, s2

MCRequests == {q1, q2}
MCRanks == {r1, r2}
MCTokens == {t1}
MCSeeds == {s1, s2}
MCPromptLen == [q \in MCRequests |-> 1]
MCMaxGen == 2
MCMaxLosses == 1

ASSUME Sizes

Sym == Permutations(MCRequests) \cup Permutations(MCRanks) \cup Permutations(MCSeeds)
=============================================================================
