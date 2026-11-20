----------------------------- MODULE MC_Decode ------------------------------
EXTENDS RequestsInductive, RequestsWitness, TLC

CONSTANTS q1, r1, r2, t1, t2, s1

MCRequests == {q1}
MCRanks == {r1, r2}
MCTokens == {t1, t2}
MCSeeds == {s1}
MCPromptLen == [q \in MCRequests |-> 2]
MCMaxGen == 2
MCMaxLosses == 0

ASSUME Sizes

Sym == Permutations(MCRanks) \cup Permutations(MCTokens)
=============================================================================
