---------------------------- MODULE MC_MultiReq -----------------------------
EXTENDS RequestsInductive, RequestsWitness, TLC

CONSTANTS q1, q2, r1, r2, t1, s1, s2

MCRequests == {q1, q2}
MCRanks == {r1, r2}
MCTokens == {t1}
MCSeeds == {s1, s2}
MCPromptLen == [q \in MCRequests |-> 1]
MCMaxGen == 2
MCMaxBound == 1
MCMaxInFlight == 2
MCMaxPreempts == 0
MCMaxLosses == 1

\* Stop facts symmetric in the tokens: every token ends the record from the second on, none
\* does, or the length bound alone ends it at the first token.
MCStopChoices == {
    [max |-> 2, min |-> 2, eos |-> MCTokens, ignore |-> FALSE],
    [max |-> 2, min |-> 0, eos |-> {}, ignore |-> FALSE],
    [max |-> 1, min |-> 0, eos |-> MCTokens, ignore |-> TRUE]
}

ASSUME Sizes

Sym == Permutations(MCRequests) \cup Permutations(MCRanks) \cup Permutations(MCSeeds)
=============================================================================
