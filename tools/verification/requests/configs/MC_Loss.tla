------------------------------ MODULE MC_Loss -------------------------------
EXTENDS RequestsInductive, RequestsWitness, TLC

CONSTANTS q1, r1, r2, t1, t2, s1

MCRequests == {q1}
MCRanks == {r1, r2}
MCTokens == {t1, t2}
MCSeeds == {s1}
MCPromptLen == [q \in MCRequests |-> 2]
MCMaxGen == 3
MCMaxBound == 2
MCMaxInFlight == 2
MCMaxPreempts == 0
MCMaxLosses == 1

\* Stop facts symmetric in the tokens: every token ends the record from the second on, none
\* does and the length bound ends it at the third (so one commit may append two tokens that
\* end nothing), or the length bound alone ends it at the first token.
MCStopChoices == {
    [max |-> 2, min |-> 2, eos |-> MCTokens, ignore |-> FALSE],
    [max |-> 3, min |-> 0, eos |-> {}, ignore |-> FALSE],
    [max |-> 1, min |-> 0, eos |-> MCTokens, ignore |-> TRUE]
}

ASSUME Sizes

Sym == Permutations(MCRanks) \cup Permutations(MCTokens)
=============================================================================
