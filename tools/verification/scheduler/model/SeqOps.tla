------------------------------- MODULE SeqOps -------------------------------
(***************************************************************************)
(* Shared sequence, fold, filter and arithmetic helpers used by            *)
(* `KvScheduler` and its TLAPS proofs (`SeqOpsProof`). Written without     *)
(* `RECURSIVE` operators so both TLC and TLAPS handle them directly.       *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

Min(a, b) == IF a < b THEN a ELSE b
Max(a, b) == IF a > b THEN a ELSE b
Elems(q) == {q[i] : i \in 1..Len(q)}
DistinctSeq(q) == \A i, j \in 1..Len(q) : i # j => q[i] # q[j]

\* Bounded left fold over 1..n, written as a recursive function on 0..n.
Fold(n, init, F(_, _)) ==
    LET f[i \in 0..n] == IF i = 0 THEN init ELSE F(f[i - 1], i)
    IN f[n]

\* Sequence filter via bounded `Fold` (equivalent to `SelectSeq`).
FilterSeq(q, Test(_)) ==
    Fold(Len(q), <<>>, LAMBDA acc, i : IF Test(q[i]) THEN Append(acc, q[i]) ELSE acc)

SumSeq(q, F(_)) == Fold(Len(q), 0, LAMBDA acc, i : acc + F(q[i]))

Drop(q, x) == FilterSeq(q, LAMBDA y : y # x)
DropAll(q, set) == FilterSeq(q, LAMBDA y : y \notin set)

\* The first occurrence of `x` in `q` removed.
RemoveFirst(q, x) ==
    IF \E i \in 1..Len(q) : q[i] = x
    THEN LET k == CHOOSE i \in 1..Len(q) : q[i] = x /\ \A j \in 1..(i - 1) : q[j] # x
         IN SubSeq(q, 1, k - 1) \o SubSeq(q, k + 1, Len(q))
    ELSE q

=============================================================================
