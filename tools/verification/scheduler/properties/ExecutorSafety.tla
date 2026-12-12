---------------------------- MODULE ExecutorSafety ---------------------------
(***************************************************************************)
(* The executor's guarantees to the buffer pool model, which takes them as *)
(* its assumptions A1 to A4 (../buffer-pool/README.md), and the            *)
(* isolation they give a batch, as formulas over `KvExecutor`.             *)
(***************************************************************************)
EXTENDS KvExecutor

(* A1: a rank's table maps a position only to the block the pool          *)
(* allocated to it: a completion is mapped before any request that names   *)
(* its entry is stamped, and a stamped request removes the entry before    *)
(* the pool can take it.                                                   *)
Mapped ==
    \A r \in Ranks, p \in Positions : tbl[r][p] # None => owner[p] = tbl[r][p]

(* A2: a request's stamp is no earlier than any batch, on any rank, that   *)
(* reads or writes the entry it names.                                     *)
Stamped ==
    \A q \in pending, r \in Ranks :
        \A b \in running[r] : <<q.p, q.u>> \in b.reads => b.n <= q.s

(* A3: the word is below every batch still on a rank's stream: a batch    *)
(* numbered at or below it has ended on every rank.                        *)
Completed ==
    \A r \in Ranks : \A b \in running[r] : b.n > word

(* A4, with A1 to A3: a batch reads and writes only blocks the pool holds  *)
(* for the positions it addresses: none free, none another position's.     *)
Isolated ==
    \A r \in Ranks : \A b \in running[r] : \A e \in b.reads :
        /\ e[2] \notin free
        /\ owner[e[1]] = e[2]

(* The word only rises.                                                    *)
Rising == [][word' >= word]_vars

(* X5: a running batch reads every entry the scheduler handed it: the      *)
(* entry of each map among the table jobs it reads the tables behind,      *)
(* unless a request to stamp that entry was handed before the batch. A     *)
(* rank that interleaves its table jobs and its batches as it finds time   *)
(* still shows every batch the entries of its own rows.                    *)
Visible ==
    \A r \in Ranks : \A b \in running[r] :
        \A i \in 1 .. needs[b.n] :
            tables[i].k = "map" =>
                LET later == {j \in (i + 1) .. Len(tables) : tables[j].p = tables[i].p}
                IN  \/ <<tables[i].p, tables[i].u>> \in b.reads
                    \/ \E j \in later : tables[j].k = "stamp" /\ tables[j].after < b.n

Safety == Mapped /\ Stamped /\ Completed /\ Isolated
=============================================================================
