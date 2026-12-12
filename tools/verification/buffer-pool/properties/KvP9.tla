-------------------------------- MODULE KvP9 --------------------------------
(* P9 Host isolation of the buffer pool, and the transfer of a lend, as     *)
(* formulas over KvCore.                                                    *)
EXTENDS KvCore

(* P9 Host isolation: no step reads or writes a block in host memory. No   *)
(* executor's table names a host block, so no batch in flight addresses    *)
(* one; an import alone reads it.                                          *)
HostUnread ==
    /\ \A g \in Groups, o \in Owners, p \in Rows : dbt[g][o][p].u \notin HostUnits
    /\ \A b \in inflight : \A x \in b.reads \cup b.writes : x[2] \notin HostUnits

(* P9 Host isolation: only a lent owner holds blocks in host memory. A      *)
(* lend that holds host blocks is the lend of a live owner, and each of its *)
(* positions names one block, either on the device in the owner's table or *)
(* in host memory in the lend, allocated to the owner and holding content. *)
HostLent ==
    \A t \in tasks : t.kind = "lend" =>
        /\ t.units = {x[2] : x \in t.places}
        /\ (t.places # {}) => ostate[t.o] = "live"
        /\ \A x \in t.places :
              /\ x[1] \in Positions /\ x[2] \in HostUnits
              /\ table[t.o][x[1]] = Empty
              /\ alloc[x[2]] = t.o
              /\ valid[x[2]] # {}
              /\ \A y \in t.places : y[1] = x[1] => y = x

(* An import reads only units that hold content, in device memory or, for  *)
(* a lend swapped out or transferred, in host memory.                      *)
ImportsReadContent ==
    \A t \in tasks : t.kind \in {"import", "lost"} =>
        \A u \in t.units \ t.writes : valid[u] # {}

(* The transfer of a lend: the borrow holds the old lend's host blocks for  *)
(* the importing session alone. The old owner is gone and no lend of the   *)
(* old session holds any of them any more.                                 *)
TransferExclusive ==
    \A b \in tasks : (b.kind = "borrow" /\ b.to # NONE) =>
        /\ ostate[b.o] # "live"
        /\ ~\E t \in tasks : t.kind = "lend" /\ t.units \cap b.units # {}
        /\ b.units = {x[2] : x \in b.places}
        /\ \A x \in b.places : x[2] \in HostUnits /\ alloc[x[2]] = b.o

P9 == HostUnread /\ HostLent /\ ImportsReadContent /\ TransferExclusive

(* Liveness of the handover, under `SwapLiveSpec` of the configurations.   *)
(* A lend wholly in host memory that nothing reads does not keep its       *)
(* session from ending: it ends (the old epoch is answered `Returned`) or   *)
(* an import reads it.                                                     *)
HostLendReturned ==
    \A o \in Owners : (OnHost(o) /\ ~LendRead(o)) ~> (~Standing(o) \/ LendRead(o))
(* After a transfer, the blocks are released: the borrow that holds them    *)
(* ends, its import having completed or not.                               *)
TransferFinality ==
    \A o \in Owners : Transferred(o) ~> ~Transferred(o)
=============================================================================
