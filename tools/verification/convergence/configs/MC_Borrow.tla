------------------------------ MODULE MC_Borrow ------------------------------
(* `MC_Epoch` whose target plans its weights from the records the serving    *)
(* epoch retains on host 1: the target's scheduler node on host 1 maps page  *)
(* 2 in place (borrows it) and copies page 3, and its peer on host 2 copies  *)
(* page 2 through host 1's exposure. One request and one page of contexts on *)
(* each host. The commit retires the serving epoch's storage, so the         *)
(* borrowed record lives on by the target's retention alone.                 *)
EXTENDS MC_Epoch

\* The serving engine's scope (launch 1, `model/0`, epoch 1) retains both records.
Weights == [Page({<<1, "model/0">>}) EXCEPT !.key = WeightKey]
MC_BorrowPages0 == (1 :> (1 :> Page({1}) @@ 2 :> Weights @@ 3 :> Weights))
                   @@ (2 :> (1 :> Page({})))
MC_Sources == {[launch |-> 9, host |-> 1, page |-> 2, borrow |-> TRUE],
               [launch |-> 9, host |-> 1, page |-> 3, borrow |-> FALSE],
               [launch |-> 10, host |-> 1, page |-> 2, borrow |-> FALSE]}
=============================================================================
