------------------------------ MODULE KvFollow ------------------------------
EXTENDS KvCore, TLAPS

(* An idle subscription is examined against the current table, after the     *)
(* stamps and copies of the input have settled. A remote source is driven    *)
(* by its incoming batches. The source pool itself tests Positions \ sent.   *)
Readable(o, l, pending) ==
    \/ l = NONE
    \/ \E p \in pending :
         /\ LentAt(o, l, p) # {}
         /\ \A q \in LentAt(o, l, p) : table[l][q] # Empty /\ table[l][q].k = "shared"

(* Every possible nonempty batch in the original model still has a wakeup.  *)
(* This statement is independent of which action made a position readable.  *)
THEOREM NoMiss ==
    ASSUME NEW o, NEW l, NEW ps, NEW pending,
           ps \subseteq pending, Follow(o, ps, l)
    PROVE Readable(o, l, pending)
<1>1. ps # {} BY DEF Follow
<1>2. PICK p \in ps : TRUE BY <1>1
<1>3. p \in pending BY <1>2
<1>4. l # NONE =>
        /\ LentAt(o, l, p) # {}
        /\ \A q \in LentAt(o, l, p) : table[l][q] # Empty /\ table[l][q].k = "shared"
    BY <1>2 DEF Follow
<1>5. QED BY <1>3, <1>4 DEF Readable

THEOREM SameBatches ==
    ASSUME NEW o, NEW l, NEW ps, NEW pending, ps \subseteq pending
    PROVE Follow(o, ps, l) <=> (Readable(o, l, pending) /\ Follow(o, ps, l))
BY NoMiss

THEOREM PeerWake ==
    ASSUME NEW o, NEW l, NEW ps, NEW sent,
           ps \subseteq Positions, ps \cap sent = {}, Follow(o, ps, l)
    PROVE Readable(o, l, Positions \ sent)
<1>1. ps \subseteq Positions \ sent BY Z3
<1>2. QED BY <1>1, NoMiss
=============================================================================
