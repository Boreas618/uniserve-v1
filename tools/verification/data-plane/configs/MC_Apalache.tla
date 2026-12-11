---------------------------- MODULE MC_Apalache ----------------------------
(* The inductiveness of IndInv for fixed constants and collections of      *)
(* bounded size, checked by Apalache: IndInv is the initial predicate over *)
(* generated values, one step of Next is taken, and IndInv is checked.     *)
EXTENDS PlaneInductive, Apalache

(* Two sets of constants. ConstInit: two replicas on two nodes, of two     *)
(* layouts (r1 of two ranks holding one head each, r2 of one rank holding  *)
(* both), two device pages each, a host page per node in the region of its *)
(* replica's layout; one request with a full page and a live state; two    *)
(* seeds. ConstInitTwo: the same replicas of one layout of one rank, and   *)
(* two requests of two prefixes with a full page each.                     *)
ConstShared ==
    /\ Replicas = {"r1", "r2"}
    /\ Nodes = {"n1", "n2"}
    /\ ReplicaNode = [r \in {"r1", "r2"} |-> IF r = "r1" THEN "n1" ELSE "n2"]
    /\ Frames = {"d1", "d2", "d3", "d4"}
    /\ FrameReplica = [f \in {"d1", "d2", "d3", "d4"} |-> IF f \in {"d1", "d2"} THEN "r1" ELSE "r2"]
    /\ Slots = {"h1", "h2"}
    /\ SlotNode = [h \in {"h1", "h2"} |-> IF h = "h1" THEN "n1" ELSE "n2"]
    /\ Seeds = {"s1", "s2"}
    /\ InitialSeed = [r \in {"r1", "r2"} |-> "s1"]
    /\ InitialRole = [r \in {"r1", "r2"} |-> "mixed"]
    /\ MaxSwitches = 2
    /\ MaxMoves = 2
    /\ Hazards = {}

ConstInit ==
    /\ ConstShared
    /\ Heads = {"x1", "x2"}
    /\ Ranks = {1, 2}
    /\ Layouts = {"l1", "l2"}
    /\ Part = [l \in {"l1", "l2"} |->
                 IF l = "l1" THEN [j \in {1, 2} |-> IF j = 1 THEN {"x1", "x2"} ELSE {}]
                 ELSE [j \in {1, 2} |-> IF j = 1 THEN {"x1"} ELSE {"x2"}]]
    /\ ReplicaLayout = [r \in {"r1", "r2"} |-> IF r = "r1" THEN "l2" ELSE "l1"]
    /\ SlotLayout = [h \in {"h1", "h2"} |-> IF h = "h1" THEN "l2" ELSE "l1"]
    /\ Requests = {"q1"}
    /\ Full = [q \in {"q1"} |-> {"f1"}]
    /\ Prefix = [q \in {"q1"} |-> [i \in {"f1"} |-> "a"]]
    /\ Last = [q \in {"q1"} |-> "f1"]
    /\ Unkeyed = {"state"}
    /\ Prefixes = {"a"}

ConstInitTwo ==
    /\ ConstShared
    /\ Heads = {"x1"}
    /\ Ranks = {1}
    /\ Layouts = {"l1"}
    /\ Part = [l \in {"l1"} |-> [j \in {1} |-> {"x1"}]]
    /\ ReplicaLayout = [r \in {"r1", "r2"} |-> "l1"]
    /\ SlotLayout = [h \in {"h1", "h2"} |-> "l1"]
    /\ Requests = {"q1", "q2"}
    /\ Full = [q \in {"q1", "q2"} |-> {"f1"}]
    /\ Prefix = [q \in {"q1", "q2"} |-> [i \in {"f1"} |-> IF q = "q1" THEN "a" ELSE "b"]]
    /\ Last = [q \in {"q1", "q2"} |-> "f1"]
    /\ Unkeyed = {}
    /\ Prefixes = {"a", "b"}

(* Any state that satisfies IndInv, with collections of at most three      *)
(* elements but the functions over the four device pages and the store's  *)
(* four keys.                                                               *)
IndInit ==
    /\ content = Gen(4) /\ fkey = Gen(4) /\ owner = Gen(4) /\ pins = Gen(4) /\ lease = Gen(4)
    /\ hkey = Gen(2) /\ hcontent = Gen(2) /\ store = Gen(4)
    /\ dir = Gen(2) /\ seen = Gen(2)
    /\ role = Gen(2) /\ seed = Gen(2) /\ switches = Gen(1)
    /\ phase = Gen(2) /\ rp = Gen(2) /\ rd = Gen(2) /\ ps = Gen(2) /\ ds = Gen(2) /\ pstate = Gen(2)
    /\ pf = Gen(2) /\ df = Gen(2) /\ via = Gen(2) /\ fill = Gen(2) /\ noFollow = Gen(2)
    /\ xfers = Gen(3) /\ moves = Gen(2) /\ nmoves = Gen(1)
    /\ misread = Gen(1)
    /\ IndInv

(* The actions, a group each, so that the inductive step is checked for   *)
(* each by a process of its own: Next is their disjunction.                *)
Next1 == \E q \in Requests : Route(q)
Next2 == \E q \in Requests : Compute(q)
Next3 == \E q \in Requests : Reserve(q) \/ Abandon(q)
Next4 == \E q \in Requests : Choose(q)
Next5 == \E q \in Requests : Decode(q) \/ Finish(q)
Next6 == \E q \in Requests : Release(q) \/ Abort(q)
Next7 == \E q \in Requests : (\E i \in Full[q] : EarlyTransfer(q, i)) \/ (\E i \in ItemsOf(q) : StartRead(q, i))
Next8 == \E q \in Requests : \E i \in ItemsOf(q) : StartGet(q, i)
Next9 == \E q \in Requests : \E i \in ItemsOf(q) : Recompute(q, i)
Next10 == \E t \in xfers : \E j \in Ranks : Span(t, j)
Next11 == \E t \in xfers : Ack(t) \/ Fail(t)
Next12 == \E t \in xfers : FinishGet(t)
Next13 == \E q \in Requests, f \in Frames : Expire(q, f)
Next14 == StartMove
Next15 == \E m \in moves : FinishMove(m)
Next16 == \/ \E f \in Frames : EvictFrame(f)
          \/ \E h \in Slots : EvictSlot(h)
          \/ \E k \in Keys, l \in Layouts : EvictStore(k, l)
Next17 == \/ \E r \in Replicas : Report(r) \/ Restart(r)
          \/ Events
          \/ Environment
=============================================================================
