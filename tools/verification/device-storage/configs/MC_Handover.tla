---------------------------- MODULE MC_Handover ----------------------------
EXTENDS Handover, TLC

\* Demand d1 makes room for the import of request r1, whose pages are lent to it and share a tail
\* segment with the running request r2, right behind a segment no request holds; demand d2 asks
\* for more than the first plan covers; demand d3 for one more byte. The first plan covers the
\* first two objects only.
MC_Demands == {"d1", "d2", "d3"}
MC_Need == ("d1" :> 3) @@ ("d2" :> 2) @@ ("d3" :> 1)
MC_ImportOf == ("d1" :> "r1") @@ ("d2" :> "none") @@ ("d3" :> "none")
MC_FullPlan ==
    << [bytes |-> 1, holders |-> {}],
       [bytes |-> 2, holders |-> {"r1", "r2"}],
       [bytes |-> 1, holders |-> {"r3"}],
       [bytes |-> 1, holders |-> {}] >>
MC_Lent == {"r1"}
MC_Known0 == 2
MC_Free0 == 0
=============================================================================
