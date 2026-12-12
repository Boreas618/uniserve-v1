---------------------------- MODULE MC_Handover ----------------------------
EXTENDS Handover, TLC

\* Demand d1 makes room for the import of request r1, whose pages are lent to it and share a tail
\* segment of region a with the running request r2, right behind a segment no request holds; d1
\* asks for more than the objects before that segment and the chunk behind it give. A step-page
\* chunk no request holds stands behind the held segment and alone serves demand d2. Demand d3
\* asks for one more byte. Request r3 holds the next segment of region a and a chunk; region b's
\* segment ends the plan. The first plan covers the first three objects only.
MC_Demands == {"d1", "d2", "d3"}
MC_Need == ("d1" :> 4) @@ ("d2" :> 2) @@ ("d3" :> 1)
MC_ImportOf == ("d1" :> "r1") @@ ("d2" :> "none") @@ ("d3" :> "none")
MC_FullPlan ==
    << [bytes |-> 1, holders |-> {}, chain |-> "a"],
       [bytes |-> 2, holders |-> {"r1", "r2"}, chain |-> "a"],
       [bytes |-> 2, holders |-> {}, chain |-> "none"],
       [bytes |-> 1, holders |-> {"r3"}, chain |-> "a"],
       [bytes |-> 1, holders |-> {"r3"}, chain |-> "none"],
       [bytes |-> 1, holders |-> {}, chain |-> "b"] >>
MC_Lent == {"r1"}
MC_Known0 == 3
MC_Free0 == 0
=============================================================================
