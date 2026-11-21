------------------------------- MODULE MC_Core -------------------------------
(* Two requests over two groups, two batches deep, each request two steps  *)
(* deep: pipelined steps of one request on its group, a request pinned to  *)
(* its group while its steps are in flight, a drop while a step is in      *)
(* flight, and answers and reports that answer nothing.                    *)
EXTENDS SchedulerCore

W(r, t) == [req |-> r, tokens |-> t]
B(g, ws) == [group |-> g, work |-> ws]

MCAnswers == {
    <<>>,
    << B(0, << W("r1", 1) >>) >>,
    << B(0, << W("r1", 2) >>) >>,
    << B(1, << W("r1", 1) >>) >>,
    << B(0, << W("r2", 1) >>) >>,
    << B(1, << W("r2", 1) >>) >>,
    << B(0, << W("r1", 1), W("r2", 1) >>) >>,
    << B(0, << W("r1", 1) >>), B(1, << W("r2", 1) >>) >>,
    << B(0, << W("r1", 1) >>), B(0, << W("r2", 1) >>) >>,
    << B(0, << W("r1", 1), W("r1", 1) >>) >>,
    << B(0, << W("r1", 0) >>) >>,
    << B(1, <<>>) >>
}
=============================================================================
