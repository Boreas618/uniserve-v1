------------------------------ MODULE MC_Window ------------------------------
(* One group two batches deep and requests one step deep: a request's      *)
(* window, not its group's queue, holds its next step back until its step  *)
(* in flight lands, while a second request fills the group's queue.        *)
EXTENDS SchedulerCore

W(r, t) == [req |-> r, tokens |-> t]
B(g, ws) == [group |-> g, work |-> ws]

MCAnswers == {
    <<>>,
    << B(0, << W("r1", 1) >>) >>,
    << B(0, << W("r2", 1) >>) >>,
    << B(0, << W("r1", 1), W("r2", 1) >>) >>
}
=============================================================================
