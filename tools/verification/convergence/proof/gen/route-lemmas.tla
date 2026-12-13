LEMMA PreviousServesS ==
  ASSUME NEW w, WorldS(w), NEW i \in DOMAIN U(w).nodes
  PROVE  WorldS(PreviousServes(w, i)) /\ U(PreviousServes(w, i)).nodes = U(w).nodes
  <1> DEFINE u == U(w)
             e == u.nodes[i].epoch
             w1 == IF (~\E j \in u.acked : u.nodes[j].epoch = e) /\ u.form = "epoch" THEN Route(w, e, Whole) ELSE w
  <1>1. LaunchedEpoch(e)
    BY RoutedFactsS
  <1>2. WorldS(w1) /\ U(w1) = u
    BY <1>1, RouteS
  <1> HIDE DEF w1
  <1>3a. "acked" \in UFields \ (SeqUFields \cup RouteUFields)
    BY DEF UFields, SeqUFields, RouteUFields
  <1>3. WorldS(SetU(w1, "acked", u.acked \cup {i})) /\ U(SetU(w1, "acked", u.acked \cup {i})).nodes = u.nodes
    BY <1>2, <1>3a, SetUS
  <1> QED
    BY <1>3 DEF PreviousServes, w1

LEMMA RollBackS ==
  ASSUME NEW w, WorldS(w), NEW failed
  PROVE  WorldS(RollBack(w, failed))
  <1>1. WorldS(ProgramRollBack(w, IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>))
    BY ProgramRollBackS, WorldFactsS, IsSeqEmpty
  <1> DEFINE w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
             u == U(w1)
  <1>2. WorldS(w1) /\ u.nodes = U(w).nodes
    <2>0. {"failed", "tleft", "relaunchDue"} \subseteq UFields \ (SeqUFields \cup RouteUFields)
      BY DEF UFields, SeqUFields, RouteUFields
    <2>1. WorldS(SetU(w, "failed", TRUE)) /\ U(SetU(w, "failed", TRUE)).nodes = U(w).nodes
      BY <2>0, SetUS
    <2>2. WorldS(SetU(SetU(w, "failed", TRUE), "back", TRUE))
          /\ U(SetU(SetU(w, "failed", TRUE), "back", TRUE)).nodes = U(w).nodes
          /\ U(SetU(SetU(w, "failed", TRUE), "back", TRUE)).back = TRUE
      <3>1. "nodes" \in UFields \ {"back"}
        BY DEF UFields
      <3> QED
        BY <2>1, <3>1, SetUBackS
    <2> QED
      BY <2>2, EnterS
  <1>3. IsSeq(u.nodes) /\ IsSeq(u.targets) /\ Len(u.nodes) \in Nat /\ DOMAIN u.nodes = 1..Len(u.nodes)
    BY <1>2, WorldFactsS, IsSeqLen
  <1> DEFINE GOp(x, i) == IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                          ELSE RollbackCmd(x, u.nodes[i], u.untrusted)
  <1>4. WorldS(ProgressRollback(FoldRange(Len(u.nodes), w1, GOp)))
    <2>1. \A acc : \A i \in 1..Len(u.nodes) : WorldS(acc) => WorldS(GOp(acc, i))
      BY SetUS, RollbackCmdS DEF UFields, SeqUFields, RouteUFields
    <2>2. WorldS(FoldRange(Len(u.nodes), w1, GOp))
      <3> HIDE DEF GOp, w1, u
      <3> QED
        BY ONLY <1>2, <1>3, <2>1, FoldRangeInv, IsaM("blast")
    <2> QED
      BY <2>2, ProgressRollbackS
  <1> DEFINE w2 == SetRec(w1, u.te, "status", "released")
             w3 == IF failed # 0 /\ failed \notin u.tleft
                   THEN Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch)
                   ELSE w2
             EOp(st, i) ==
               IF i \in u.prevExited
               THEN IF i \in U(st.w).relaunchDue THEN st
                    ELSE [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i}),
                                    !.relaunch = Append(@, i)]
               ELSE IF ~u.draining THEN [st EXCEPT !.still = Append(@, i)]
               ELSE [st EXCEPT !.promote = Append(@, i)]
             SP(st) == /\ DOMAIN st = {"w", "relaunch", "promote", "still"}
                       /\ WorldS(st.w) /\ U(st.w).nodes = u.nodes
                       /\ IsSeq(st.relaunch) /\ IsSeq(st.promote) /\ IsSeq(st.still)
                       /\ \A k \in 1..Len(st.still) : st.still[k] \in DOMAIN u.nodes
             p0 == [w |-> w3, relaunch |-> << >>, promote |-> << >>, still |-> << >>]
             p == FoldRange(Len(u.nodes), p0, EOp)
  <1>5. WorldS(w3) /\ U(w3).nodes = u.nodes
    <2>0. "tleft" \in UFields \ (SeqUFields \cup RouteUFields)
      BY DEF UFields, SeqUFields, RouteUFields
    <2>1. WorldS(w2) /\ U(w2) = u
      BY <1>2, SetRecS
    <2>2. WorldS(SetU(w2, "tleft", u.tleft \cup {failed})) /\ U(SetU(w2, "tleft", u.tleft \cup {failed})).nodes = u.nodes
      BY <2>0, <2>1, SetUS
    <2>3. WorldS(Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch))
          /\ U(Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch)).nodes = u.nodes
      BY <2>2, StopS
    <2> HIDE DEF w2
    <2> QED
      BY <2>1, <2>3 DEF w3
  <1>6. SP(p0)
    BY <1>5, IsSeqEmpty DEF SP
  <1>7. \A st : \A i \in 1..Len(u.nodes) : SP(st) => SP(EOp(st, i))
    <2> SUFFICES ASSUME NEW st, NEW i \in 1..Len(u.nodes), SP(st) PROVE SP(EOp(st, i))
      OBVIOUS
    <2>1. Len(st.still) \in Nat /\ Len(st.relaunch) \in Nat /\ Len(st.promote) \in Nat
      BY IsSeqLen DEF SP
    <2>2. "relaunchDue" \in UFields \ (SeqUFields \cup RouteUFields)
      BY DEF UFields, SeqUFields, RouteUFields
    <2>3. WorldS(SetU(st.w, "relaunchDue", U(st.w).relaunchDue \cup {i}))
          /\ U(SetU(st.w, "relaunchDue", U(st.w).relaunchDue \cup {i})).nodes = u.nodes
      BY <2>2, SetUS DEF SP
    <2>4. /\ IsSeq(Append(st.relaunch, i)) /\ IsSeq(Append(st.promote, i)) /\ IsSeq(Append(st.still, i))
          /\ Len(Append(st.still, i)) = Len(st.still) + 1
          /\ \A k \in 1..Len(st.still) : Append(st.still, i)[k] = st.still[k]
          /\ Append(st.still, i)[Len(st.still) + 1] = i
      BY <2>1, IsSeqAppend DEF SP
    <2>5. i \in DOMAIN u.nodes
      BY <1>3
    <2> QED
      BY <2>1, <2>3, <2>4, <2>5 DEF SP
  <1>8. SP(p)
    <2> HIDE DEF SP, EOp, p0, w3, w2, w1, u
    <2> QED
      BY ONLY <1>3, <1>6, <1>7, FoldRangeInv, IsaM("blast")
  <1> DEFINE ROp(x, i) == Ask(x, [k |-> "relaunch", ticket |-> Ticket(x), launch |-> u.nodes[i].launch])
             POp(x, i) == PromotePrevious(x, i)
             SOp(x, i) == PreviousServes(x, i)
             CAsk(x, s) == ClaimAsk(x, s)
             NP(x) == WorldS(x) /\ U(x).nodes = u.nodes
             w4 == Fold(p.relaunch, p.w, ROp)
             w5 == Fold(p.promote, w4, POp)
             w6 == Fold(p.still, w5, SOp)
             w7 == IF "RetireEarly" \in Hazards THEN Fold(RetireSteps(w6, {u.te}), w6, CAsk) ELSE w6
  <1>9. NP(w4)
    <2>1. \A acc : \A i \in 1..Len(p.relaunch) : NP(acc) => NP(ROp(acc, p.relaunch[i]))
      BY AskS DEF NP
    <2>2. NP(p.w) /\ IsSeq(p.relaunch)
      BY <1>8 DEF SP, NP
    <2> HIDE DEF ROp, p, SP, EOp, p0, w3, w2, w1, u, NP
    <2> QED
      BY ONLY <2>1, <2>2, FoldInv, IsaM("blast")
  <1>10. NP(w5)
    <2>1. \A acc : \A i \in 1..Len(p.promote) : NP(acc) => NP(POp(acc, p.promote[i]))
      BY PromoteCmdS DEF NP, PromotePrevious
    <2>2. IsSeq(p.promote)
      BY <1>8 DEF SP
    <2> HIDE DEF POp, w4, p, SP, EOp, p0, w3, w2, w1, u, NP
    <2> QED
      BY ONLY <1>9, <2>1, <2>2, FoldInv, IsaM("blast")
  <1>11. NP(w6)
    <2>1. IsSeq(p.still) /\ \A k \in 1..Len(p.still) : p.still[k] \in DOMAIN u.nodes
      BY <1>8 DEF SP
    <2>2. \A acc : \A i \in 1..Len(p.still) : NP(acc) => NP(SOp(acc, p.still[i]))
      BY <2>1, PreviousServesS DEF NP
    <2> HIDE DEF SOp, w5, w4, p, SP, EOp, p0, w3, w2, w1, u, NP
    <2> QED
      BY ONLY <1>10, <2>1, <2>2, FoldInv, IsaM("blast")
  <1>12. WorldS(w7)
    <2>1. Hazards = {}
      BY Assumptions DEF Design
    <2> QED
      BY <1>11, <2>1 DEF NP
  <1>13. WorldS(ProgressRollback(w7))
    BY <1>12, ProgressRollbackS
  <1> HIDE DEF w7, w6, w5, w4, p, p0, w3, w2, GOp, EOp, ROp, POp, SOp, CAsk, SP, NP
  <1> QED
    BY <1>1, <1>4, <1>13
    DEF RollBack, w1, u, w7, w6, w5, w4, p, p0, w3, w2, GOp, EOp, ROp, POp, SOp, CAsk

LEMMA ProgressSwitchS ==
  ASSUME NEW w, WorldS(w), U(w).phase = "switching", ~U(w).back
  PROVE  WorldS(ProgressSwitch(w))
  <1> DEFINE u == U(w)
             w1 == IF u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets /\ ~Part(u)
                   THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
             u1 == U(w1)
             done == IF Part(u) THEN u1.tserving = DOMAIN u1.targets /\ u1.trelaunchDue = {}
                     ELSE IF u.form = "epoch" THEN u1.draining /\ u1.drained = DOMAIN u1.nodes
                                                  /\ u1.trelaunchDue = {}
                     ELSE u1.acked = DOMAIN u1.nodes
             commit == u1.commitAsked
             w2 == IF u.form # "epoch" THEN OnRecords(w1, PreviousRecords(w1), "switched")
                   ELSE SetRec(w1, u.te, "status", "trial")
             x2 == [w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE]
             w3 == Enter(x2, "trial")
  <1>0. IsSeq(u.targets) /\ (u.form = "epoch" => u.targets # << >>)
    BY WorldFactsS DEF UpdateRouted
  <1>a. u.form = "epoch" => DOMAIN u.targets # {}
    BY <1>0, NonEmptyDomain
  <1>b. {"phase", "back", "form", "tserving", "targets"} \subseteq UFields \ {"draining"}
    BY DEF UFields
  <1>1. WorldS(w1) /\ \A g \in UFields \ {"draining"} : u1[g] = u[g]
    <2>1. CASE u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets /\ ~Part(u)
      <3>1. WorldS(SetU(w, "draining", TRUE))
            /\ \A g \in UFields \ {"draining"} : U(SetU(w, "draining", TRUE))[g] = u[g]
        BY <1>a, <2>1, SetUDrainingS
      <3>2. WorldS(DrainNodes(SetU(w, "draining", TRUE)))
            /\ U(DrainNodes(SetU(w, "draining", TRUE))) = U(SetU(w, "draining", TRUE))
        BY <3>1, DrainNodesS
      <3> QED
        BY <2>1, <3>1, <3>2
    <2>2. CASE ~(u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets /\ ~Part(u))
      BY <2>2
    <2> QED
      BY <2>1, <2>2
  <1>2. /\ u1.phase = "switching" /\ ~u1.back /\ u1.form = u.form /\ u1.tserving = u.tserving
        /\ u1.targets = u.targets
    BY <1>1, <1>b
  <1>3. UpdateRouted(u1)
    BY <1>1, WorldFactsS
  \* The trial begins with a target serving: with a part share every target serves, with a whole
  \* one the previous epoch drained, which it does only once a target serves.
  <1>4. done /\ u.form = "epoch" => u1.tserving # {}
    <2> SUFFICES ASSUME done, u.form = "epoch" PROVE u1.tserving # {}
      OBVIOUS
    <2>1. CASE Part(u)
      BY <1>a, <1>2, <2>1
    <2>2. CASE ~Part(u)
      BY <1>2, <1>3, <2>2 DEF UpdateRouted
    <2> QED
      BY <2>1, <2>2
  <1>5. WorldS(w2) /\ U(w2) = u1
    <2>1. IsSeq(PreviousRecords(w1))
      BY <1>1, PreviousRecordsSeqS
    <2> QED
      BY <1>1, <2>1, OnRecordsS, SetRecS
  <1>6. WorldS(x2) /\ U(x2).form = u.form /\ U(x2).tserving = u1.tserving
    <2>1. WorldS(w2) /\ U(w2) = u1
      BY <1>5
    \* The flags' arguments stay opaque, so the lemma's instance is found by its terms.
    <2> HIDE DEF w2
    <2>2. WorldS(x2) /\ U(x2).form = U(w2).form /\ U(x2).tserving = U(w2).tserving
      BY <2>1, TrialFlagsS
    <2> QED
      BY <1>2, <2>1, <2>2
  <1>7. done => WorldS(w3) /\ U(w3).form = u.form /\ U(w3).tserving = u1.tserving
    <2> SUFFICES ASSUME done PROVE WorldS(w3) /\ U(w3).form = u.form /\ U(w3).tserving = u1.tserving
      OBVIOUS
    <2>1. U(x2).form = "epoch" => U(x2).tserving # {}
      BY <1>4, <1>6
    <2>2. {"form", "tserving"} \subseteq UFields \ {"phase", "acked"}
      BY DEF UFields
    \* The trial's flags stay opaque here: `Enter` reads only the world they are set in.
    <2> HIDE DEF x2
    <2>3. WorldS(Enter(x2, "trial")) /\ \A g \in UFields \ {"phase", "acked"} : U(Enter(x2, "trial"))[g] = U(x2)[g]
      BY <1>6, <2>1, EnterS
    <2> QED
      BY <1>6, <2>2, <2>3
  <1>8. done => WorldS(CommitTrial(w3))
    <2> SUFFICES ASSUME done PROVE WorldS(CommitTrial(w3))
      OBVIOUS
    <2>1. U(w3).form = "epoch" => U(w3).tserving # {}
      BY <1>4, <1>7
    <2> QED
      BY <1>7, <2>1, CommitTrialS
  <1> HIDE DEF w1, u1, done, commit, w2, x2, w3
  <1> QED
    BY <1>1, <1>7, <1>8 DEF ProgressSwitch, w1, u1, done, commit, w2, x2, w3

LEMMA GenerationReportS ==
  ASSUME NEW w, WorldS(w), NEW i, NEW r
  PROVE  WorldS(GenerationReport(w, i, r))
  <1> DEFINE u == U(w)
             v == [u.nodes EXCEPT ![i].gen = r.g]
  <1>1. IsSeq(v) /\ DOMAIN v = DOMAIN u.nodes
    BY WorldFactsS, IsSeqDomain
  <1>2. \A k \in DOMAIN v : /\ {"launch", "epoch"} \subseteq DOMAIN v[k]
                            /\ Launched(v[k].launch) /\ Info[v[k].launch].epoch = v[k].epoch
    <2> SUFFICES ASSUME NEW k \in DOMAIN v
                 PROVE  /\ {"launch", "epoch"} \subseteq DOMAIN v[k]
                        /\ Launched(v[k].launch) /\ Info[v[k].launch].epoch = v[k].epoch
      OBVIOUS
    <2>1. k \in DOMAIN u.nodes /\ {"launch", "epoch"} \subseteq DOMAIN u.nodes[k]
          /\ Launched(u.nodes[k].launch) /\ Info[u.nodes[k].launch].epoch = u.nodes[k].epoch
      BY <1>1, RoutedFactsS
    <2>2. v[k] = IF k = i THEN [u.nodes[k] EXCEPT !.gen = r.g] ELSE u.nodes[k]
      BY <1>1, <2>1
    <2>3. DOMAIN v[k] = DOMAIN u.nodes[k] /\ v[k].launch = u.nodes[k].launch /\ v[k].epoch = u.nodes[k].epoch
      BY <2>1, <2>2
    <2> QED
      BY <2>1, <2>3
  <1>3. WorldS(SetU(SetU(w, "nodes", v), "acked", u.acked \cup {i}))
    BY <1>1, <1>2, SetUNodesS, SetUS DEF UFields, SeqUFields, RouteUFields
  <1>4. WorldS(SetU(w, "acked", u.acked \cup {i}))
    BY SetUS DEF UFields, SeqUFields, RouteUFields
  <1> HIDE DEF v
  <1> QED
    BY <1>3, <1>4, AbandonS, RollBackS, FailsOnS, FailsUntrustedS DEF GenerationReport, v

LEMMA TargetReportS ==
  ASSUME NEW w, WorldS(w), NEW j, NEW r,
         r.k = "serving" => j \in DOMAIN U(w).targets /\ Launched(U(w).targets[j].launch)
  PROVE  WorldS(TargetReport(w, j, r))
  <1> DEFINE u == U(w)
             t == u.targets[j]
             v == [u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares]
  <1>1. IsSeq(u.targets) /\ IsSeq(u.nodes)
    BY WorldFactsS
  <1>2. IsSeq(v) /\ DOMAIN v = DOMAIN u.targets
    BY <1>1, IsSeqDomain
  <1>3. WorldS(SetU(SetRec(SetU(w, "targets", v), u.te, "gen", r.g), "parked", u.parked \cup {j}))
    <2>1. \A k \in DOMAIN v : /\ "launch" \in DOMAIN v[k]
                              /\ v[k].launch \in Launches /\ Info[v[k].launch].epoch = u.te
      BY <1>2, WorldFactsS DEF UpdateRouted
    <2>1a. \A k \in u.tserving : k \in DOMAIN v /\ Launched(v[k].launch)
      <3>1. \A k \in u.tserving : k \in DOMAIN u.targets /\ Launched(u.targets[k].launch)
        BY RoutedFactsS
      <3>2. \A k \in DOMAIN u.targets : v[k].launch = u.targets[k].launch
        BY <1>2, RoutedFactsS
      <3> QED
        BY <1>2, <3>1, <3>2
    <2>1b. u.targets # << >> => v # << >>
      BY <1>1, <1>2, NonEmptyDomain
    <2>2. WorldS(SetU(w, "targets", v))
      BY <1>2, <2>1, <2>1a, <2>1b, SetUTargetsS
    <2> QED
      BY <2>2, SetRecS, SetUS DEF UFields, SeqUFields, RouteUFields
  <1>5. WorldS(GrowOn(w, {r.host}, u.nodes))
    BY <1>1, GrowOnS
  <1>6. r.k = "serving" => WorldS(SetU(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w, "tserving", u.tserving \cup {j}))
    <2> SUFFICES ASSUME r.k = "serving"
                 PROVE  WorldS(SetU(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w, "tserving", u.tserving \cup {j}))
      OBVIOUS
    <2>1. LaunchedEpoch(u.te)
      BY RoutedFactsS DEF Launched, LaunchedEpoch
    <2>2. WorldS(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w) /\ U(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w) = u
      BY <2>1, RouteS
    <2>3. \A k \in u.tserving \cup {j} : k \in DOMAIN u.targets /\ Launched(u.targets[k].launch)
      BY WorldFactsS DEF UpdateRouted
    <2> HIDE DEF u
    <2> QED
      BY <2>2, <2>3, SetUTservingS
  <1>7. /\ WorldS(SetU(w, "tleft", u.tleft \cup {j}))
        /\ WorldS(Stop(SetU(w, "tleft", u.tleft \cup {j}), t.launch))
    BY SetUS, StopS DEF UFields, SeqUFields, RouteUFields
  <1> HIDE DEF t, v
  <1> QED
    BY <1>3, <1>5, <1>6, <1>7, AbandonS, RollBackS, FailsOnS, FailsUntrustedS DEF TargetReport, t, v

LEMMA PreviousReportS ==
  ASSUME NEW w, WorldS(w), NEW i \in DOMAIN U(w).nodes, NEW r
  PROVE  WorldS(PreviousReport(w, i, r))
  <1> DEFINE u == U(w)
  <1>1. IsSeq(u.targets)
    BY WorldFactsS
  <1>3. WorldS(SetU(w, "drained", u.drained \cup {i})) /\ U(SetU(w, "drained", u.drained \cup {i})).nodes = u.nodes
    BY SetUS DEF UFields, SeqUFields, RouteUFields
  <1> QED
    BY <1>1, <1>3, PromotePreviousS, PreviousServesS, GrowOnS, AbandonS, RollBackS, FailsOnS, FailsUntrustedS DEF PreviousReport

LEMMA ReportArrivedS ==
  ASSUME NEW w, WorldS(w), NEW host, NEW launch, NEW r, r.k = "serving" => Launched(launch)
  PROVE  WorldS(ReportArrived(w, host, launch, r))
  <1> DEFINE u == U(w)
             at == NodeOf(u, host, launch)
             PT(x) == x.host = host /\ x.launch = launch
  <1>1. IsSeq(u.targets) /\ IsSeq(u.nodes)
    BY WorldFactsS
  <1>2. at.i # 0 /\ at.target => at.i \in DOMAIN u.targets /\ u.targets[at.i].launch = launch
    <2> SUFFICES ASSUME at.i # 0, at.target PROVE at.i \in DOMAIN u.targets /\ u.targets[at.i].launch = launch
      OBVIOUS
    <2>1. at.i = FirstIndex(u.targets, PT) /\ FirstIndex(u.targets, PT) # 0
      BY DEF NodeOf, PT
    <2>2. FirstIndex(u.targets, PT) \in DOMAIN u.targets /\ PT(u.targets[FirstIndex(u.targets, PT)])
      <3> HIDE DEF PT, u
      <3> QED
        BY ONLY <1>1, <2>1, FirstIndexProp, IsaM("blast")
    <2> QED
      BY <2>1, <2>2 DEF PT
  <1>3. at.i # 0 /\ ~at.target => at.i \in DOMAIN u.nodes
    <2> SUFFICES ASSUME at.i # 0, ~at.target PROVE at.i \in DOMAIN u.nodes
      OBVIOUS
    <2>1. at.i = FirstIndex(u.nodes, PT) /\ FirstIndex(u.nodes, PT) # 0
      BY DEF NodeOf, PT
    <2>2. FirstIndex(u.nodes, PT) \in DOMAIN u.nodes
      <3> HIDE DEF PT, u
      <3> QED
        BY ONLY <1>1, <2>1, FirstIndexProp, IsaM("blast")
    <2> QED
      BY <2>1, <2>2
  <1>4. at.i # 0 /\ at.target => WorldS(TargetReport(w, at.i, r))
    BY <1>2, TargetReportS
  <1>5. at.i # 0 /\ ~at.target => WorldS(PreviousReport(w, at.i, r))
    BY <1>3, PreviousReportS
  <1> HIDE DEF at
  <1> QED
    BY <1>4, <1>5, GenerationReportS DEF ReportArrived, at

LEMMA EventsS ==
  ASSUME NEW w, WorldS(w), NEW es, EventsOK(es), \A j \in 1..Len(es) : EventFact(es[j])
  PROVE  WorldS(Events(w, es))
  <1> DEFINE Op(x, e) == IF ~x.d.active THEN x
                         ELSE IF Ended(U(x).phase) THEN (IF e.k = "exit" THEN ProveExit(x, e.launch) ELSE x)
                         ELSE CASE e.k = "hello" -> Hello(x, e.host, e.launch, e.build)
                                [] e.k = "report" -> ReportArrived(x, e.host, e.launch, e.r)
                                [] e.k = "exit" -> Exit(x, e.host, e.launch)
  <1>1. IsSeq(es) /\ \A j \in 1..Len(es) : es[j].k \in EventKinds
    BY DEF EventsOK
  <1>2. \A acc : \A j \in 1..Len(es) : WorldS(acc) => WorldS(Op(acc, es[j]))
    BY <1>1, ProveExitS, HelloS, ReportArrivedS, ExitS DEF EventKinds, EventFact
  <1>3. WorldS(Fold(es, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, WorldS(w), FoldInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF Events

LEMMA AdvanceUpdaterS ==
  ASSUME NEW w, WorldS(w), NEW es, EventsOK(es), \A j \in 1..Len(es) : EventFact(es[j])
  PROVE  WorldS(AdvanceUpdater(w, es))
  <1>1. WorldS(ProveHeldAll(w, es))
    BY ProveHeldAllS DEF EventsOK
  <1> QED
    BY <1>1, EventsS, ResolveStopsS, ProgressS, SettleS DEF AdvanceUpdater

LEMMA StartSpawnTargetsS ==
  ASSUME NEW w, WorldS(w), w.d.active
  PROVE  WorldS(StartSpawnTargets(w))
  <1> DEFINE u == U(w)
             c == [NoCont EXCEPT !.k = "spawns", !.next = 1, !.ticket = Ticket(w)]
  <1>1. u.launches # << >> => 1 \in DOMAIN u.launches
    <2>1. IsSeq(u.launches)
      BY WorldFactsS DEF UpdateRouted
    <2>2. PICK S : u.launches \in Seq(S)
      BY <2>1 DEF IsSeq
    <2> QED
      BY <2>2, EmptySeq, LenProperties
  <1>2. u.launches # << >> => WorldS(SetCont(w, c))
    <2>1. ContOK(c) /\ c.k = "spawns" /\ c.next = 1
      BY StepContOK, ContKinds DEF NoCont
    <2> QED
      BY <1>1, <2>1, SetContS
  <1> HIDE DEF c
  <1> QED
    BY <1>2, SpawnAskS, AbandonS DEF StartSpawnTargets, c

LEMMA PrepareEpochS ==
  ASSUME NEW w, WorldS(w), w.d.active
  PROVE  WorldS(PrepareEpoch(w))
  <1> DEFINE u == U(w)
             heads == HeadIndices(u.nodes)
             Op(s, idx) == [w |-> HoldSanitizerAsk(s.w, u.nodes[idx].launch, TRUE),
                            p |-> Append(s.p, Pending(Ticket(s.w), idx, FALSE, 0))]
             FoldP(s) == WorldS(s.w) /\ IsSeq(s.p)
             st == Fold(heads, [w |-> w, p |-> << >>], Op)
  <1>1. IsSeq(heads)
    BY WorldFactsS, HeadIndicesSeq
  <1>2. FoldP([w |-> w, p |-> << >>])
    BY IsSeqEmpty DEF FoldP
  <1>3. \A acc : \A j \in 1..Len(heads) : FoldP(acc) => FoldP(Op(acc, heads[j]))
    BY HoldSanitizerAskS, IsSeqAppend DEF FoldP
  <1>4. FoldP(st)
    <2> HIDE DEF Op, FoldP, heads, u
    <2> QED
      BY ONLY <1>1, <1>2, <1>3, FoldInv, IsaM("blast")
  <1>5. WorldS(st.w) /\ IsSeq(st.p)
    BY <1>4 DEF FoldP
  <1>6. WorldS(SetCont(st.w, [NoCont EXCEPT !.k = "sanitizers", !.pending = st.p]))
    BY <1>5, PendingContOK, SetContS, ContKinds
  <1> HIDE DEF st, heads, Op, FoldP
  <1> QED
    BY <1>6, AbandonS, StartSpawnTargetsS DEF PrepareEpoch, st, heads, Op

LEMMA SanitizerHeldDoneS ==
  ASSUME NEW w, WorldS(w), NEW ticket, NEW outcome
  PROVE  WorldS(SanitizerHeldDone(w, ticket, outcome))
  <1> DEFINE c == w.d.cont
             at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
             u == U(w)
             entry == c.pending[at]
             rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
             ok == outcome.k = "done"
             w1 == IF ok THEN SetU(w, "sanHeld", u.sanHeld \cup {entry.index}) ELSE w
  <1>1. IsSeq(rest)
    <2>1. Len(c.pending) - 1 \in Int
      BY WorldFactsS, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>2. WorldS(w1) /\ w1.d.active = w.d.active
    <2>1. "sanHeld" \in UFields \ (SeqUFields \cup RouteUFields) /\ "sanHeld" \in UFields
      BY DEF UFields, SeqUFields, RouteUFields
    <2>2. WorldS(SetU(w, "sanHeld", u.sanHeld \cup {entry.index}))
      BY <2>1, SetUS
    <2>3. SetU(w, "sanHeld", u.sanHeld \cup {entry.index}).d.active = w.d.active
      BY <2>1, SetUShape DEF WorldS
    <2> QED
      BY <2>2, <2>3
  <1>3. WorldS(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest]))
    BY <1>1, <1>2, PendingContOK, SetContS, ContKinds
  <1>4. WorldS(SetCont(w1, NoCont)) /\ SetCont(w1, NoCont).d.active = w.d.active
    BY <1>2, SetContS, ContKinds, NoContOK
  <1>5. w.d.active => WorldS(StartSpawnTargets(SetCont(w1, NoCont)))
    BY <1>4, StartSpawnTargetsS
  <1> HIDE DEF w1, rest, entry, ok
  <1> QED
    BY <1>3, <1>4, <1>5, AbandonS, AbandonClaimsS
    DEF SanitizerHeldDone, w1, rest, entry, ok

LEMMA RecoverySettleS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(RecoverySettle(w))
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1> DEFINE u == U(w)
             w1 == IF u.rfailed \/ u.started = {} THEN SetU(w, "failed", TRUE) ELSE w
             w2 == Record(w1, u.te, [status |-> IF u.started # {} \/ "ServeUnstarted" \in Hazards
                                                THEN "serving" ELSE "released",
                                     mods |-> u.tmods, prev |-> "none", gen |-> 0])
             Op(s, h) == [w |-> Ask(s.w, [k |-> "publish", ticket |-> Ticket(s.w), host |-> h, epoch |-> u.te]),
                          p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, 0))]
             FoldP(s) == WorldS(s.w) /\ IsSeq(s.p)
             st == Fold(u.rhosts, [w |-> Route(w2, u.te, Whole), p |-> << >>], Op)
  <1>1. WorldS(w2) /\ U(w2).started = u.started /\ U(w2).te = u.te
    <2>0. "failed" \in UFields \ (SeqUFields \cup RouteUFields) /\ {"started", "te"} \subseteq UFields \ {"failed"}
      BY DEF UFields, SeqUFields, RouteUFields
    <2>1. WorldS(w1) /\ U(w1).started = u.started /\ U(w1).te = u.te
      <3>1. WorldS(SetU(w, "failed", TRUE))
        BY <2>0, SetUS
      <3>2. \A g \in UFields \ {"failed"} : U(SetU(w, "failed", TRUE))[g] = U(w)[g]
        BY <2>0, SetUShape DEF WorldS
      <3> QED
        BY <2>0, <3>1, <3>2
    <2> HIDE DEF w1
    <2> QED
      BY <2>1, RecordS
  <1>2. IsSeq(u.rhosts)
    BY WorldFactsS
  <1>3. u.started # {} => FoldP([w |-> Route(w2, u.te, Whole), p |-> << >>])
    <2> SUFFICES ASSUME u.started # {} PROVE FoldP([w |-> Route(w2, u.te, Whole), p |-> << >>])
      OBVIOUS
    <2>0. PICK s0 \in u.started : TRUE
      OBVIOUS
    <2>1. LaunchedEpoch(u.te)
      BY <2>0, RoutedFactsS
    <2> QED
      BY <1>1, <2>1, RouteS, IsSeqEmpty DEF FoldP
  <1>4. \A acc : \A j \in 1..Len(u.rhosts) : FoldP(acc) => FoldP(Op(acc, u.rhosts[j]))
    BY AskS, IsSeqAppend DEF FoldP
  <1>5. u.started # {} => FoldP(st)
    <2> HIDE DEF Op, FoldP, w2, w1, u
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1>6. u.started # {} => WorldS(st.w) /\ IsSeq(st.p)
    BY <1>5 DEF FoldP
  <1>7. u.started # {} =>
          WorldS(Enter(SetCont(st.w, [NoCont EXCEPT !.k = "publications", !.pending = st.p]), "committed"))
    BY <1>6, PendingContOK, SetContS, ContKinds, EnterS
  <1>8. (u.started # {} => WorldS(Settle(Enter(st.w, "committed")))) /\ WorldS(Settle(Enter(w2, "abandoned")))
    BY <1>1, <1>6, EnterS, SettleS
  <1> HIDE DEF st, w2, w1, Op, FoldP
  <1> QED
    BY <1>0, <1>7, <1>8 DEF RecoverySettle, st, w2, w1, Op

LEMMA StartRecoveryS ==
  ASSUME NEW w, WorldS(w), ~w.d.active, NEW input, ApplyOK(input), ApplyFact(input), input.form = "recovery"
  PROVE  WorldS(StartRecovery(w, input))
  <1> DEFINE w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE]
             w2 == Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
             Op(s, r) == [w |-> Ask(s.w, [k |-> "restart", ticket |-> Ticket(s.w), replica |-> r.replica,
                                          epoch |-> input.te]),
                          p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, r.replica))]
             FoldP(s) == WorldS(s.w) /\ IsSeq(s.p)
             st == Fold(input.replicas, [w |-> w2, p |-> << >>], Op)
  <1>1. WorldS(w1)
    <2>1. WorldOK(w1)
      BY NewUpdateOK DEF WorldS, WorldOK, DaemonOK, DFields
    <2>2. UpdateRouted(NewUpdate(input, w.d))
      BY IsSeqEmpty DEF UpdateRouted, NewUpdate, NoUpdate, NoProgram, ApplyFact
    <2>3. w.d.cont.k # "spawns"
      BY DEF WorldS, RouteOK, DaemonRouted
    <2>4. w1.d.u = NewUpdate(input, w.d) /\ w1.d.cont = w.d.cont /\ w1.out = w.out /\ w1.d.active
      BY DEF WorldS, WorldOK, DaemonOK, DFields
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF WorldS, RouteOK, DaemonRouted
  <1>2. WorldS(w2)
    BY <1>1, RecordS
  <1>3. IsSeq(input.replicas)
    BY DEF ApplyOK
  <1>4. FoldP([w |-> w2, p |-> << >>])
    BY <1>2, IsSeqEmpty DEF FoldP
  <1>5. \A acc : \A j \in 1..Len(input.replicas) : FoldP(acc) => FoldP(Op(acc, input.replicas[j]))
    <2> SUFFICES ASSUME NEW acc, NEW j \in 1..Len(input.replicas), FoldP(acc)
                 PROVE  FoldP(Op(acc, input.replicas[j]))
      OBVIOUS
    <2>1. input.replicas[j].replica \in DOMAIN Restarts
      BY <1>3, IsSeqLen DEF ApplyFact
    <2> QED
      BY <2>1, AskRestartS, IsSeqAppend DEF FoldP
  <1>6. FoldP(st)
    <2> HIDE DEF Op, FoldP, w2, w1
    <2> QED
      BY ONLY <1>3, <1>4, <1>5, FoldInv, IsaM("blast")
  <1>7. WorldS(st.w) /\ IsSeq(st.p)
    BY <1>6 DEF FoldP
  <1>8. [NoCont EXCEPT !.k = "restarts", !.pending = st.p].k # "spawns"
    BY DEF NoCont
  <1> HIDE DEF st, w2, w1, Op, FoldP
  <1> QED
    BY <1>7, <1>8, PendingContOK, SetContS, ContKinds, RecoverySettleS DEF StartRecovery, st, w2, w1, Op

LEMMA RecoveryRestartDoneS ==
  ASSUME NEW w, WorldS(w), NEW ticket, NEW replica, NEW outcome,
         outcome.k = "started" =>
           replica \in DOMAIN Restarts /\ outcome.launch = Restarts[replica] /\ Launched(outcome.launch)
  PROVE  WorldS(RecoveryRestartDone(w, ticket, replica, outcome))
  <1> DEFINE c == w.d.cont
             u == U(w)
             rest == Filter(c.pending, LAMBDA p : p.ticket # ticket)
             w1 == IF outcome.k = "started"
                   THEN Send(SetU(w, "started", u.started \cup {[replica |-> replica, launch |-> outcome.launch]}),
                             [k |-> "adopt", launch |-> outcome.launch, epoch |-> u.te])
                   ELSE SetU(w, "rfailed", TRUE)
  <1>1. IsSeq(rest)
    <2>1. IsSeq(c.pending)
      BY WorldFactsS
    <2> HIDE DEF c
    <2> QED
      BY ONLY <2>1, FilterSeq, IsaM("blast")
  <1>2. u.form = "recovery" => WorldS(w1)
    <2> SUFFICES ASSUME u.form = "recovery" PROVE WorldS(w1)
      OBVIOUS
    <2>1. CASE outcome.k = "started"
      <3>1. Info[outcome.launch].epoch = u.te
        BY <2>1, WorldFactsS DEF UpdateRouted
      <3>2. \A s \in u.started \cup {[replica |-> replica, launch |-> outcome.launch]} :
              Launched(s.launch) /\ Info[s.launch].epoch = u.te
        BY <2>1, <3>1, WorldFactsS DEF UpdateRouted
      <3> QED
        BY <2>1, <3>2, SetUStartedS, SendPlainS
    <2>2. CASE outcome.k # "started"
      BY <2>2, SetUS DEF UFields, SeqUFields, RouteUFields
    <2> QED
      BY <2>1, <2>2
  <1> HIDE DEF w1, rest
  <1> QED
    BY <1>1, <1>2, ContPendingS, SetContS, ContKinds, NoContOK, RecoverySettleS
    DEF RecoveryRestartDone, w1, rest

LEMMA ApplyUpdateS ==
  ASSUME NEW w, WorldS(w), NEW input, ApplyOK(input), ApplyFact(input)
  PROVE  WorldS(ApplyUpdate(w, input))
  \* An update or a retirement in flight refuses the apply.
  <1>0. CASE w.d.active \/ w.d.retirement.on
    BY <1>0 DEF ApplyUpdate
  <1>a. CASE ~w.d.active /\ ~w.d.retirement.on
    <2> DEFINE w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE,
                               !.d.retire = IF input.form = "epoch" THEN {} ELSE @]
               w2 == IF input.form = "epoch"
                     THEN Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
                     ELSE w1
    <2>1. WorldS(w1) /\ w1.d.active
      <3>1. WorldOK(w1)
        BY NewUpdateOK DEF WorldS, WorldOK, DaemonOK, DFields
      <3>2. UpdateRouted(NewUpdate(input, w.d))
        BY IsSeqEmpty DEF UpdateRouted, NewUpdate, NoUpdate, NoProgram, ApplyFact
      <3>3. w.d.cont.k # "spawns"
        BY <1>a DEF WorldS, RouteOK, DaemonRouted
      <3>4. w1.d.u = NewUpdate(input, w.d) /\ w1.d.cont = w.d.cont /\ w1.out = w.out /\ w1.d.active
        BY DEF WorldS, WorldOK, DaemonOK, DFields
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4 DEF WorldS, RouteOK, DaemonRouted
    <2>2. WorldS(w2) /\ w2.d.active
      <3>1. \A e, rr : Record(w1, e, rr).d.active = w1.d.active
        BY <2>1 DEF Record, WorldS, WorldOK, DaemonOK, DFields
      <3> QED
        BY <2>1, <3>1, RecordS
    <2>3. input.form = "recovery" => WorldS(StartRecovery(w, input))
      BY <1>a, StartRecoveryS
    <2> HIDE DEF w1, w2
    <2> QED
      BY <1>a, <2>2, <2>3, StartProgramS, PrepareEpochS, PrepareGenerationS DEF ApplyUpdate, w1, w2
  <1> QED
    BY <1>0, <1>a

LEMMA RetentionProgressS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(RetentionProgress(w))
  <1> DEFINE r == w.d.retention
             POp(acc, h) == acc \o [e \in 1..Len(r.epochs) |-> [host |-> r.hosts[h], epoch |-> r.epochs[e]]]
             pairs == FoldRange(Len(r.hosts), << >>, POp)
             Op(s, x) == [w |-> Ask(s.w, [k |-> "keep", ticket |-> Ticket(s.w), host |-> x.host, epoch |-> x.epoch,
                                          toHost |-> FALSE]),
                          p |-> Append(s.p, Ticket(s.w))]
             FoldP(s) == WorldS(s.w) /\ IsSeq(s.p)
             st == Fold(pairs, [w |-> w, p |-> << >>], Op)
  <1>1. IsSeq(r.hosts) /\ IsSeq(r.epochs) /\ Len(r.hosts) \in Nat /\ Len(r.epochs) \in Nat
    BY WorldFactsS, IsSeqLen
  <1>2. IsSeq(pairs)
    <2>1. \A acc : \A h \in 1..Len(r.hosts) : IsSeq(acc) => IsSeq(POp(acc, h))
      <3> SUFFICES ASSUME NEW acc, NEW h \in 1..Len(r.hosts), IsSeq(acc) PROVE IsSeq(POp(acc, h))
        OBVIOUS
      <3>1. IsSeq([e \in 1..Len(r.epochs) |-> [host |-> r.hosts[h], epoch |-> r.epochs[e]]])
        BY <1>1, IsSeqFn
      <3> QED
        BY <3>1, IsSeqConcat
    <2>2. IsSeq(<< >>)
      BY IsSeqEmpty
    <2> HIDE DEF POp, r
    <2> QED
      BY ONLY <1>1, <2>1, <2>2, FoldRangeInv, IsaM("blast")
  <1>3. FoldP([w |-> w, p |-> << >>])
    BY IsSeqEmpty DEF FoldP
  <1>4. \A acc : \A j \in 1..Len(pairs) : FoldP(acc) => FoldP(Op(acc, pairs[j]))
    BY AskS, IsSeqAppend DEF FoldP
  <1>5. FoldP(st)
    <2> HIDE DEF Op, FoldP, pairs, POp, r
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1>6. WorldS(st.w) /\ IsSeq(st.p)
    BY <1>5 DEF FoldP
  <1>7. WorldS([st.w EXCEPT !.d.retention.began = TRUE, !.d.retention.keeping = st.p])
    <2>1. WorldOK([st.w EXCEPT !.d.retention.began = TRUE, !.d.retention.keeping = st.p])
      BY <1>6 DEF WorldS, WorldOK, DaemonOK, RetentionOK, DFields, RFields
    <2> QED
      BY <1>6, <2>1, RetentionFieldsS DEF WorldS, WorldOK, DaemonOK, DFields
  <1> HIDE DEF st, pairs, POp, Op, FoldP
  <1> QED
    BY <1>6, <1>7, RetainedS DEF RetentionProgress, st, pairs, POp, Op

LEMMA RetentionStoppedS ==
  ASSUME NEW w, WorldS(w), NEW ticket, NEW outcome
  PROVE  WorldS(RetentionStopped(w, ticket, outcome))
  <1> DEFINE r == w.d.retention
  <1>1. IsSeq(r.stopping)
    BY WorldFactsS
  <1>2. IsSeq(Filter(r.stopping, LAMBDA s : s.ticket # ticket))
    <2> HIDE DEF r
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. WorldS([w EXCEPT !.d.retention.stopping = Filter(@, LAMBDA s : s.ticket # ticket),
                         !.d.retention.unproven = @ \/ outcome.k # "done"])
    <2>1. WorldOK([w EXCEPT !.d.retention.stopping = Filter(@, LAMBDA s : s.ticket # ticket),
                            !.d.retention.unproven = @ \/ outcome.k # "done"])
      BY <1>2 DEF WorldS, WorldOK, DaemonOK, RetentionOK, DFields, RFields
    <2> QED
      BY <2>1, RetentionFieldsS DEF WorldS, WorldOK, DaemonOK, DFields
  <1> QED
    BY <1>3, RetentionProgressS DEF RetentionStopped

LEMMA RetentionKeptS ==
  ASSUME NEW w, WorldS(w), NEW ticket, NEW outcome
  PROVE  WorldS(RetentionKept(w, ticket, outcome))
  <1> DEFINE r == w.d.retention
  <1>1. IsSeq(r.keeping)
    BY WorldFactsS
  <1>2. IsSeq(Filter(r.keeping, LAMBDA t : t # ticket))
    <2> HIDE DEF r
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. WorldS([w EXCEPT !.d.retention.keeping = Filter(@, LAMBDA t : t # ticket),
                         !.d.retention.failed = @ \/ outcome.k \notin {"kept", "done"}])
    <2>1. WorldOK([w EXCEPT !.d.retention.keeping = Filter(@, LAMBDA t : t # ticket),
                            !.d.retention.failed = @ \/ outcome.k \notin {"kept", "done"}])
      BY <1>2 DEF WorldS, WorldOK, DaemonOK, RetentionOK, DFields, RFields
    <2> QED
      BY <2>1, RetentionFieldsS DEF WorldS, WorldOK, DaemonOK, DFields
  <1> QED
    BY <1>3, RetentionProgressS DEF RetentionKept

LEMMA SourceCopiedS ==
  ASSUME NEW w, WorldS(w), NEW c, ContOK(c), c.k = "copies", NEW ok
  PROVE  WorldS(SourceCopied(w, c, ok))
  <1>1. ContOK([c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)])
        /\ [c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)].k = "copies"
    BY DEF ContOK, CFields
  <1>2. WorldS(Settle(Enter(SetU(w, "failed", TRUE), "abandoned")))
    BY SetUS, EnterS, SettleS DEF UFields, SeqUFields, RouteUFields
  <1> QED
    BY <1>1, <1>2, SetContS, AskS, SettleS, SourcesCopiedS DEF SourceCopied

LEMMA SpawnedS ==
  ASSUME NEW w, WorldS(w), w.d.active, NEW c, c.next \in DOMAIN U(w).launches, NEW ok, NEW lost
  PROVE  WorldS(Spawned(w, c, ok, lost))
  <1> DEFINE u == U(w)
             l == u.launches[c.next]
             t == [launch |-> l.launch, host |-> l.host, head |-> l.head, layout |-> l.layout, epoch |-> l.epoch,
                   scopes |-> l.scopes, gen |-> 0, shares |-> "none"]
             w1 == IF ok \/ lost THEN SetU(w, "targets", Append(u.targets, t)) ELSE w
  <1>0. IsSeq(u.targets) /\ IsSeq(u.launches) /\ Len(u.targets) \in Nat /\ Len(u.launches) \in Nat
        /\ DOMAIN u.launches = 1..Len(u.launches)
    BY WorldFactsS, IsSeqLen DEF UpdateRouted
  <1>1. WorldS(w1) /\ U(w1).launches = u.launches /\ w1.d.active
    <2>1. l.launch \in Launches /\ Info[l.launch].epoch = u.te
      BY WorldFactsS DEF UpdateRouted
    <2>2. IsSeq(Append(u.targets, t))
          /\ \A j \in DOMAIN Append(u.targets, t) :
               /\ "launch" \in DOMAIN Append(u.targets, t)[j]
               /\ Append(u.targets, t)[j].launch \in Launches
               /\ Info[Append(u.targets, t)[j].launch].epoch = u.te
      <3>1. /\ IsSeq(Append(u.targets, t)) /\ Len(Append(u.targets, t)) = Len(u.targets) + 1
            /\ DOMAIN Append(u.targets, t) = 1..(Len(u.targets) + 1)
            /\ \A j \in 1..Len(u.targets) : Append(u.targets, t)[j] = u.targets[j]
            /\ Append(u.targets, t)[Len(u.targets) + 1] = t
        BY <1>0, IsSeqAppend
      <3>2. DOMAIN u.targets = 1..Len(u.targets)
        BY <1>0, IsSeqLen
      <3>3. \A j \in DOMAIN u.targets : /\ "launch" \in DOMAIN u.targets[j]
                                         /\ u.targets[j].launch \in Launches /\ Info[u.targets[j].launch].epoch = u.te
        BY RoutedFactsS
      <3>4. \A j \in 1..Len(u.targets) :
              /\ "launch" \in DOMAIN Append(u.targets, t)[j]
              /\ Append(u.targets, t)[j].launch \in Launches
              /\ Info[Append(u.targets, t)[j].launch].epoch = u.te
        BY <3>1, <3>2, <3>3
      <3>5. "launch" \in DOMAIN t /\ t.launch = l.launch
        OBVIOUS
      <3> HIDE DEF t
      <3> QED
        BY <1>0, <2>1, <3>1, <3>4, <3>5
    <2>3. WorldS(w1) /\ U(w1).launches = u.launches
      <3>1. CASE ok \/ lost
        <4>0. \A k \in u.tserving : k \in DOMAIN Append(u.targets, t) /\ Launched(Append(u.targets, t)[k].launch)
          <5>1. \A k \in u.tserving : k \in DOMAIN u.targets /\ Launched(u.targets[k].launch)
            BY WorldFactsS DEF UpdateRouted
          <5>2. DOMAIN u.targets = 1..Len(u.targets) /\ Len(u.targets) \in Nat
            BY <1>0, IsSeqLen
          <5>3. /\ DOMAIN Append(u.targets, t) = 1..(Len(u.targets) + 1)
                /\ \A k \in 1..Len(u.targets) : Append(u.targets, t)[k] = u.targets[k]
            BY <1>0, IsSeqAppend
          <5> QED
            BY <5>1, <5>2, <5>3
        <4>0a. Append(u.targets, t) # << >>
          BY <1>0, IsSeqAppend, IsSeqEmpty
        <4>1. WorldS(SetU(w, "targets", Append(u.targets, t)))
          BY <2>2, <4>0, <4>0a, SetUTargetsS
        <4>2. "launches" \in UFields \ {"targets"} /\ "targets" \in UFields
          BY DEF UFields
        <4>3. U(SetU(w, "targets", Append(u.targets, t))).launches = u.launches
          BY <4>2, SetUShape DEF WorldS
        <4> QED
          BY <3>1, <4>1, <4>3
      <3>2. CASE ~(ok \/ lost)
        BY <3>2
      <3> QED
        BY <3>1, <3>2
    <2>4. w1.d.active
      BY DEF SetU, WorldS, WorldOK, DaemonOK, DFields
    <2> QED
      BY <2>3, <2>4
  <1>2. c.next < Len(u.launches) =>
          WorldS(SpawnAsk(SetCont(w1, [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)]),
                          u.launches[c.next + 1].launch))
    <2> SUFFICES ASSUME c.next < Len(u.launches)
                 PROVE  WorldS(SpawnAsk(SetCont(w1, [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1,
                                                                   !.ticket = Ticket(w1)]),
                                        u.launches[c.next + 1].launch))
      OBVIOUS
    <2>1. ContOK([NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)])
          /\ [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)].next = c.next + 1
      BY StepContOK DEF NoCont
    <2>2. c.next + 1 \in DOMAIN U(w1).launches
      BY <1>0, <1>1
    <2> QED
      BY <1>1, <2>1, <2>2, SetContS, SpawnAskS
  <1> HIDE DEF w1, l, t
  <1> QED
    BY <1>1, <1>2, StopS, AbandonClaimsS, AbandonS, ClaimPreparedS DEF Spawned, w1, l, t

LEMMA ReplyS ==
  ASSUME NEW w, WorldS(w), NEW ticket, NEW effect, NEW outcome
  PROVE  WorldS(Reply(w, ticket, effect, outcome))
  <1> DEFINE c == w.d.cont
  <1>1. WorldS(SetCont(w, NoCont)) /\ U(SetCont(w, NoCont)) = U(w) /\ ContOK(c)
        /\ SetCont(w, NoCont).d.active = w.d.active
    BY SetContS, NoContOK, WorldFactsS, ContKinds
  <1>2. c.k = "spawns" => w.d.active /\ c.next \in DOMAIN U(w).launches
    BY WorldFactsS DEF RouteOK, DaemonRouted, U
  <1> QED
    BY <1>1, <1>2, SourceCopiedS, SpawnedS, ClaimedS DEF Reply

LEMMA TargetRelaunchedS ==
  ASSUME NEW w, WorldS(w), NEW j \in DOMAIN U(w).targets, NEW previous, U(w).targets[j].launch = previous,
         NEW outcome,
         outcome.k = "started" =>
           previous \in DOMAIN Relaunch /\ outcome.launch = Relaunch[previous] /\ Launched(outcome.launch)
  PROVE  WorldS(TargetRelaunched(w, j, previous, outcome))
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1> DEFINE u == U(w)
             w1 == SetU(w, "trelaunchDue", u.trelaunchDue \ {j})
             L == outcome.launch
             v == [k \in DOMAIN u.targets |->
                     [u.targets[k] EXCEPT !.launch = IF k = j THEN L ELSE @,
                                          !.head = IF @ = previous THEN L ELSE @]]
             w2 == SetU(SetU(w1, "targets", v), "tlost", u.tlost \ {j})
  <1>a. {"trelaunchDue", "tlost", "tleft"} \subseteq UFields \ (SeqUFields \cup RouteUFields)
        /\ {"te", "tserving", "targets"} \subseteq UFields \ {"trelaunchDue"}
    BY DEF UFields, SeqUFields, RouteUFields
  <1>1. WorldS(w1) /\ U(w1).te = u.te /\ U(w1).tserving = u.tserving /\ U(w1).targets = u.targets
    <2>1. WorldS(w1)
      BY <1>a, SetUS
    <2>2. \A g \in UFields \ {"trelaunchDue"} : U(w1)[g] = u[g]
      BY <1>a, SetUShape DEF WorldS
    <2> QED
      BY <1>a, <2>1, <2>2
  <1>2. CASE outcome.k = "started"
    <2>1. IsSeq(u.targets) /\ IsSeq(v) /\ DOMAIN v = DOMAIN u.targets
      <3>1. IsSeq(u.targets)
        BY WorldFactsS
      <3> QED
        BY <3>1, IsSeqDomain
    <2>2. \A k \in DOMAIN u.targets : /\ "launch" \in DOMAIN u.targets[k]
                                       /\ u.targets[k].launch \in Launches /\ Info[u.targets[k].launch].epoch = u.te
      BY WorldFactsS DEF UpdateRouted
    <2>3. L \in Launches /\ Info[L].epoch = Info[previous].epoch /\ Launched(L)
      BY <1>2, RelaunchAssumption
    <2>4. \A k \in DOMAIN v : /\ "launch" \in DOMAIN v[k]
                              /\ v[k].launch \in Launches /\ Info[v[k].launch].epoch = U(w1).te
                              /\ v[k].launch = IF k = j THEN L ELSE u.targets[k].launch
      BY <1>1, <2>1, <2>2, <2>3
    <2>5. \A k \in U(w1).tserving : k \in DOMAIN v /\ Launched(v[k].launch)
      <3>1. \A k \in u.tserving : k \in DOMAIN u.targets /\ Launched(u.targets[k].launch)
        BY WorldFactsS DEF UpdateRouted
      <3> QED
        BY <1>1, <2>1, <2>3, <2>4, <3>1
    <2>5a. U(w1).targets # << >> => v # << >>
      BY <1>1, <2>1, NonEmptyDomain
    <2>6. WorldS(SetU(w1, "targets", v))
      BY <1>1, <2>1, <2>4, <2>5, <2>5a, SetUTargetsS
    <2>7. WorldS(w2) /\ WorldS(Stop(w2, L)) /\ WorldS(SetU(w2, "tleft", u.tleft \ {j}))
      BY <1>a, <2>6, SetUS, StopS
    <2> HIDE DEF w1, w2, v
    <2> QED
      BY <1>0, <1>2, <2>7, ProgressS, SettleS DEF TargetRelaunched, w1, w2, v, L
  <1>3. CASE outcome.k # "started"
    BY <1>0, <1>1, <1>3, ProgressS, SettleS, RollBackS, FailsUntrustedS DEF TargetRelaunched
  <1> QED
    BY <1>2, <1>3

LEMMA SteerUpdateS ==
  ASSUME NEW w, WorldS(w), NEW input
  PROVE  WorldS(SteerUpdate(w, input))
  <1> DEFINE u == U(w)
             share == IF u.draining THEN u.share ELSE input.share
             w1 == SetU(SetU(w, "recompute", input.recompute), "share", share)
             w2 == IF share # u.share /\ u.tserving # {} THEN Route(w1, u.te, share) ELSE w1
  <1>a. {"recompute", "share"} \subseteq UFields \ (SeqUFields \cup RouteUFields)
    BY DEF UFields, SeqUFields, RouteUFields
  <1>b. /\ "recompute" \in UFields /\ "share" \in UFields
        /\ "te" \in UFields \ {"recompute"} /\ "te" \in UFields \ {"share"}
    BY DEF UFields
  \* Each setter keeps the target epoch; stated one setter at a time.
  <1>1. WorldS(w1) /\ U(w1).te = u.te
    <2> DEFINE x1 == SetU(w, "recompute", input.recompute)
    <2>1. WorldS(x1)
      BY <1>a, SetUS
    <2>2. U(x1).te = u.te
      BY <1>b, SetUShape DEF WorldS
    <2>3. WorldS(SetU(x1, "share", share)) /\ U(SetU(x1, "share", share)).te = U(x1).te
      BY <1>a, <1>b, <2>1, SetUS, SetUShape DEF WorldS
    <2> HIDE DEF x1
    <2> QED
      BY <2>2, <2>3 DEF w1, x1
  <1>2. u.tserving # {} => LaunchedEpoch(u.te)
    <2> SUFFICES ASSUME u.tserving # {} PROVE LaunchedEpoch(u.te)
      OBVIOUS
    <2>1. PICK k \in u.tserving : TRUE
      OBVIOUS
    <2> QED
      BY <2>1, RoutedFactsS
  <1>3. WorldS(w2)
    BY <1>1, <1>2, RouteS
  <1> HIDE DEF w1, w2, share
  <1> QED
    BY <1>3, ProgressS, SettleS DEF SteerUpdate, w1, w2, share

LEMMA RelaunchedS ==
  ASSUME NEW w, WorldS(w), NEW previous, NEW outcome,
         outcome.k = "started" =>
           previous \in DOMAIN Relaunch /\ outcome.launch = Relaunch[previous] /\ Launched(outcome.launch)
  PROVE  WorldS(Relaunched(w, previous, outcome))
  <1> DEFINE u == U(w)
             PL(n) == n.launch = previous
             i == FirstIndex(u.nodes, PL)
             nodes == [k \in DOMAIN u.nodes |->
                         [u.nodes[k] EXCEPT !.launch = IF k = i THEN outcome.launch ELSE @,
                                            !.head = IF @ = previous THEN outcome.launch ELSE @]]
             w1 == SetU(SetU(w, "nodes", nodes), "relaunchDue", u.relaunchDue \ {i})
  <1>0. IsSeq(u.nodes)
    BY WorldFactsS
  <1>a. i # 0 => i \in DOMAIN u.nodes /\ u.nodes[i].launch = previous
    <2>1. FirstIndex(u.nodes, PL) # 0 =>
            FirstIndex(u.nodes, PL) \in DOMAIN u.nodes /\ PL(u.nodes[FirstIndex(u.nodes, PL)])
      <3> HIDE DEF PL
      <3> QED
        BY <1>0, FirstIndexProp
    <2> QED
      BY <2>1 DEF PL, i
  \* The relaunch of a node the update goes back to, which serves again.
  <1>b. outcome.k = "started" /\ i # 0 => WorldS(Settle(Progress(PreviousServes(w1, i))))
    <2> SUFFICES ASSUME outcome.k = "started", i # 0 PROVE WorldS(Settle(Progress(PreviousServes(w1, i))))
      OBVIOUS
    <2>0. nodes = [j \in DOMAIN u.nodes |-> nodes[j]]
      OBVIOUS
    <2>1. IsSeq(nodes) /\ DOMAIN nodes = DOMAIN u.nodes
      <3> HIDE DEF nodes
      <3> QED
        BY <1>0, <2>0, IsSeqDomain
    <2>2. \A k \in DOMAIN nodes : /\ {"launch", "epoch"} \subseteq DOMAIN nodes[k]
                                  /\ Launched(nodes[k].launch) /\ Info[nodes[k].launch].epoch = nodes[k].epoch
      <3> SUFFICES ASSUME NEW k \in DOMAIN nodes
                   PROVE  /\ {"launch", "epoch"} \subseteq DOMAIN nodes[k]
                          /\ Launched(nodes[k].launch) /\ Info[nodes[k].launch].epoch = nodes[k].epoch
        OBVIOUS
      <3>1. {"launch", "epoch"} \subseteq DOMAIN u.nodes[k] /\ Launched(u.nodes[k].launch)
            /\ Info[u.nodes[k].launch].epoch = u.nodes[k].epoch
        BY <2>1, RoutedFactsS
      <3>2. nodes[k].epoch = u.nodes[k].epoch /\ DOMAIN nodes[k] = DOMAIN u.nodes[k]
            /\ nodes[k].launch = IF k = i THEN outcome.launch ELSE u.nodes[k].launch
        BY <2>1, <3>1
      <3>3. k = i => Info[outcome.launch].epoch = u.nodes[k].epoch /\ Launched(outcome.launch)
        BY <1>a, <3>1, RelaunchAssumption
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>3. WorldS(w1) /\ i \in DOMAIN U(w1).nodes
      <3>1. WorldS(SetU(w, "nodes", nodes))
        BY <2>1, <2>2, SetUNodesS
      <3>2. "relaunchDue" \in UFields \ (SeqUFields \cup RouteUFields) /\ "nodes" \in UFields \ {"relaunchDue"}
            /\ "nodes" \in UFields
        BY DEF UFields, SeqUFields, RouteUFields
      <3>3. WorldS(w1) /\ U(w1).nodes = U(SetU(w, "nodes", nodes)).nodes
        BY <3>1, <3>2, SetUS
      <3>4. U(SetU(w, "nodes", nodes)).nodes = nodes
        BY <3>2, SetUShape DEF WorldS
      <3>5. DOMAIN nodes = DOMAIN u.nodes
        OBVIOUS
      <3> QED
        BY <1>a, <3>3, <3>4, <3>5
    <2>4. WorldS(Settle(Progress(PreviousServes(w1, i))))
      BY <2>3, PreviousServesS, ProgressS, SettleS
    <2> QED
      BY <2>4
  \* A relaunch that did not start: the targets kept serving its replica, if any, route nothing new.
  <1>c. LET x1 == SetU(SetU(w, "relaunchDue", u.relaunchDue \ {i}), "acked", u.acked \cup {i})
            x2 == IF ~u.incorrect /\ ServeOn(u, outcome.beside)
                  THEN SetRec(SetU(x1, "tstaying", u.tstaying \cup outcome.beside), u.te, "status", "serving")
                  ELSE x1
        IN WorldS(Settle(Progress(x2)))
    <2> DEFINE x1 == SetU(SetU(w, "relaunchDue", u.relaunchDue \ {i}), "acked", u.acked \cup {i})
               x2 == IF ~u.incorrect /\ ServeOn(u, outcome.beside)
                     THEN SetRec(SetU(x1, "tstaying", u.tstaying \cup outcome.beside), u.te, "status", "serving")
                     ELSE x1
    <2>0. {"relaunchDue", "acked", "tstaying"} \subseteq UFields \ (SeqUFields \cup RouteUFields)
      BY DEF UFields, SeqUFields, RouteUFields
    <2>1. WorldS(x1)
      BY <2>0, SetUS
    <2>2. WorldS(SetRec(SetU(x1, "tstaying", u.tstaying \cup outcome.beside), u.te, "status", "serving"))
      BY <2>0, <2>1, SetUS, SetRecS
    <2>3. WorldS(x2)
      <3> HIDE DEF x1
      <3> QED
        BY <2>1, <2>2
    <2>4. WorldS(Settle(Progress(x2)))
      <3> HIDE DEF x1, x2
      <3> QED
        BY <2>3, ProgressS, SettleS
    <2> QED
      BY <2>4
  <1>t. LET jt == IF u.form = "epoch" THEN FirstIndex(u.targets, LAMBDA t : t.launch = previous) ELSE 0
        IN jt # 0 => WorldS(TargetRelaunched(w, jt, previous, outcome))
    <2> DEFINE PT(t) == t.launch = previous
               jt == IF u.form = "epoch" THEN FirstIndex(u.targets, PT) ELSE 0
    <2> SUFFICES ASSUME jt # 0 PROVE WorldS(TargetRelaunched(w, jt, previous, outcome))
      OBVIOUS
    <2>0. IsSeq(u.targets)
      BY WorldFactsS
    <2>1. jt = FirstIndex(u.targets, PT) /\ FirstIndex(u.targets, PT) # 0
      OBVIOUS
    <2>2. FirstIndex(u.targets, PT) \in DOMAIN u.targets /\ PT(u.targets[FirstIndex(u.targets, PT)])
      <3> HIDE DEF PT, u
      <3> QED
        BY <2>0, <2>1, FirstIndexProp
    <2> QED
      BY <2>1, <2>2, TargetRelaunchedS DEF PT
  <1> HIDE DEF w1, nodes
  <1> QED
    BY <1>b, <1>c, <1>t DEF Relaunched, i, PL, w1, nodes

LEMMA HandleDoneS ==
  ASSUME NEW w, WorldS(w), NEW input, input.effect.k \in DoneKinds, DoneFact(input)
  PROVE  WorldS(HandleDone(w, input))
  <1> DEFINE t == input.ticket
             e == input.effect
             o == input.outcome
             w0 == IF e.k # "command" THEN [w EXCEPT !.d.asked = @ \ {t}] ELSE w
  <1>1. WorldS(w0)
    BY DFieldS DEF DFields
  <1>2. /\ WorldS(Settle(Progress(Undelivered(w0, e.host, e.launch, e.n))))
        /\ WorldS(Settle(Progress(StopEnded(w0, e.launch, o.k = "done"))))
        /\ WorldS(Settle(Progress(RevocationDone(w0, e.launch, o))))
    BY <1>1, UndeliveredS, StopEndedS, RevocationDoneS, ProgressS, SettleS
  <1>3. e.k = "restart" => WorldS(RecoveryRestartDone(w0, t, e.replica, o))
    BY <1>1, RecoveryRestartDoneS DEF DoneFact
  <1>4. e.k = "relaunch" => WorldS(Relaunched(w0, e.launch, o))
    BY <1>1, RelaunchedS DEF DoneFact
  <1> HIDE DEF w0
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, RecoveryPublishedS, RetentionKeptS,
       RetentionStoppedS, ReplyS, ProgramDoneS, SanitizerHeldDoneS, RetirementClaimedS
    DEF HandleDone, w0, DoneKinds

THEOREM ActS ==
  ASSUME NEW x, DaemonS(x), NEW input, InputS(input)
  PROVE  WorldS(Act(x, input))
  <1> DEFINE w == [d |-> x, out |-> << >>]
  <1>1. WorldS(w)
    BY IsSeqEmpty DEF WorldS, WorldOK, DaemonS, RouteOK
  <1>2. input.k \in InputKinds /\ InputOK(input)
    BY DEF InputOK, InputS
  <1>3. CASE input.k = "adopt"
    <2> DEFINE w2 == [w EXCEPT !.d.recs = [y \in DOMAIN @ \cup DOMAIN input.recs |->
                                             IF y \in DOMAIN input.recs THEN input.recs[y] ELSE @[y]],
                               !.d.unavailable = @ \cup input.unavailable,
                               !.d.retire = @ \cup input.retire, !.d.held = @ \cup input.held]
    <2>1. WorldOK(w2)
      BY <1>1 DEF WorldS, WorldOK, DaemonOK, DFields
    <2>1a. w2.d.u = w.d.u /\ w2.d.cont = w.d.cont /\ w2.d.active = w.d.active /\ w2.out = w.out
      BY <1>1 DEF WorldS, WorldOK, DaemonOK, DFields
    <2>2. WorldS(w2)
      BY <1>1, <2>1, <2>1a, FrameS DEF U
    <2> QED
      BY <1>3, <2>2 DEF Act, RevisionInputs
  <1>4. CASE input.k = "apply"
    BY <1>1, <1>2, <1>4, ApplyUpdateS DEF Act, RevisionInputs, InputOK, InputS
  <1>5. CASE input.k = "advance"
    BY <1>1, <1>2, <1>5, AdvanceUpdaterS DEF Act, RevisionInputs, InputOK, InputS
  <1>6. CASE input.k = "commit"
    BY <1>1, <1>6, CommitUpdateS DEF Act, RevisionInputs
  <1>7. CASE input.k = "rollback"
    BY <1>1, <1>7, RollbackUpdateS DEF Act, RevisionInputs
  <1>8. CASE input.k = "threshold"
    BY <1>1, <1>8, RollBackS, SettleS DEF Act, RevisionInputs
  <1>9. CASE input.k = "begin_trial"
    <2> DEFINE w2 == [w EXCEPT !.d.trial = TRUE]
    <2>0. WorldOK(w2) /\ w2.d.u = w.d.u /\ w2.d.cont = w.d.cont /\ w2.d.active = w.d.active /\ w2.out = w.out
      BY <1>1 DEF WorldS, WorldOK, DaemonOK, DFields
    <2>1. WorldS(w2)
      BY <1>1, <2>0, FrameS DEF U
    <2> QED
      BY <1>1, <1>9, <2>1 DEF Act, RevisionInputs
  <1>10. CASE input.k = "done"
    <2> DEFINE w2 == [w EXCEPT !.d.refusals = @ + 1]
    <2>0. WorldOK(w2) /\ w2.d.u = w.d.u /\ w2.d.cont = w.d.cont /\ w2.d.active = w.d.active /\ w2.out = w.out
      BY <1>1 DEF WorldS, WorldOK, DaemonOK, DFields
    <2>1. WorldS(w2)
      BY <1>1, <2>0, FrameS DEF U
    <2> QED
      BY <1>1, <1>2, <1>10, <2>1, HandleDoneS DEF Act, RevisionInputs, InputOK, InputS
  <1>11. CASE input.k = "promote"
    BY <1>1, <1>11, PromoteCmdS, ProgramAskS DEF Act, RevisionInputs
  <1>13. CASE input.k = "retain"
    BY <1>1, <1>2, <1>13, RetainS DEF Act, RevisionInputs, InputOK
  <1>16. CASE input.k = "retire"
    BY <1>1, <1>16, RetireQueuedS DEF Act, RevisionInputs
  <1>14. CASE input.k \in RevisionInputs
    <2>1. DaemonOK(RevisionStep(x, input))
      BY <1>14, RevisionStepOK DEF DaemonS
    <2>2. DaemonRouted(RevisionStep(x, input))
      <3>1. RevisionStep(x, input).u = x.u /\ RevisionStep(x, input).cont = x.cont
            /\ RevisionStep(x, input).active = x.active
        BY <1>14, RevisionFrameS DEF DaemonS
      <3> QED
        BY <3>1 DEF DaemonS, DaemonRouted
    <2>3. WorldS([w EXCEPT !.d = RevisionStep(x, input)])
      BY <2>1, <2>2, IsSeqEmpty DEF WorldS, WorldOK, RouteOK
    <2>4. input.k \notin {"adopt", "apply", "advance", "commit", "steer", "rollback", "threshold", "begin_trial",
                          "done", "promote", "retain", "retire"}
      BY <1>14 DEF RevisionInputs
    <2>5. Act(x, input) = [[d |-> x, out |-> << >>] EXCEPT !.d = RevisionStep(x, input)]
      BY <1>14, <2>4 DEF Act
    <2> QED
      BY <2>3, <2>5
  <1>15. CASE input.k = "steer"
    <2>1. Act(x, input) = SteerUpdate(w, input)
      BY <1>15 DEF Act, RevisionInputs
    <2> QED
      BY <1>1, <2>1, SteerUpdateS
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>13, <1>14, <1>15, <1>16
    DEF InputKinds

THEOREM StepS ==
  ASSUME NEW x, DaemonS(x), NEW input, InputS(input)
  PROVE  /\ DaemonS(Act(x, input).d)
         /\ IsSeq(Act(x, input).out)
         /\ \A i \in 1..Len(Act(x, input).out) : OutOK(Act(x, input).out[i])
  BY ActS DEF WorldS, WorldOK, RouteOK, DaemonS

LEMMA StopAllS ==
  ASSUME NEW w, WorldS(w), NEW es, IsSeq(es)
  PROVE  WorldS(StopAll(w, es)) /\ U(StopAll(w, es)) = U(w)
  <1> DEFINE Op(x, e) == Stop(x, e.launch)
             FoldP(x) == WorldS(x) /\ U(x) = U(w)
  <1>1. \A acc : \A i \in 1..Len(es) : FoldP(acc) => FoldP(Op(acc, es[i]))
    BY StopS DEF FoldP
  <1>2. FoldP(Fold(es, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF StopAll, FoldP

LEMMA DrainNodesS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(DrainNodes(w)) /\ U(DrainNodes(w)) = U(w)
  <1> DEFINE Op(x, i) == IF i \in U(x).drained THEN x
                         ELSE DrainCmd(x, U(x).nodes[i], U(x).nodes[i].epoch,
                                       DrainsAcross(U(x), U(x).nodes[i]), ~U(x).recompute)
             FoldP(x) == WorldS(x) /\ U(x) = U(w)
  <1>1. Len(U(w).nodes) \in Nat
    BY WorldFactsS, IsSeqLen
  <1>2. \A acc : \A i \in 1..Len(U(w).nodes) : FoldP(acc) => FoldP(Op(acc, i))
    BY DrainCmdS DEF FoldP
  <1>3. FoldP(FoldRange(Len(U(w).nodes), w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <1>2, <2>1, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF DrainNodes, FoldP

LEMMA SwitchS ==
  ASSUME NEW w, WorldS(w), Prepared(U(w))
  PROVE  WorldS(Switch(w))
  <1>1. U(w).form = "epoch" => U(w).targets # << >>
    BY DEF Prepared
  <1>2. WorldS(Enter(w, "switching"))
    BY <1>1, EnterS
  <1>3. WorldS(SetU(Enter(w, "switching"), "switchBegan", TRUE))
    BY <1>2, SetUS DEF UFields, SeqUFields, RouteUFields
  <1>4. IsSeq(U(w).nodes) /\ IsSeq(U(w).targets)
    BY WorldFactsS
  <1> QED
    BY <1>3, <1>4, SwitchEachS, PromoteTargetsS DEF Switch

LEMMA ProgressTrialS ==
  ASSUME NEW w, WorldS(w), U(w).form = "epoch" => U(w).tserving # {}
  PROVE  WorldS(ProgressTrial(w))
  <1> DEFINE u == U(w)
             w1 == IF ~u.draining /\ ~Part(u) THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
             u1 == U(w1)
             drained == u1.draining /\ u1.drained = DOMAIN u1.nodes
  <1>1. WorldS(w1)
    <2>1. CASE ~u.draining /\ ~Part(u)
      BY <2>1, SetUDrainingS, DrainNodesS
    <2>2. CASE ~(~u.draining /\ ~Part(u))
      BY <2>2
    <2> QED
      BY <2>1, <2>2
  <1>2. WorldS(Committed(SetU(w1, "commitAsked", FALSE)))
    BY <1>1, SetUS, CommittedS DEF UFields, SeqUFields, RouteUFields
  <1> HIDE DEF w1, u1, drained
  <1> QED
    BY <1>1, <1>2 DEF ProgressTrial, w1, u1, drained

(* An epoch update on trial routes every new request to its targets, one of *)
(* which serves.                                                            *)
LEMMA CommitTrialS ==
  ASSUME NEW w, WorldS(w), U(w).form = "epoch" => U(w).tserving # {}
  PROVE  WorldS(CommitTrial(w))
  <1> DEFINE u == U(w)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1>a. {"share", "commitAsked"} \subseteq UFields \ (SeqUFields \cup RouteUFields)
        /\ {"form", "tserving"} \subseteq UFields \ {"share", "commitAsked"}
    BY DEF UFields, SeqUFields, RouteUFields
  <1>1. CASE u.form # "epoch"
    BY <1>1, CommittedS DEF CommitTrial
  <1>2. CASE u.form = "epoch" /\ Part(u)
    <2> DEFINE w1 == SetU(w, "share", Whole)
               w2 == Route(w1, u.te, Whole)
               w3 == SetU(w2, "commitAsked", TRUE)
    <2>1. LaunchedEpoch(u.te)
      <3>1. PICK k \in u.tserving : TRUE
        BY <1>2
      <3> QED
        BY <3>1, RoutedFactsS
    <2>2. WorldS(w1) /\ U(w1).form = u.form /\ U(w1).tserving = u.tserving
      BY <1>a, SetUS, SetUShape DEF WorldS
    <2>3. WorldS(w2) /\ U(w2) = U(w1)
      BY <2>1, <2>2, RouteS
    <2>4. WorldS(w3) /\ U(w3).form = u.form /\ U(w3).tserving = u.tserving
      BY <1>a, <2>2, <2>3, SetUS, SetUShape DEF WorldS
    <2>5. WorldS(ProgressTrial(w3))
      BY <1>2, <2>4, ProgressTrialS
    <2> HIDE DEF w1, w2, w3
    <2> QED
      BY <1>0, <1>2, <2>5 DEF CommitTrial, w1, w2, w3
  <1>3. CASE u.form = "epoch" /\ ~Part(u)
    <2>1. WorldS(SetU(w, "commitAsked", TRUE)) /\ U(SetU(w, "commitAsked", TRUE)).form = u.form
          /\ U(SetU(w, "commitAsked", TRUE)).tserving = u.tserving
      BY <1>a, SetUS, SetUShape DEF WorldS
    <2> QED
      BY <1>0, <1>3, <2>1, ProgressTrialS DEF CommitTrial
  <1> QED
    BY <1>1, <1>2, <1>3

LEMMA ProgressS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(Progress(w))
  <1> DEFINE u == U(w)
  <1>1. u.phase = "preparing" /\ Prepared(u) => WorldS(Switch(w))
    BY SwitchS
  <1>2. u.phase = "switching" /\ ~u.back => WorldS(ProgressSwitch(w))
    BY ProgressSwitchS
  <1>3. u.phase = "trial" /\ u.form = "epoch" => WorldS(ProgressTrial(w))
    <2>1. u.phase = "trial" /\ u.form = "epoch" => u.tserving # {}
      BY WorldFactsS DEF UpdateRouted
    <2> QED
      BY <2>1, ProgressTrialS
  <1>4. WorldS(ProgressRollback(w))
    BY ProgressRollbackS
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Progress

LEMMA MarkSwappedS ==
  ASSUME NEW w, WorldS(w), NEW i, NEW add
  PROVE  WorldS(MarkSwapped(w, i, add)) /\ U(MarkSwapped(w, i, add)).form = U(w).form
  <1> DEFINE p == U(w).program
             v == [p EXCEPT !.swapped = Filter(@, LAMBDA x : x # i) \o (IF add THEN << i >> ELSE << >>)]
  <1>1. IsSeq(p.swapped) /\ ProgramOK(p)
    BY WorldFactsS
  <1>2. IsSeq(Filter(p.swapped, LAMBDA x : x # i))
    <2> HIDE DEF p
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. IsSeq(Filter(p.swapped, LAMBDA x : x # i) \o (IF add THEN << i >> ELSE << >>))
    BY <1>2, IsSeqConcat, IsSeqOne, IsSeqEmpty
  <1>4. ProgramOK(v) /\ v.on = p.on
    BY <1>1, <1>3 DEF ProgramOK, PFields
  <1>5. p.on => U(w).form # "epoch"
    BY WorldFactsS DEF UpdateRouted
  <1> HIDE DEF v
  <1> QED
    BY <1>4, <1>5, SetUProgramS DEF MarkSwapped, v

LEMMA SwitchProgramRecordsS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(SwitchProgramRecords(w)) /\ U(SwitchProgramRecords(w)).form = U(w).form
  <1> DEFINE w1 == OnRecords(w, PreviousRecords(w), "switched")
             w2 == SetU(w1, "switchBegan", TRUE)
             v == [U(w1).program EXCEPT !.switched = TRUE]
  <1>1. WorldS(w1) /\ U(w1) = U(w)
    BY PreviousRecordsSeqS, OnRecordsS
  <1>a. "switchBegan" \in UFields \ (SeqUFields \cup RouteUFields)
        /\ {"program", "form"} \subseteq UFields \ {"switchBegan"}
    BY DEF UFields, SeqUFields, RouteUFields
  <1>2. WorldS(w2) /\ U(w2).program = U(w).program /\ U(w2).form = U(w).form
    BY <1>1, <1>a, SetUS, SetUShape DEF WorldS
  <1>3. ProgramOK(v) /\ v.on = U(w).program.on
    BY <1>1, WorldFactsS DEF ProgramOK, PFields
  <1>4. U(w).program.on => U(w).form # "epoch"
    BY WorldFactsS DEF UpdateRouted
  <1> HIDE DEF w1, w2, v
  <1> QED
    BY <1>2, <1>3, <1>4, SetUProgramS DEF SwitchProgramRecords, w1, w2, v

LEMMA ProgramDeclinedS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(ProgramDeclined(w))
  <1>1. ~NoProgram.on
    BY DEF NoProgram
  <1>2. WorldS(SetCont(w, NoCont))
    BY SetContS, ContKinds, NoContOK
  <1> DEFINE w1 == SetU(SetCont(w, NoCont), "program", NoProgram)
  <1>3. WorldS(w1)
    BY <1>1, <1>2, SetUProgramS, NoProgramOK
  <1>4. IsSeq(U(w1).nodes)
    BY <1>3, WorldFactsS
  <1>5. ProgramDeclined(w) = PrepareEach(w1, U(w1).nodes)
    BY DEF ProgramDeclined
  <1> HIDE DEF w1
  <1> QED
    BY <1>3, <1>4, <1>5, PrepareEachS

LEMMA ProgramRollBackS ==
  ASSUME NEW w, WorldS(w), NEW rest, IsSeq(rest)
  PROVE  WorldS(ProgramRollBack(w, rest))
  <1> DEFINE u == U(w)
             x1 == SetU(SetCont(w, NoCont), "failed", TRUE)
             w1 == Enter(SetU(x1, "back", TRUE), "switching")
             Op(s, i) == [w |-> ProgramAsk(s.w, u.program.replicas[i].launch, FALSE, TRUE),
                          p |-> Append(s.p, Pending(Ticket(s.w), i, TRUE, 0))]
             FoldP(s) == WorldS(s.w) /\ IsSeq(s.p)
             st == Fold(u.program.swapped, [w |-> w1, p |-> rest], Op)
  <1>1. WorldS(w1)
    <2>0. "failed" \in UFields \ (SeqUFields \cup RouteUFields)
      BY DEF UFields, SeqUFields, RouteUFields
    <2>1. WorldS(x1)
      BY <2>0, SetContS, ContKinds, NoContOK, SetUS
    <2>2. WorldS(SetU(x1, "back", TRUE)) /\ U(SetU(x1, "back", TRUE)).back = TRUE
      BY <2>1, SetUBackS
    <2> QED
      BY <2>2, EnterS
  <1>2. IsSeq(u.program.swapped)
    BY WorldFactsS
  <1>3. FoldP([w |-> w1, p |-> rest])
    BY <1>1 DEF FoldP
  <1>4. \A acc : \A j \in 1..Len(u.program.swapped) : FoldP(acc) => FoldP(Op(acc, u.program.swapped[j]))
    BY ProgramAskS, IsSeqAppend DEF FoldP
  <1>5. FoldP(st)
    <2> HIDE DEF Op, FoldP, w1, x1, u
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1> HIDE DEF st, w1, x1, Op
  <1> QED
    BY <1>5, ProgramRolledBackS, SetContS, ContKinds, ProgramsContOK DEF ProgramRollBack, FoldP, st, w1, x1, Op

LEMMA ProgramBuiltS ==
  ASSUME NEW w, WorldS(w), U(w).form # "epoch", NEW i, NEW rest, IsSeq(rest)
  PROVE  WorldS(ProgramBuilt(w, i, rest))
  <1> DEFINE w1 == SwitchProgramRecords(MarkSwapped(SetCont(w, NoCont), i, TRUE))
             replicas == U(w1).program.replicas
             others == [j \in 1..(Len(replicas) - 1) |-> IF j < i THEN j ELSE j + 1]
             Op(s, j) == [w |-> ProgramAsk(s.w, replicas[j].launch, FALSE, FALSE),
                          p |-> Append(s.p, Pending(Ticket(s.w), j, FALSE, 0))]
             FoldP(s) == WorldS(s.w) /\ IsSeq(s.p)
             st == Fold(others, [w |-> Enter(w1, "switching"), p |-> rest], Op)
  <1>1. WorldS(w1) /\ U(w1).form # "epoch"
    <2>1. WorldS(SetCont(w, NoCont)) /\ U(SetCont(w, NoCont)) = U(w)
      BY SetContS, ContKinds, NoContOK
    <2>2. WorldS(MarkSwapped(SetCont(w, NoCont), i, TRUE))
          /\ U(MarkSwapped(SetCont(w, NoCont), i, TRUE)).form = U(w).form
      BY <2>1, MarkSwappedS
    <2> QED
      BY <2>2, SwitchProgramRecordsS
  <1>2. IsSeq(replicas)
    BY <1>1, WorldFactsS
  <1>3. IsSeq(others)
    <2>1. Len(replicas) - 1 \in Int
      BY <1>2, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>4. FoldP([w |-> Enter(w1, "switching"), p |-> rest])
    BY <1>1, EnterS DEF FoldP
  <1>5. \A acc : \A j \in 1..Len(others) : FoldP(acc) => FoldP(Op(acc, others[j]))
    BY ProgramAskS, IsSeqAppend DEF FoldP
  <1>6. FoldP(st)
    <2> HIDE DEF Op, FoldP, w1, others, replicas
    <2> QED
      BY ONLY <1>3, <1>4, <1>5, FoldInv, IsaM("blast")
  <1>7. WorldS(CommitProgram(w1))
    BY <1>1, CommitProgramS
  <1> HIDE DEF st, w1, Op, others, replicas
  <1> QED
    BY <1>6, <1>7, CommitProgramS, SetContS, ContKinds, ProgramsContOK DEF ProgramBuilt, FoldP, st, w1, Op, others, replicas

LEMMA ProgramDoneS ==
  ASSUME NEW w, WorldS(w), NEW ticket, NEW outcome
  PROVE  WorldS(ProgramDone(w, ticket, outcome))
  <1> DEFINE c == w.d.cont
             at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
             rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
  <1>1. IsSeq(rest)
    <2>1. Len(c.pending) - 1 \in Int
      BY WorldFactsS, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>2. U(w).program.on => \A ii, rr : IsSeq(rr) => WorldS(ProgramBuilt(w, ii, rr))
    <2>1. U(w).program.on => U(w).form # "epoch"
      BY WorldFactsS DEF UpdateRouted
    <2> QED
      BY <2>1, ProgramBuiltS
  <1> HIDE DEF rest
  <1> QED
    BY <1>1, <1>2, ProgramDeclinedS, ProgramUnbuiltS, ProgramInstalledS, ProgramRestoreDoneS
    DEF ProgramDone, rest

LEMMA CommitUpdateS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(CommitUpdate(w))
  <1>1. U(w).phase = "trial" => (U(w).form = "epoch" => U(w).tserving # {})
    BY WorldFactsS DEF UpdateRouted
  <1>2. U(w).phase = "trial" => WorldS(Settle(CommitTrial(w)))
    BY <1>1, CommitTrialS, SettleS
  <1> QED
    BY <1>2, SetUS DEF CommitUpdate, UFields, SeqUFields, RouteUFields
