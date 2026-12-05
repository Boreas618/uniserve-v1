-------------------------- MODULE RequestEventsFull --------------------------
(***************************************************************************)
(* `FullInv` is an invariant of RequestEvents under `Design` and `Sizes`, *)
(* and gives the safety properties `IndInv` does not: E1 (the consumer's  *)
(* tokens and scores), E2_EndsWithTerminal, E2_ScheduledFirst, E4 and E5. *)
(* With `Safe` of RequestEventsStep, every property of `Safety` holds,    *)
(* and so does `E4_PositionMonotone`.                                      *)
(***************************************************************************)
EXTENDS RequestEventsConsumer, RequestEventsTake

USE Assumptions DEF Design, Sizes, NONE

LEMMA InitFull == Init => FullInv
  <1> SUFFICES ASSUME Init PROVE FullInv
    OBVIOUS
  <1>1. IndInv
    BY InitInv
  <1>2. PICK score \in BOOLEAN, transfer \in BOOLEAN :
          /\ lives = <<NewLife(0, score, transfer, 0)>>
          /\ re = [hasRec |-> TRUE, toks |-> <<>>, score |-> score, transfer |-> transfer,
                   resume |-> 0, num |-> 0, hold |-> TRUE, counted |-> 0, pending |-> NONE,
                   resumed |-> FALSE, scheduled |-> FALSE, pp |-> 0, rep |-> 0, open |-> TRUE]
          /\ cons = [toks |-> <<>>, scores |-> <<>>, nsched |-> 0, migs |-> 0, terms |-> 0,
                     term |-> NONE, phase |-> "top", wrote |-> FALSE, asked |-> score]
    BY DEF Init
  <1> DEFINE N == NewLife(0, score, transfer, 0)
  <1>3. /\ N \in LifeRec /\ N.journal = <<>> /\ N.gen0 = 0 /\ N.made = 0
        /\ N.score = score /\ N.adm = FALSE
    BY NewLifeType DEF NewLife
  <1>13. N.pos \in Nat
    BY <1>3 DEF LifeRec
  <1>4. /\ lives \in Seq(LifeRec) /\ Len(lives) = 1 /\ lives[1] = N
        /\ committed = 0 /\ st.life = 1 /\ st.cur = 0 /\ mig = NoMig /\ adopted = 0
    BY <1>2, <1>3 DEF Init
  <1>5. Jn = <<>>
    BY <1>3, <1>4 DEF Jn
  <1>6. <<>> = [i \in 1..0 |-> i] /\ <<>> = [i \in 1..0 |-> i - 1] /\ Len(<<>>) = 0
    OBVIOUS
  <1>7. JournalInv
    <2>1. JournalC(N, 0)
      BY NewLifeJournal
    <2> QED
      BY <1>4, <2>1, JournalNow
  <1>8. NoMig.stage = NONE
    BY DEF NoMig
  <1>9. OrderInv
    BY <1>2, <1>4, <1>5, <1>6, <1>8 DEF OrderInv
  <1>10. TokInv
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>8 DEF TokInv, E1_TokensExact, E1_FinishedWhole
  <1>11. ScoreInv
    <2>1. /\ re.rep <= re.pp /\ re.pp <= PromptLen /\ cons.scores = [i \in 1..re.pp |-> i - 1]
      BY <1>2, <1>6
    <2>2. st.life # 0 =>
             /\ \A i \in 1..st.cur : Jn[i].k = "Scores" => Jn[i].b + re.rep <= re.pp
             /\ \A i \in (st.cur + 1)..Len(Jn) : Jn[i].k = "Scores" => Jn[i].a + re.rep >= re.pp
             /\ lives[st.life].score => re.pp <= lives[st.life].pos + re.rep
      BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>13
    <2>3. /\ (cons.asked /\ Len(cons.toks) > 0 => re.pp = PromptLen)
          /\ (cons.asked /\ Len(cons.toks) = 0 /\ st.life # 0 => lives[st.life].score)
          /\ (Len(cons.toks) = 0 => re.score = cons.asked)
          /\ (mig.stage = "accept" /\ Len(cons.toks) = 0 =>
                 /\ mig.rec.score = cons.asked
                 /\ cons.asked => lives[mig.life].score)
      BY <1>2, <1>3, <1>4, <1>6, <1>8
    <2> QED
      BY <2>1, <2>2, <2>3 DEF ScoreInv
  <1>12. CommitInv
    BY <1>2, <1>4, <1>8 DEF CommitInv
  <1> QED
    BY <1>1, <1>7, <1>9, <1>10, <1>11, <1>12 DEF FullInv

LEMMA StutterFull ==
  ASSUME FullInv, UNCHANGED vars
  PROVE  FullInv'
  <1>1. IndInv'
    BY StutterStep DEF FullInv
  <1>2. Jn' = Jn
    BY DEF vars, Jn
  <1> QED
    BY <1>1, <1>2 DEF vars, FullInv, JournalInv, Journal, OrderLife, TokLife, ScoreLife,
       CommitLife, OrderInv, TokInv, ScoreInv, CommitInv, E1_TokensExact, E1_FinishedWhole

LEMMA NextFull ==
  ASSUME FullInv, [Next]_vars
  PROVE  FullInv'
  BY EngineNextFull, PollTakeFull, PollEndedFull, PollWaitFull, MigStartFull, MigReadyFull,
     MigAcceptFull, BatchFull, FmtFull, IdleFull, CancelFull, ExecFull, StutterFull
     DEF Next, ConsumerStep

THEOREM FullInvariant == Spec => []FullInv
  <1>1. Init => FullInv
    BY InitFull
  <1>2. FullInv /\ [Next]_vars => FullInv'
    BY NextFull
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

LEMMA FullSafety ==
  FullInv => /\ E1_TokensExact /\ E1_ScoresExact /\ E1_FinishedWhole /\ E1_ScoresWhole
             /\ E2_EndsWithTerminal /\ E2_ScheduledFirst
             /\ E4_PositionCommitted /\ E5_AdoptedStays
  <1> SUFFICES ASSUME FullInv
               PROVE  /\ E1_TokensExact /\ E1_ScoresExact /\ E1_FinishedWhole /\ E1_ScoresWhole
                      /\ E2_EndsWithTerminal /\ E2_ScheduledFirst
                      /\ E4_PositionCommitted /\ E5_AdoptedStays
    OBVIOUS
  <1>1. re \in ReRec /\ cons \in ConsRec /\ lives \in Seq(LifeRec)
    BY DEF FullInv, IndInv, TypeInv
  <1>2. /\ re.pp \in Nat /\ cons.scores = [i \in 1..re.pp |-> i - 1]
        /\ Len(cons.scores) = re.pp
    BY <1>1 DEF FullInv, ScoreInv, ReRec
  <1>3. E1_TokensExact /\ E1_FinishedWhole
    BY DEF FullInv, TokInv
  <1>4. E1_ScoresExact
    BY <1>2 DEF E1_ScoresExact
  <1>5. E1_ScoresWhole
    <2> SUFFICES ASSUME cons.term = "Finished", cons.asked PROVE Len(cons.scores) = PromptLen
      BY DEF E1_ScoresWhole
    <2>1. Len(cons.toks) = MaxGen /\ MaxGen >= 1
      BY DEF FullInv, TokInv, E1_FinishedWhole
    <2>2. re.pp = PromptLen
      BY <2>1 DEF FullInv, ScoreInv
    <2> QED
      BY <1>2, <2>2
  <1>6. E2_EndsWithTerminal /\ E2_ScheduledFirst /\ E5_AdoptedStays
    BY DEF FullInv, OrderInv, E2_EndsWithTerminal, E2_ScheduledFirst, E5_AdoptedStays
  <1>7. E4_PositionCommitted
    <2>1. \A l \in 1..Len(lives) : lives[l].declared <= committed
      BY JournalNow DEF FullInv, JournalC, CommitLifeC
    <2>2. DOMAIN lives = 1..Len(lives)
      BY DomainLives DEF FullInv
    <2> QED
      BY <2>1, <2>2 DEF FullInv, CommitInv, E4_PositionCommitted
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7

(***************************************************************************)
(* The record's position never goes back while the record exists.          *)
(***************************************************************************)

Monotone == re.hasRec' => (re.num' >= re.num /\ re.resume' >= re.resume)

\* Taking an event raises the record's position at most.
LEMMA TakeMonotone ==
  ASSUME FullInv, TakeAct
  PROVE  re'.num >= re.num /\ re'.resume = re.resume
  <1> DEFINE e == NextEv
             p == Pends(re, e)
  <1>1. re \in ReRec /\ WFEv(e)
    BY TakeCommon
  <1>2. p.r \in ReRec /\ p.r.num >= re.num /\ p.r.resume = re.resume
    BY <1>1 DEF Pends, ReRec, Max2, Min2, WFEv, EvRec
  <1>3. p.out # NoEv => RecvEv(p.out)
    BY <1>1, PendsFacts
  <1>4. p.out # NoEv =>
           /\ Observe(p.r, p.out).num \in Nat
           /\ Observe(p.r, p.out).num >= p.r.num /\ Observe(p.r, p.out).resume = p.r.resume
    <2>1. Len(p.r.toks) \in Nat
      BY <1>2, LenProperties DEF ReRec
    <2> QED
      BY <1>2, <1>3, <2>1 DEF Observe, ReRec, Max2, RecvEv, EvRec
  <1>5. CASE p.out = NoEv
    BY <1>2, <1>5 DEF TakeAct, ReRec
  <1>6. CASE p.out # NoEv
    <2>1. re' = Observe(p.r, p.out)
      BY <1>6 DEF TakeAct
    <2>2. p.r.num \in Nat /\ re.num \in Nat
      BY <1>1, <1>2 DEF ReRec
    <2> QED
      BY <1>2, <1>4, <1>6, <2>1, <2>2
  <1> QED
    BY <1>5, <1>6

LEMMA MonotoneStep ==
  ASSUME FullInv, [Next]_vars
  PROVE  Monotone
  <1>1. re \in ReRec
    BY DEF FullInv, IndInv, TypeInv
  <1>2. CASE EngineNext
    <2>1. re' = re
      BY <1>2 DEF EngineNext, EngineStep, EAdmit, EPrefill, EDecode, EEnd
    <2> QED
      BY <1>1, <2>1 DEF Monotone, ReRec
  <1>3. CASE PollTake
    BY <1>1, <1>3, TakeMonotone DEF PollTake, TakeAct, Monotone, ReRec
  <1>4. CASE Batch
    <2>1. CASE re.pending # NONE \/ ~Avail \/ NextEv.u # st.lastU
      BY <1>1, <1>4, <2>1 DEF Batch, Monotone, ReRec
    <2>2. CASE ~(re.pending # NONE \/ ~Avail \/ NextEv.u # st.lastU)
      BY <1>1, <1>4, <2>2, TakeMonotone DEF Batch, TakeAct, Monotone, ReRec
    <2> QED
      BY <2>1, <2>2
  <1>5. CASE PollEnded \/ PollWait \/ Fmt \/ Idle \/ Cancel
    BY <1>1, <1>5 DEF PollEnded, PollWait, Fmt, Idle, Cancel, Monotone, ReRec
  <1>6. CASE MigStart \/ MigReady
    BY <1>1, <1>6 DEF MigStart, MigReady, Fail, Observe, ErrEv, Ev, Terminal, Monotone, ReRec,
       Dropping
  <1>7. CASE MigAccept
    <2>1. mig.stage = "accept"
      BY <1>7 DEF MigAccept
    <2>2. mig.rec.resume = Max2(re.resume, re.num)
      BY <2>1 DEF FullInv, CommitInv
    <2> QED
      BY <1>1, <1>7, <2>2 DEF MigAccept, Dropping, Monotone, ReRec, Max2
  <1>8. CASE Exec
    BY <1>1, <1>8 DEF Exec, Dropping, Monotone, ReRec, Max2
  <1>9. CASE UNCHANGED vars
    BY <1>1, <1>9 DEF vars, Monotone, ReRec
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF Next, ConsumerStep

THEOREM PositionMonotone == Spec => E4_PositionMonotone
  <1>1. FullInv /\ [Next]_vars => [Monotone]_vars
    BY MonotoneStep
  <1>2. Spec => []FullInv
    BY FullInvariant
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec, E4_PositionMonotone, Monotone

THEOREM AllSafety == Spec => []Safety /\ E4_PositionMonotone
  <1>1. Spec => [](/\ E2_NoMigratable /\ E2_OneTerminal
                   /\ E3_OneServer /\ E3_NoOrphan
                   /\ E6_MigrationBudget)
    BY Safe
  <1>2. Spec => []FullInv
    BY FullInvariant
  <1>3. FullInv => /\ E1_TokensExact /\ E1_ScoresExact /\ E1_FinishedWhole /\ E1_ScoresWhole
                   /\ E2_EndsWithTerminal /\ E2_ScheduledFirst
                   /\ E4_PositionCommitted /\ E5_AdoptedStays
    BY FullSafety
  <1>4. Spec => []Safety
    BY <1>1, <1>2, <1>3, PTL DEF Safety
  <1> QED
    BY <1>4, PositionMonotone
=============================================================================
