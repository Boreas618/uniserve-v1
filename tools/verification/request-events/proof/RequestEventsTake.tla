------------------------- MODULE RequestEventsTake ---------------------------
(***************************************************************************)
(* Taking the stream's next event keeps `FullInv` (`PollTake`, `Batch`):  *)
(* the event continues what the consumer holds. A token is the one after  *)
(* the consumer's last (`TokLife`: the journal's tokens are consecutive    *)
(* and increasing, those up to the stream's position already received); a *)
(* chunk of scores starts where the consumer's scores end once the        *)
(* positions the stream still repeats are dropped (`ScoreLife`: the       *)
(* chunks are contiguous); a Finished follows the token `MaxGen`.         *)
(***************************************************************************)
EXTENDS RequestEventsEngines

USE Assumptions DEF Design, Sizes, NONE

\* What `PollTake` and the rest of `Batch` do with the next event (`TakeStep`'s hypotheses).
TakeAct ==
    /\ Live /\ cons.phase \in {"top", "poll", "batch"} /\ re.pending = NONE /\ Avail
    /\ st' = TakeSt
    /\ Pends(re, NextEv).out = NoEv =>
          /\ re' = Pends(re, NextEv).r
          /\ cons' \in {[cons EXCEPT !.phase = "poll"], cons}
    /\ Pends(re, NextEv).out # NoEv =>
          /\ re' = Observe(Pends(re, NextEv).r, Pends(re, NextEv).out)
          /\ cons' = Receive(cons, Pends(re, NextEv).out, "batch")
    /\ UNCHANGED <<lives, nextUnit, committed, ends, mig, execs, idles, spent, adopted>>

\* The consumer's prompt scores `0 .. m - 1` followed by `m .. q - 1`.
LEMMA ScoresConcat ==
  ASSUME NEW m \in Nat, NEW q \in Nat, m <= q
  PROVE  [i \in 1..m |-> i - 1] \o [i \in 1..(q - m) |-> m + i - 1] = [i \in 1..q |-> i - 1]
  <1> DEFINE s == [i \in 1..m |-> i - 1]
             t == [i \in 1..(q - m) |-> m + i - 1]
  <1>1. s \in Seq(Nat) /\ t \in Seq(Nat) /\ Len(s) = m /\ Len(t) = q - m
    BY IsASeq
  <1>2. /\ Len(s \o t) = q
        /\ \A i \in 1..q : (s \o t)[i] = IF i <= m THEN s[i] ELSE t[i - m]
    BY <1>1, ConcatProperties
  <1>3. s \o t \in Seq(Nat)
    BY <1>1, ConcatProperties
  <1>4. \A i \in 1..q : (s \o t)[i] = i - 1
    BY <1>2
  <1>5. DOMAIN (s \o t) = 1..q
    BY <1>2, <1>3
  <1> QED
    BY <1>4, <1>5

\* The consumer's tokens `1 .. n` followed by `n + 1`.
LEMMA TokensAppend ==
  ASSUME NEW n \in Nat
  PROVE  Append([i \in 1..n |-> i], n + 1) = [i \in 1..(n + 1) |-> i]
  <1> DEFINE s == [i \in 1..n |-> i]
  <1>1. s \in Seq(Nat) /\ Len(s) = n
    BY IsASeq
  <1>2. /\ Append(s, n + 1) \in Seq(Nat) /\ Len(Append(s, n + 1)) = n + 1
        /\ \A i \in 1..n : Append(s, n + 1)[i] = s[i]
        /\ Append(s, n + 1)[n + 1] = n + 1
    BY <1>1, AppendProperties
  <1>3. \A i \in 1..(n + 1) : Append(s, n + 1)[i] = i
    BY <1>2
  <1> QED
    BY <1>2, <1>3

(***************************************************************************)
(* What every take starts from.                                            *)
(***************************************************************************)

LEMMA TakeCommon ==
  ASSUME FullInv, TakeAct
  PROVE  LET s == st.life
             J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
         IN /\ IndInv'
            /\ s \in 1..Len(lives) /\ s # 0 /\ L \in LifeRec /\ JournalC(L, committed)
            /\ J \in Seq(EvRec) /\ Len(J) \in Nat /\ k \in Nat /\ k + 1 \in 1..Len(J)
            /\ Jn = J /\ e = J[k + 1] /\ WFEv(e)
            /\ st'.life = s /\ st'.cur = k + 1 /\ Jn' = J
            /\ JournalInv'
            /\ mig.stage = NONE /\ mig' = mig /\ adopted' = adopted /\ committed' = committed
            /\ lives' = lives
            /\ re \in ReRec /\ cons \in ConsRec /\ Len(cons.toks) \in Nat
            /\ cons.term = NONE
            /\ committed \in Nat
            /\ \A i \in 1..Len(J) : WFEv(J[i])
            /\ e.a \in Nat /\ e.b \in Nat
  <1> DEFINE s == st.life
             J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
  <1>1. IndInv'
    BY TakeStep DEF FullInv, TakeAct
  <1>2. IndInv /\ Avail
    BY DEF FullInv, TakeAct
  <1>3. /\ s \in 1..Len(lives) /\ Jn = J /\ k + 1 \in 1..Len(Jn) /\ e = J[k + 1] /\ WFEv(e)
    BY <1>2, NextEvFacts
  <1>4. L \in LifeRec /\ WFSeq(J)
    BY <1>2, <1>3, JournalWF
  <1>5. JournalC(L, committed)
    BY <1>3, JournalNow DEF FullInv
  <1>6. TakeSt.life = s /\ TakeSt.cur = k + 1
    BY <1>2, TakeStFacts
  <1>7. mig.stage = NONE
    BY <1>2, NotMigrating DEF TakeAct
  <1>8. re \in ReRec /\ cons \in ConsRec /\ Len(cons.toks) \in Nat /\ k \in Nat
    BY <1>2, ConsumerStart, LenProperties DEF ConsRec
  <1>9. Jn' = J
    BY <1>3, <1>6 DEF TakeAct, Jn
  <1>10. JournalInv'
    BY DEF FullInv, TakeAct, JournalInv, Journal, CommitLife
  <1>11. e.a \in Nat /\ e.b \in Nat
    BY <1>3 DEF WFEv, EvRec
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, LenProperties
       DEF TakeAct, WFSeq, Live, FullInv, CommitInv

\* An admitted life's first event is its scheduling; any other life writes only migratable ends.
LEMMA FirstEvent ==
  ASSUME FullInv, TakeAct, NextEv.k \in {"Scores", "Commit", "Tok", "Fin"}
  PROVE  st.cur >= 1 /\ (lives[st.life].adm => re.scheduled)
  <1> DEFINE J == lives[st.life].journal
             L == lives[st.life]
  <1>1. /\ st.life \in 1..Len(lives) /\ L \in LifeRec /\ JournalC(L, committed)
        /\ st.cur \in Nat /\ st.cur + 1 \in 1..Len(J) /\ NextEv = J[st.cur + 1] /\ Jn = J
    BY TakeCommon
  <1>2. CASE L.adm
    <2>1. J[1].k = "Sched"
      BY <1>1, <1>2 DEF JournalC, OrderLife
    <2>2. st.cur >= 1
      BY <1>1, <2>1
    <2> QED
      BY <1>1, <2>2 DEF FullInv, OrderInv
  <1>3. CASE ~L.adm
    BY <1>1, <1>3 DEF JournalC, OrderLife
  <1> QED
    BY <1>2, <1>3

\* What the stream, the request's events and the consumer hold of the order after a take.
LEMMA TakeOrder ==
  ASSUME FullInv, TakeAct,
         cons'.term # "Ended",
         cons'.term = NONE /\ Terminal(NextEv) => re'.pending # NONE,
         lives[st.life].adm => re'.scheduled,
         re'.scheduled => cons'.nsched > 0,
         Len(cons'.toks) > 0 => cons'.nsched > 0,
         re'.hasRec => re.hasRec
  PROVE  OrderInv'
  <1>1. /\ st'.life = st.life /\ st'.cur = st.cur + 1 /\ Jn' = lives[st.life].journal
        /\ NextEv = lives[st.life].journal[st.cur + 1] /\ st.life # 0
        /\ lives' = lives /\ mig' = mig /\ adopted' = adopted /\ mig.stage = NONE
    BY TakeCommon
  <1>2. adopted' # 0 => ~re'.hasRec /\ Len(lives') = adopted' /\ mig'.stage = NONE
    BY <1>1 DEF FullInv, OrderInv
  <1>3. st'.life # 0 /\ st'.cur >= 1 /\ cons'.term = NONE /\ Terminal(Jn'[st'.cur])
           => re'.pending # NONE
    BY <1>1
  <1>4. st'.life # 0 /\ st'.cur >= 1 /\ lives'[st'.life].adm => re'.scheduled
    BY <1>1
  <1> QED
    BY <1>2, <1>3, <1>4 DEF OrderInv

(***************************************************************************)
(* Each kind of event.                                                     *)
(***************************************************************************)

\* A migratable end becomes the pending migration.
LEMMA TakeMig ==
  ASSUME FullInv, TakeAct, NextEv.k = "Mig"
  PROVE  FullInv'
  <1> DEFINE J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
  <1>1. /\ IndInv' /\ JournalInv' /\ st'.life = st.life /\ st'.cur = k + 1 /\ Jn' = J
        /\ e = J[k + 1] /\ WFEv(e) /\ k \in Nat /\ mig.stage = NONE /\ mig' = mig
        /\ adopted' = adopted /\ committed' = committed /\ lives' = lives
        /\ re \in ReRec /\ cons \in ConsRec /\ L \in LifeRec /\ JournalC(L, committed)
        /\ st.life # 0 /\ Jn = J /\ k + 1 \in 1..Len(J) /\ e.a \in Nat /\ e.b \in Nat
    BY TakeCommon
  <1>2. Pends(re, e) = [r |-> [re EXCEPT !.pending = e.c], out |-> NoEv]
    BY DEF Pends
  <1>3. re' = [re EXCEPT !.pending = e.c] /\ e.c \in AllCauses
        /\ cons' \in {[cons EXCEPT !.phase = "poll"], cons}
    BY <1>1, <1>2 DEF TakeAct, WFEv
  <1>4. /\ re'.toks = re.toks /\ re'.hasRec = re.hasRec /\ re'.num = re.num
        /\ re'.resume = re.resume /\ re'.scheduled = re.scheduled /\ re'.pp = re.pp
        /\ re'.rep = re.rep /\ re'.score = re.score /\ re'.pending # NONE
    BY <1>1, <1>3 DEF ReRec, AllCauses
  <1>5. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = cons.term /\ cons'.asked = cons.asked
    BY <1>1, <1>3 DEF ConsRec
  <1>6. k = 0 => ~L.adm
    BY <1>1 DEF JournalC, OrderLife
  <1>7. OrderInv'
    BY <1>1, <1>4, <1>5, <1>6 DEF FullInv, OrderInv
  <1>8. TokInv'
    BY <1>1, <1>4, <1>5 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
  <1>9. ScoreInv'
    BY <1>1, <1>4, <1>5 DEF FullInv, ScoreInv
  <1>10. CommitInv'
    BY <1>1, <1>4 DEF FullInv, CommitInv
  <1> QED
    BY <1>1, <1>7, <1>8, <1>9, <1>10 DEF FullInv

\* A prompt commit raises the record's position to what the engine committed.
LEMMA TakeCommit ==
  ASSUME FullInv, TakeAct, NextEv.k = "Commit"
  PROVE  FullInv'
  <1> DEFINE J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
  <1>1. /\ IndInv' /\ JournalInv' /\ st'.life = st.life /\ st'.cur = k + 1 /\ Jn' = J
        /\ e = J[k + 1] /\ WFEv(e) /\ k \in Nat /\ mig.stage = NONE /\ mig' = mig
        /\ adopted' = adopted /\ committed' = committed /\ lives' = lives
        /\ re \in ReRec /\ cons \in ConsRec /\ L \in LifeRec /\ JournalC(L, committed)
        /\ st.life # 0 /\ Jn = J /\ k + 1 \in 1..Len(J) /\ e.a \in Nat /\ e.b \in Nat /\ committed \in Nat /\ Len(J) \in Nat
    BY TakeCommon
  <1>2. Pends(re, e) = [r |-> [re EXCEPT !.num = Max2(re.num, e.a)], out |-> NoEv]
    BY DEF Pends
  <1>3. re' = [re EXCEPT !.num = Max2(re.num, e.a)]
        /\ cons' \in {[cons EXCEPT !.phase = "poll"], cons}
    BY <1>1, <1>2 DEF TakeAct
  <1>4. /\ re'.toks = re.toks /\ re'.hasRec = re.hasRec /\ re'.num = Max2(re.num, e.a)
        /\ re'.resume = re.resume /\ re'.scheduled = re.scheduled /\ re'.pp = re.pp
        /\ re'.rep = re.rep /\ re'.score = re.score /\ re'.pending = re.pending
    BY <1>1, <1>3 DEF ReRec
  <1>5. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = cons.term /\ cons'.asked = cons.asked
    BY <1>1, <1>3 DEF ConsRec
  <1>6. st.cur >= 1 /\ (L.adm => re.scheduled)
    BY FirstEvent
  <1>7. e.a <= committed /\ e.a \in Nat
    <2>1. CommitOf(J[k + 1]) <= committed
      BY <1>1 DEF JournalC, CommitLifeC
    <2> QED
      BY <1>1, <2>1 DEF CommitOf
  <1>8. OrderInv'
    BY <1>1, <1>4, <1>5, <1>6 DEF FullInv, OrderInv, Terminal
  <1>9. TokInv'
    BY <1>1, <1>4, <1>5 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
  <1>10. ScoreInv'
    BY <1>1, <1>4, <1>5 DEF FullInv, ScoreInv
  <1>11. CommitInv'
    BY <1>1, <1>4, <1>7 DEF FullInv, CommitInv, Max2
  <1> QED
    BY <1>1, <1>8, <1>9, <1>10, <1>11 DEF FullInv

\* The scheduling: delivered, or dropped as a continuation's repeated one.
LEMMA TakeSched ==
  ASSUME FullInv, TakeAct, NextEv.k = "Sched"
  PROVE  FullInv'
  <1> DEFINE J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
  <1>1. /\ IndInv' /\ JournalInv' /\ st'.life = st.life /\ st'.cur = k + 1 /\ Jn' = J
        /\ e = J[k + 1] /\ WFEv(e) /\ k \in Nat /\ mig.stage = NONE /\ mig' = mig
        /\ adopted' = adopted /\ committed' = committed /\ lives' = lives
        /\ re \in ReRec /\ cons \in ConsRec /\ L \in LifeRec /\ JournalC(L, committed)
        /\ st.life # 0 /\ Jn = J /\ k + 1 \in 1..Len(J) /\ e.a \in Nat /\ e.b \in Nat /\ committed \in Nat /\ Len(J) \in Nat
    BY TakeCommon
  <1>2. e.a <= committed /\ e.a \in Nat /\ ~Terminal(e)
    <2>1. CommitOf(J[k + 1]) <= committed
      BY <1>1 DEF JournalC, CommitLifeC
    <2> QED
      BY <1>1, <2>1 DEF CommitOf, Terminal
  <1>3. CASE re.resumed /\ re.scheduled
    <2>1. Pends(re, e) = [r |-> [re EXCEPT !.resumed = FALSE], out |-> NoEv]
      BY <1>3 DEF Pends
    <2>2. re' = [re EXCEPT !.resumed = FALSE] /\ cons' \in {[cons EXCEPT !.phase = "poll"], cons}
      BY <1>1, <2>1 DEF TakeAct
    <2>3. /\ re'.toks = re.toks /\ re'.hasRec = re.hasRec /\ re'.num = re.num
          /\ re'.resume = re.resume /\ re'.scheduled /\ re'.pp = re.pp
          /\ re'.rep = re.rep /\ re'.score = re.score /\ re'.pending = re.pending
      BY <1>1, <1>3, <2>2 DEF ReRec
    <2>4. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
          /\ cons'.term = cons.term /\ cons'.asked = cons.asked
      BY <1>1, <2>2 DEF ConsRec
    <2>5. OrderInv'
      <3>1. /\ cons.term # "Ended" /\ (re.scheduled => cons.nsched > 0)
            /\ (Len(cons.toks) > 0 => cons.nsched > 0)
        BY DEF FullInv, OrderInv
      <3> QED
        BY <1>2, <1>3, <2>3, <2>4, <3>1, TakeOrder
    <2>6. TokInv'
      BY <1>1, <2>3, <2>4 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
    <2>7. ScoreInv'
      BY <1>1, <2>3, <2>4 DEF FullInv, ScoreInv
    <2>8. CommitInv'
      BY <1>1, <2>3 DEF FullInv, CommitInv
    <2> QED
      BY <1>1, <2>5, <2>6, <2>7, <2>8 DEF FullInv
  <1>4. CASE ~(re.resumed /\ re.scheduled)
    <2>1. Pends(re, e) = [r |-> re, out |-> e]
      BY <1>4 DEF Pends
    <2>2. e # NoEv /\ RecvEv(e)
      BY <1>1 DEF NoEv, Ev, WFEv, RecvEv
    <2>3. re' = [re EXCEPT !.scheduled = TRUE, !.num = Max2(re.num, e.a)]
          /\ cons' = Receive(cons, e, "batch")
      BY <1>1, <1>2, <2>1, <2>2 DEF TakeAct, Observe, Terminal
    <2>4. /\ re'.toks = re.toks /\ re'.hasRec = re.hasRec /\ re'.num = Max2(re.num, e.a)
          /\ re'.resume = re.resume /\ re'.scheduled /\ re'.pp = re.pp
          /\ re'.rep = re.rep /\ re'.score = re.score /\ re'.pending = re.pending
      BY <1>1, <2>3 DEF ReRec
    <2>5. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched + 1
          /\ cons'.term = cons.term /\ cons'.asked = cons.asked
      BY <1>1, <1>2, <2>3 DEF Receive, ConsRec
    <2>6. cons.nsched \in Nat
      BY <1>1 DEF ConsRec
    <2>7. OrderInv'
      BY <1>1, <1>2, <2>4, <2>5, <2>6 DEF FullInv, OrderInv
    <2>8. TokInv'
      BY <1>1, <2>4, <2>5 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
    <2>9. ScoreInv'
      BY <1>1, <2>4, <2>5 DEF FullInv, ScoreInv
    <2>10. CommitInv'
      BY <1>1, <1>2, <2>4 DEF FullInv, CommitInv, Max2
    <2> QED
      BY <1>1, <2>7, <2>8, <2>9, <2>10 DEF FullInv
  <1> QED
    BY <1>3, <1>4

\* The token after the consumer's last.
LEMMA TakeTok ==
  ASSUME FullInv, TakeAct, NextEv.k = "Tok"
  PROVE  FullInv'
  <1> DEFINE J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
             n == Len(cons.toks)
  <1>1. /\ IndInv' /\ JournalInv' /\ st'.life = st.life /\ st'.cur = k + 1 /\ Jn' = J
        /\ e = J[k + 1] /\ WFEv(e) /\ k \in Nat /\ mig.stage = NONE /\ mig' = mig
        /\ adopted' = adopted /\ committed' = committed /\ lives' = lives
        /\ re \in ReRec /\ cons \in ConsRec /\ L \in LifeRec /\ JournalC(L, committed)
        /\ st.life # 0 /\ Jn = J /\ k + 1 \in 1..Len(J) /\ e.a \in Nat /\ e.b \in Nat /\ committed \in Nat /\ Len(J) \in Nat /\ n \in Nat
        /\ cons.term = NONE /\ \A i \in 1..Len(J) : WFEv(J[i])
    BY TakeCommon
  <1>2. /\ L.gen0 <= n /\ n <= L.gen0 + L.made
        /\ \A i \in 1..k : J[i].k = "Tok" => J[i].a <= n
        /\ \A i \in (k + 1)..Len(J) : J[i].k = "Tok" => J[i].a > n
        /\ cons.toks = [i \in 1..n |-> i]
        /\ (re.hasRec => re.toks = cons.toks)
    BY <1>1 DEF FullInv, TokInv, E1_TokensExact
  <1>3. /\ L.gen0 + L.made <= MaxGen
        /\ \A i \in 1..Len(J) : J[i].k = "Tok" => L.gen0 < J[i].a /\ J[i].a <= L.gen0 + L.made
        /\ \A i, j \in 1..Len(J) : i < j /\ J[i].k = "Tok" /\ J[j].k = "Tok" => J[i].a < J[j].a
        /\ \A v \in (L.gen0 + 1)..(L.gen0 + L.made) : \E i \in 1..Len(J) : J[i].k = "Tok" /\ J[i].a = v
    BY <1>1 DEF JournalC, TokLife
  <1>4. L.gen0 \in Nat /\ L.made \in Nat /\ \A i \in 1..Len(J) : J[i].a \in Nat
    BY <1>1 DEF LifeRec, WFEv, EvRec
  \* The token is the consumer's next.
  <1>5. e.a = n + 1 /\ e.a <= L.gen0 + L.made
    <2>1. e.a > n /\ e.a <= L.gen0 + L.made
      BY <1>1, <1>2, <1>3
    <2> SUFFICES e.a = n + 1
      BY <2>1
    <2>2. n + 1 \in (L.gen0 + 1)..(L.gen0 + L.made)
      BY <1>1, <1>2, <1>4, <2>1
    <2>3. PICK i \in 1..Len(J) : J[i].k = "Tok" /\ J[i].a = n + 1
      BY <1>3, <2>2
    <2>4. ~(i \in 1..k)
      BY <1>1, <1>2, <2>3
    <2>5. CASE i = k + 1
      BY <1>1, <2>3, <2>5
    <2>6. CASE i # k + 1
      <3>1. k + 1 < i
        BY <1>1, <2>4, <2>6
      <3>2. J[k + 1].a < J[i].a
        BY <1>1, <1>3, <2>3, <3>1
      <3> QED
        BY <1>1, <2>1, <2>3, <3>2
    <2> QED
      BY <2>1, <2>5, <2>6
  <1>6. Pends(re, e) = [r |-> re, out |-> e] /\ e # NoEv /\ RecvEv(e)
    BY <1>1 DEF Pends, NoEv, Ev, WFEv, RecvEv
  <1>7. re' = Observe(re, e) /\ cons' = Receive(cons, e, "batch")
    BY <1>1, <1>6 DEF TakeAct
  <1>8. /\ re'.hasRec = re.hasRec /\ re'.resume = re.resume /\ re'.scheduled = re.scheduled
        /\ re'.pp = re.pp /\ re'.rep = re.rep /\ re'.score = re.score /\ re'.pending = re.pending
        /\ (re.hasRec => /\ re'.toks = Append(re.toks, e.a)
                         /\ re'.num = Max2(re.num, PromptLen + Len(re.toks)))
        /\ (~re.hasRec => re' = re)
    BY <1>1, <1>7 DEF Observe, Terminal, ReRec
  <1>9. /\ cons'.toks = Append(cons.toks, n + 1) /\ cons'.scores = cons.scores
        /\ cons'.nsched = cons.nsched /\ cons'.term = NONE /\ cons'.asked = cons.asked
    BY <1>1, <1>5, <1>7 DEF Receive, Terminal, ConsRec
  <1>10. cons'.toks = [i \in 1..(n + 1) |-> i] /\ Len(cons'.toks) = n + 1
    BY <1>1, <1>2, <1>9, TokensAppend
  <1>11. st.cur >= 1 /\ (L.adm => re.scheduled)
    BY FirstEvent
  <1>12. L.adm
    <2>1. ~L.adm => J[k + 1].k = "Mig"
      BY <1>1 DEF JournalC, OrderLife
    <2> QED
      BY <1>1, <2>1
  <1>13. OrderInv'
    <2>1. cons.nsched > 0
      BY <1>11, <1>12 DEF FullInv, OrderInv
    <2>2. adopted # 0 => ~re.hasRec /\ Len(lives) = adopted
      BY DEF FullInv, OrderInv
    <2> QED
      BY <1>1, <1>8, <1>9, <1>11, <2>1, <2>2 DEF FullInv, OrderInv, Terminal
  <1>14. TokInv'
    <2>1. E1_TokensExact' /\ Len(cons'.toks) <= MaxGen /\ E1_FinishedWhole'
      <3>1. E1_TokensExact'
        BY <1>10 DEF E1_TokensExact
      <3>2. Len(cons'.toks) <= MaxGen
        <4>1. n + 1 <= L.gen0 + L.made
          BY <1>5
        <4>2. L.gen0 + L.made <= MaxGen
          BY <1>3
        <4> QED
          BY <1>1, <1>4, <1>10, <4>1, <4>2
      <3>3. E1_FinishedWhole'
        BY <1>9 DEF E1_FinishedWhole
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>2. re'.hasRec => re'.toks = cons'.toks
      BY <1>2, <1>5, <1>8, <1>9
    <2>3. /\ lives'[st'.life].gen0 <= Len(cons'.toks)
          /\ Len(cons'.toks) <= lives'[st'.life].gen0 + lives'[st'.life].made
          /\ \A i \in 1..st'.cur : Jn'[i].k = "Tok" => Jn'[i].a <= Len(cons'.toks)
          /\ \A i \in (st'.cur + 1)..Len(Jn') : Jn'[i].k = "Tok" => Jn'[i].a > Len(cons'.toks)
      <3>1. \A i \in (k + 2)..Len(J) : J[i].k = "Tok" => J[i].a > n + 1
        BY <1>1, <1>3, <1>5
      <3>2. lives'[st'.life] = L /\ st'.cur = k + 1 /\ Jn' = J
        BY <1>1
      <3>3. L.gen0 <= n + 1 /\ n + 1 <= L.gen0 + L.made
        BY <1>1, <1>2, <1>4, <1>5
      <3>4. \A i \in 1..(k + 1) : J[i].k = "Tok" => J[i].a <= n + 1
        <4> SUFFICES ASSUME NEW i \in 1..(k + 1), J[i].k = "Tok" PROVE J[i].a <= n + 1
          OBVIOUS
        <4>1. CASE i = k + 1
          BY <1>1, <1>5, <4>1
        <4>2. CASE i \in 1..k
          BY <1>1, <1>2, <1>4, <4>2
        <4> QED
          BY <1>1, <4>1, <4>2
      <3>5. /\ lives'[st'.life].gen0 <= Len(cons'.toks)
            /\ Len(cons'.toks) <= lives'[st'.life].gen0 + lives'[st'.life].made
        BY <1>10, <3>2, <3>3
      <3>6. \A i \in 1..st'.cur : Jn'[i].k = "Tok" => Jn'[i].a <= Len(cons'.toks)
        BY <1>10, <3>2, <3>4
      <3>7. \A i \in (st'.cur + 1)..Len(Jn') : Jn'[i].k = "Tok" => Jn'[i].a > Len(cons'.toks)
        <4>1. (st'.cur + 1)..Len(Jn') = (k + 2)..Len(J)
          BY <1>1, <3>2
        <4> QED
          BY <1>10, <3>1, <3>2, <4>1
      <3> QED
        BY <3>5, <3>6, <3>7
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3 DEF TokInv
  <1>15. ScoreInv'
    <2>1. cons.asked => re.pp = PromptLen
      <3> SUFFICES ASSUME cons.asked PROVE re.pp = PromptLen
        OBVIOUS
      <3>1. CASE n > 0
        BY <3>1 DEF FullInv, ScoreInv
      <3>2. CASE n = 0
        <4>1. L.score
          BY <1>1, <3>2 DEF FullInv, ScoreInv
        <4>2. PICK j \in 1..k : J[j].k = "Scores" /\ J[j].b = PromptLen
          <5>1. \E j \in 1..((k + 1) - 1) : J[j].k = "Scores" /\ J[j].b = PromptLen
            BY <1>1, <4>1 DEF JournalC, ScoreLife
          <5> QED
            BY <1>1, <5>1
        <4>3. /\ J[j].b + re.rep <= re.pp /\ re.pp <= PromptLen /\ re.rep \in Nat
              /\ re.pp \in Nat
          BY <1>1, <4>2 DEF FullInv, ScoreInv, ReRec
        <4> QED
          BY <4>2, <4>3
      <3> QED
        BY <1>1, <3>1, <3>2
    <2> QED
      BY <1>1, <1>8, <1>9, <1>10, <2>1 DEF FullInv, ScoreInv
  <1>16. CommitInv'
    <2>1. re.hasRec => PromptLen + Len(re.toks) <= committed
      <3>1. CommitOf(e) = PromptLen + n /\ CommitOf(e) <= committed
        <4>1. CommitOf(J[k + 1]) <= committed
          BY <1>1 DEF JournalC, CommitLifeC
        <4> QED
          BY <1>1, <1>5, <4>1 DEF CommitOf
      <3> QED
        BY <1>2, <3>1
    <2>2. re.num \in Nat /\ re.num <= committed
      BY <1>1 DEF FullInv, CommitInv, ReRec
    <2> QED
      BY <1>1, <1>8, <2>1, <2>2 DEF FullInv, CommitInv, Max2
  <1> QED
    BY <1>1, <1>13, <1>14, <1>15, <1>16 DEF FullInv

\* The Finished, after the token `MaxGen`.
LEMMA TakeFin ==
  ASSUME FullInv, TakeAct, NextEv.k = "Fin"
  PROVE  FullInv'
  <1> DEFINE J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
             n == Len(cons.toks)
  <1>1. /\ IndInv' /\ JournalInv' /\ st'.life = st.life /\ st'.cur = k + 1 /\ Jn' = J
        /\ e = J[k + 1] /\ WFEv(e) /\ k \in Nat /\ mig.stage = NONE /\ mig' = mig
        /\ adopted' = adopted /\ committed' = committed /\ lives' = lives
        /\ re \in ReRec /\ cons \in ConsRec /\ L \in LifeRec /\ JournalC(L, committed)
        /\ st.life # 0 /\ Jn = J /\ k + 1 \in 1..Len(J) /\ e.a \in Nat /\ e.b \in Nat /\ committed \in Nat /\ Len(J) \in Nat /\ n \in Nat
        /\ cons.term = NONE /\ \A i \in 1..Len(J) : WFEv(J[i])
    BY TakeCommon
  <1>2. Pends(re, e) = [r |-> re, out |-> e] /\ e # NoEv /\ RecvEv(e) /\ Terminal(e)
    BY <1>1 DEF Pends, NoEv, Ev, WFEv, RecvEv, Terminal
  <1>3. re' = [re EXCEPT !.open = FALSE, !.hasRec = FALSE] /\ cons' = Receive(cons, e, "batch")
    BY <1>1, <1>2 DEF TakeAct, Observe
  <1>4. /\ re'.toks = re.toks /\ ~re'.hasRec /\ re'.num = re.num /\ re'.resume = re.resume
        /\ re'.scheduled = re.scheduled /\ re'.pp = re.pp /\ re'.rep = re.rep
        /\ re'.score = re.score /\ re'.pending = re.pending
    BY <1>1, <1>3 DEF ReRec
  <1>5. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = "Finished" /\ cons'.asked = cons.asked
    BY <1>1, <1>3 DEF Receive, Terminal, ConsRec
  \* The token before the Finished is `MaxGen`, which the consumer received.
  <1>6. n = MaxGen
    <2>1. k + 1 >= 2 /\ J[k].k = "Tok" /\ J[k].a = MaxGen
      <3>1. k + 1 >= 2 /\ J[(k + 1) - 1].k = "Tok" /\ J[(k + 1) - 1].a = MaxGen
        BY <1>1 DEF JournalC, TokLife
      <3> QED
        BY <1>1, <3>1
    <2>2. k \in 1..k /\ J[k].a <= n
      BY <1>1, <2>1 DEF FullInv, TokInv
    <2>3. n <= MaxGen
      BY DEF FullInv, TokInv
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3
  <1>7. OrderInv'
    <2>1. (re.scheduled => cons.nsched > 0) /\ (Len(cons.toks) > 0 => cons.nsched > 0)
      BY DEF FullInv, OrderInv
    <2>2. lives[st.life].adm => re.scheduled
      BY FirstEvent
    <2> QED
      BY <1>4, <1>5, <2>1, <2>2, TakeOrder
  <1>8. TokInv'
    BY <1>1, <1>4, <1>5, <1>6 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
  <1>9. ScoreInv'
    BY <1>1, <1>4, <1>5 DEF FullInv, ScoreInv
  <1>10. CommitInv'
    BY <1>1, <1>4 DEF FullInv, CommitInv
  <1> QED
    BY <1>1, <1>7, <1>8, <1>9, <1>10 DEF FullInv

\* A chunk of scores: its positions the stream still repeats are dropped, and the rest starts at
\* the consumer's next position.
LEMMA TakeScores ==
  ASSUME FullInv, TakeAct, NextEv.k = "Scores"
  PROVE  FullInv'
  <1> DEFINE J == lives[st.life].journal
             k == st.cur
             e == NextEv
             L == lives[st.life]
             n == Len(cons.toks)
             a == e.a
             b == e.b
             pp == re.pp
             rep == re.rep
  <1>1. /\ IndInv' /\ JournalInv' /\ st'.life = st.life /\ st'.cur = k + 1 /\ Jn' = J
        /\ e = J[k + 1] /\ WFEv(e) /\ k \in Nat /\ mig.stage = NONE /\ mig' = mig
        /\ adopted' = adopted /\ committed' = committed /\ lives' = lives
        /\ re \in ReRec /\ cons \in ConsRec /\ L \in LifeRec /\ JournalC(L, committed)
        /\ st.life # 0 /\ Jn = J /\ k + 1 \in 1..Len(J) /\ e.a \in Nat /\ e.b \in Nat /\ committed \in Nat /\ Len(J) \in Nat /\ n \in Nat
        /\ cons.term = NONE /\ \A i \in 1..Len(J) : WFEv(J[i])
    BY TakeCommon
  <1>2. a \in Nat /\ b \in Nat /\ a < b /\ pp \in Nat /\ rep \in Nat
        /\ \A i \in 1..Len(J) : J[i].a \in Nat /\ J[i].b \in Nat
    BY <1>1 DEF WFEv, EvRec, ReRec
  <1>3. /\ rep <= pp /\ pp <= PromptLen /\ cons.scores = [i \in 1..pp |-> i - 1]
        /\ \A i \in 1..k : J[i].k = "Scores" => J[i].b + rep <= pp
        /\ \A i \in (k + 1)..Len(J) : J[i].k = "Scores" => J[i].a + rep >= pp
        /\ (L.score => pp <= L.pos + rep)
        /\ (cons.asked /\ n > 0 => pp = PromptLen)
    BY <1>1 DEF FullInv, ScoreInv
  <1>4. /\ L.score /\ b <= L.pos /\ L.pos <= PromptLen /\ L.pos \in Nat
        /\ (a = 0 \/ \E j \in 1..k : J[j].k = "Scores" /\ J[j].b = a)
        /\ \A i, j \in 1..Len(J) : i < j /\ J[i].k = "Scores" /\ J[j].k = "Scores" => J[i].b <= J[j].a
    <2>1. /\ L.score /\ J[k + 1].b <= L.pos
          /\ J[k + 1].a = 0 \/ \E j \in 1..((k + 1) - 1) : J[j].k = "Scores" /\ J[j].b = J[k + 1].a
      BY <1>1 DEF JournalC, ScoreLife
    <2>2. L.pos <= PromptLen /\ L.pos \in Nat
      BY <1>1 DEF JournalC, TokLife, LifeRec
    <2>3. \A i, j \in 1..Len(J) : i < j /\ J[i].k = "Scores" /\ J[j].k = "Scores" => J[i].b <= J[j].a
      BY <1>1 DEF JournalC, ScoreLife
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3
  \* The chunk starts at the consumer's next position once the repeated positions are dropped.
  <1>5. a + rep = pp
    <2>1. a + rep >= pp
      <3>1. k + 1 \in (k + 1)..Len(J) /\ J[k + 1].k = "Scores"
        BY <1>1
      <3> QED
        BY <1>1, <1>3, <3>1
    <2>2. a + rep <= pp
      BY <1>1, <1>2, <1>3, <1>4
    <2> QED
      BY <1>2, <2>1, <2>2
  <1>6. st.cur >= 1 /\ (L.adm => re.scheduled)
    BY FirstEvent
  <1>7. ~Terminal(e) /\ e.k # "Tok"
    BY DEF Terminal
  \* What the take leaves: the next positions delivered up to the chunk's end, or the whole chunk
  \* dropped as repeated.
  <1>8. /\ re'.toks = re.toks /\ re'.hasRec = re.hasRec /\ re'.num = re.num
        /\ re'.resume = re.resume /\ re'.scheduled = re.scheduled /\ re'.score = re.score
        /\ re'.pending = re.pending
        /\ cons'.toks = cons.toks /\ cons'.nsched = cons.nsched /\ cons'.term = cons.term
        /\ cons'.asked = cons.asked
        /\ \/ /\ pp < b /\ re'.pp = b /\ re'.rep = 0
              /\ cons'.scores = cons.scores \o [i \in 1..(b - pp) |-> pp + i - 1]
           \/ /\ b - a <= rep /\ re'.pp = pp /\ re'.rep = rep - (b - a)
              /\ cons'.scores = cons.scores
    <2>1. CASE rep = 0
      <3>1. Pends(re, e) = [r |-> re, out |-> e] /\ e # NoEv /\ RecvEv(e)
        BY <1>1, <2>1 DEF Pends, NoEv, Ev, WFEv, RecvEv
      <3>2. re' = [re EXCEPT !.pp = pp + (b - a)] /\ cons' = Receive(cons, e, "batch")
        BY <1>1, <1>7, <3>1 DEF TakeAct, Observe, Terminal
      <3>3. cons'.scores = cons.scores \o [i \in 1..(b - a) |-> a + i - 1]
            /\ cons'.toks = cons.toks /\ cons'.nsched = cons.nsched /\ cons'.term = cons.term
            /\ cons'.asked = cons.asked
        BY <1>1, <3>2 DEF Receive, Terminal, ConsRec
      <3> QED
        BY <1>1, <1>2, <1>5, <2>1, <3>2, <3>3 DEF ReRec
    <2>2. CASE rep > 0
      <3> DEFINE d == Min2(rep, b - a)
      <3>1. d \in Nat /\ d > 0 /\ d <= b - a /\ d <= rep
        BY <1>2, <2>2 DEF Min2
      <3>2. Pends(re, e) = [r |-> [re EXCEPT !.rep = rep - d],
                            out |-> IF a + d < b THEN [e EXCEPT !.a = a + d] ELSE NoEv]
        BY <2>2 DEF Pends
      <3>3. CASE a + d < b
        <4> DEFINE o == [e EXCEPT !.a = a + d]
        <4>1. d = rep /\ o # NoEv /\ RecvEv(o) /\ o.k = "Scores" /\ o.a = pp /\ o.b = b
          BY <1>1, <1>2, <1>5, <3>1, <3>3 DEF Min2, NoEv, Ev, WFEv, RecvEv, EvRec
        <4>2. re' = Observe([re EXCEPT !.rep = rep - d], o) /\ cons' = Receive(cons, o, "batch")
          BY <1>1, <3>2, <3>3, <4>1 DEF TakeAct
        <4>3. re' = [re EXCEPT !.rep = 0, !.pp = pp + (b - pp)]
          <5>1. Observe([re EXCEPT !.rep = rep - d], o)
                  = [[re EXCEPT !.rep = rep - d] EXCEPT !.pp = @ + (o.b - o.a)]
            BY <4>1 DEF Observe, Terminal
          <5>2. [re EXCEPT !.rep = rep - d].pp = pp
            BY <1>1 DEF ReRec
          <5>3. rep - d = 0 /\ o.b - o.a = b - pp
            BY <1>2, <4>1
          <5> QED
            BY <4>2, <5>1, <5>2, <5>3
        <4>4. cons'.scores = cons.scores \o [i \in 1..(b - pp) |-> pp + i - 1]
              /\ cons'.toks = cons.toks /\ cons'.nsched = cons.nsched /\ cons'.term = cons.term
              /\ cons'.asked = cons.asked
          BY <1>1, <4>1, <4>2 DEF Receive, Terminal, ConsRec
        <4> QED
          BY <1>1, <1>2, <1>5, <3>3, <4>1, <4>3, <4>4 DEF ReRec
      <3>4. CASE ~(a + d < b)
        <4>1. d = b - a
          BY <1>2, <3>1, <3>4
        <4>2. re' = [re EXCEPT !.rep = rep - d] /\ cons' \in {[cons EXCEPT !.phase = "poll"], cons}
          BY <1>1, <3>2, <3>4 DEF TakeAct
        <4> QED
          BY <1>1, <3>1, <4>1, <4>2 DEF ReRec, ConsRec
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <1>2, <2>1, <2>2
  <1>9. OrderInv'
    BY <1>1, <1>6, <1>7, <1>8 DEF FullInv, OrderInv
  <1>10. TokInv'
    BY <1>1, <1>7, <1>8 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
  <1>11. ScoreInv'
    <2>1. re'.rep <= re'.pp /\ re'.pp <= PromptLen
      BY <1>2, <1>3, <1>4, <1>8
    <2>2. cons'.scores = [i \in 1..re'.pp |-> i - 1]
      <3>1. CASE pp < b /\ re'.pp = b
                 /\ cons'.scores = cons.scores \o [i \in 1..(b - pp) |-> pp + i - 1]
        BY <1>2, <1>3, <3>1, ScoresConcat
      <3>2. CASE b - a <= rep /\ re'.pp = pp /\ re'.rep = rep - (b - a)
                 /\ cons'.scores = cons.scores
        BY <1>3, <3>2
      <3> QED
        BY <1>8, <3>1, <3>2
    <2>3. \A i \in 1..(k + 1) : J[i].k = "Scores" => J[i].b + re'.rep <= re'.pp
      <3> SUFFICES ASSUME NEW i \in 1..(k + 1), J[i].k = "Scores"
                   PROVE  J[i].b + re'.rep <= re'.pp
        OBVIOUS
      <3>1. CASE i = k + 1
        BY <1>1, <1>2, <1>5, <1>8, <3>1
      <3>2. CASE i \in 1..k
        <4>1. J[i].b <= a /\ J[i].b + rep <= pp
          <5>1. i < k + 1 /\ i \in 1..Len(J) /\ k + 1 \in 1..Len(J) /\ J[k + 1].k = "Scores"
            BY <1>1, <3>2
          <5> QED
            BY <1>1, <1>3, <1>4, <3>2, <5>1
        <4>2. J[i].b \in Nat /\ i \in 1..Len(J)
          BY <1>1, <1>2, <3>2
        <4>3. CASE pp < b /\ re'.pp = b /\ re'.rep = 0
          BY <1>2, <4>1, <4>2, <4>3
        <4>4. CASE b - a <= rep /\ re'.pp = pp /\ re'.rep = rep - (b - a)
          BY <1>2, <4>1, <4>2, <4>4
        <4> QED
          BY <1>8, <4>3, <4>4
      <3> QED
        BY <1>1, <3>1, <3>2
    <2>4. \A i \in (k + 2)..Len(J) : J[i].k = "Scores" => J[i].a + re'.rep >= re'.pp
      <3> SUFFICES ASSUME NEW i \in (k + 2)..Len(J), J[i].k = "Scores"
                   PROVE  J[i].a + re'.rep >= re'.pp
        OBVIOUS
      <3>1. b <= J[i].a
        BY <1>1, <1>4
      <3> QED
        BY <1>1, <1>2, <1>5, <1>8, <3>1
    <2>5. L.score => re'.pp <= L.pos + re'.rep
      BY <1>2, <1>4, <1>5, <1>8
    <2>6. cons.asked /\ n > 0 => re'.pp = PromptLen
      BY <1>2, <1>3, <1>4, <1>8
    <2> QED
      BY <1>1, <1>8, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF FullInv, ScoreInv
  <1>12. CommitInv'
    BY <1>1, <1>8 DEF FullInv, CommitInv
  <1> QED
    BY <1>1, <1>9, <1>10, <1>11, <1>12 DEF FullInv

LEMMA TakeFull ==
  ASSUME FullInv, TakeAct
  PROVE  FullInv'
  <1>1. WFEv(NextEv)
    BY TakeCommon
  <1> QED
    BY <1>1, TakeMig, TakeCommit, TakeSched, TakeTok, TakeFin, TakeScores DEF WFEv

LEMMA PollTakeFull ==
  ASSUME FullInv, PollTake
  PROVE  FullInv'
  BY TakeFull DEF PollTake, TakeAct

LEMMA BatchFull ==
  ASSUME FullInv, Batch
  PROVE  FullInv'
  <1>1. CASE re.pending # NONE \/ ~Avail \/ NextEv.u # st.lastU
    <2>1. IndInv'
      BY BatchStep DEF FullInv
    <2>2. /\ cons' = [cons EXCEPT !.phase = "fmt"]
          /\ UNCHANGED <<lives, committed, st, re, mig, adopted>>
      BY <1>1 DEF Batch
    <2>3. cons \in ConsRec
      BY DEF FullInv, IndInv, TypeInv
    <2>4. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
          /\ cons'.term = cons.term /\ cons'.asked = cons.asked
      BY <2>2, <2>3 DEF ConsRec
    <2>5. JournalInv' /\ Jn' = Jn
      BY <2>2 DEF FullInv, JournalInv, Journal, CommitLife, Jn
    <2>6. OrderInv' /\ TokInv' /\ ScoreInv' /\ CommitInv'
      BY <2>2, <2>4, <2>5 DEF FullInv, OrderInv, TokInv, ScoreInv, CommitInv, E1_TokensExact,
         E1_FinishedWhole
    <2> QED
      BY <2>1, <2>5, <2>6 DEF FullInv
  <1>2. CASE ~(re.pending # NONE \/ ~Avail \/ NextEv.u # st.lastU)
    <2>1. TakeAct
      BY <1>2 DEF Batch, TakeAct
    <2> QED
      BY <2>1, TakeFull
  <1> QED
    BY <1>1, <1>2
=============================================================================
