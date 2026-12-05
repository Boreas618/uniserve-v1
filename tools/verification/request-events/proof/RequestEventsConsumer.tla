----------------------- MODULE RequestEventsConsumer -------------------------
(***************************************************************************)
(* The consumer's actions other than taking an event, and the environment *)
(* (keep-alive expiry, cancellation, exec), keep `FullInv`. They cancel   *)
(* lives without changing what a journal holds (`SameLives`), start a     *)
(* migration, submit or accept a continuation, fail the request, or hand  *)
(* it over to the next image.                                              *)
(***************************************************************************)
EXTENDS RequestEventsEngines

USE Assumptions DEF Design, Sizes, NONE

(***************************************************************************)
(* Lives a step only cancels keep every field the journal invariants read. *)
(***************************************************************************)

FieldsEq(L, M) ==
    /\ L.journal = M.journal /\ L.gen0 = M.gen0 /\ L.score = M.score /\ L.pos = M.pos
    /\ L.made = M.made /\ L.declared = M.declared /\ L.adm = M.adm

SameLives(L2) ==
    /\ L2 \in Seq(LifeRec) /\ Len(L2) = Len(lives)
    /\ \A j \in 1..Len(lives) : FieldsEq(L2[j], lives[j])

LEMMA JournalFields ==
  ASSUME NEW L, NEW M, NEW c, FieldsEq(L, M)
  PROVE  JournalC(L, c) <=> JournalC(M, c)
  BY DEF FieldsEq, JournalC, OrderLife, TokLife, ScoreLife, CommitLifeC

LEMMA SameRefl ==
  ASSUME lives \in Seq(LifeRec)
  PROVE  SameLives(lives)
  BY DEF SameLives, FieldsEq

LEMMA CancelKeeps ==
  ASSUME NEW L2 \in Seq(LifeRec), NEW k \in 1..Len(L2)
  PROVE  /\ [L2 EXCEPT ![k].status = "cancelled"] \in Seq(LifeRec)
         /\ Len([L2 EXCEPT ![k].status = "cancelled"]) = Len(L2)
         /\ \A j \in 1..Len(L2) : FieldsEq([L2 EXCEPT ![k].status = "cancelled"][j], L2[j])
  <1>1. L2[k] \in LifeRec
    BY ElementOfSeq
  <1> DEFINE n == [L2[k] EXCEPT !.status = "cancelled"]
  <1>2. n \in LifeRec /\ FieldsEq(n, L2[k])
    BY <1>1 DEF LifeRec, Statuses, FieldsEq
  <1>3. [L2 EXCEPT ![k].status = "cancelled"] = [L2 EXCEPT ![k] = n]
    OBVIOUS
  <1>4. /\ [L2 EXCEPT ![k] = n] \in Seq(LifeRec)
        /\ Len([L2 EXCEPT ![k] = n]) = Len(L2)
        /\ \A j \in 1..Len(L2) : [L2 EXCEPT ![k] = n][j] = IF j = k THEN n ELSE L2[j]
    BY <1>2, ExceptSeq
  <1> QED
    BY <1>2, <1>3, <1>4 DEF FieldsEq

\* `AbandonLives` only cancels.
LEMMA AbandonKeeps ==
  ASSUME IndInv
  PROVE  SameLives(AbandonLives)
  <1>1. lives \in Seq(LifeRec) /\ Len(lives) >= 1
    BY DomainLives DEF IndInv, TypeInv
  <1>2. mig.stage = "accept" => mig.life \in 1..Len(lives)
    BY <1>1 DEF IndInv, LifeInv, Last
  <1>3. CASE mig.stage = "accept" /\ lives[mig.life].status = "running"
    <2>1. AbandonLives = [lives EXCEPT ![mig.life].status = "cancelled"]
      BY <1>3 DEF AbandonLives
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1, CancelKeeps DEF SameLives
  <1>4. CASE ~(mig.stage = "accept" /\ lives[mig.life].status = "running")
    BY <1>1, <1>4, SameRefl DEF AbandonLives
  <1> QED
    BY <1>3, <1>4

\* A life of `L1` (which only cancels `lives`) cancelled again.
LEMMA SameCancelAgain ==
  ASSUME NEW L1, SameLives(L1), NEW k \in 1..Len(L1)
  PROVE  SameLives([L1 EXCEPT ![k].status = "cancelled"])
  <1>1. L1 \in Seq(LifeRec)
    BY DEF SameLives
  <1>2. /\ [L1 EXCEPT ![k].status = "cancelled"] \in Seq(LifeRec)
        /\ Len([L1 EXCEPT ![k].status = "cancelled"]) = Len(L1)
        /\ \A j \in 1..Len(L1) : FieldsEq([L1 EXCEPT ![k].status = "cancelled"][j], L1[j])
    BY <1>1, CancelKeeps
  <1> QED
    BY <1>2 DEF SameLives, FieldsEq

LEMMA SameJournalInv ==
  ASSUME FullInv, SameLives(lives'), committed' = committed
  PROVE  JournalInv'
  <1>1. \A j \in 1..Len(lives) : JournalC(lives'[j], committed')
    <2> SUFFICES ASSUME NEW j \in 1..Len(lives) PROVE JournalC(lives'[j], committed')
      OBVIOUS
    <2>1. JournalC(lives[j], committed)
      BY JournalNow DEF FullInv
    <2>2. FieldsEq(lives'[j], lives[j])
      BY DEF SameLives
    <2> QED
      BY <2>1, <2>2, JournalFields
  <1> QED
    BY <1>1, JournalPrimed DEF SameLives

\* The stream's journal, for a stream on the same life over lives that only cancel.
LEMMA SameJn ==
  ASSUME IndInv, SameLives(lives'), st'.life = st.life
  PROVE  /\ Jn' = Jn
         /\ st.life # 0 => FieldsEq(lives'[st.life], lives[st.life])
  <1>1. st.life \in 0..Len(lives)
    BY DEF IndInv, TypeInv
  <1> QED
    BY <1>1 DEF Jn, SameLives, FieldsEq

(***************************************************************************)
(* Steps that change only the consumer's phase.                            *)
(***************************************************************************)

LEMMA PhaseFull ==
  ASSUME FullInv, IndInv',
         cons'.toks = cons.toks, cons'.scores = cons.scores, cons'.nsched = cons.nsched,
         cons'.term = cons.term, cons'.asked = cons.asked,
         UNCHANGED <<lives, committed, st, re, mig, adopted>>
  PROVE  FullInv'
  <1>1. JournalInv'
    BY DEF FullInv, JournalInv, Journal, CommitLife
  <1>2. Jn' = Jn
    BY DEF Jn
  <1>3. OrderInv'
    BY <1>2 DEF FullInv, OrderInv
  <1>4. TokInv'
    BY <1>2 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
  <1>5. ScoreInv'
    BY <1>2 DEF FullInv, ScoreInv
  <1>6. CommitInv'
    BY DEF FullInv, CommitInv
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF FullInv

LEMMA PollWaitFull ==
  ASSUME FullInv, PollWait
  PROVE  FullInv'
  <1>1. IndInv'
    BY PollWaitStep DEF FullInv
  <1>2. cons \in ConsRec
    BY DEF FullInv, IndInv, TypeInv
  <1>3. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = cons.term /\ cons'.asked = cons.asked
        /\ UNCHANGED <<lives, committed, st, re, mig, adopted>>
    BY <1>2 DEF PollWait, ConsRec
  <1> QED
    BY <1>1, <1>3, PhaseFull

LEMMA FmtFull ==
  ASSUME FullInv, Fmt
  PROVE  FullInv'
  <1>1. IndInv'
    BY FmtStep DEF FullInv
  <1>2. cons \in ConsRec
    BY DEF FullInv, IndInv, TypeInv
  <1>3. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = cons.term /\ cons'.asked = cons.asked
        /\ UNCHANGED <<lives, committed, st, re, mig, adopted>>
    BY <1>2 DEF Fmt, ConsRec
  <1> QED
    BY <1>1, <1>3, PhaseFull

\* The stream's channel never closes with nothing for the consumer: a stream that took its life's
\* terminal event has a migration pending, and so has a request with no stream.
LEMMA NoPollEnded ==
  ASSUME FullInv
  PROVE  ~PollEnded
  <1> SUFFICES ASSUME PollEnded PROVE FALSE
    OBVIOUS
  <1>1. Live /\ re.pending = NONE /\ Closed
    BY DEF PollEnded
  <1>2. CASE st.life = 0
    BY <1>1, <1>2 DEF FullInv, IndInv, LifeInv, Live
  <1>3. CASE st.life # 0
    <2>1. st.cur = Len(Jn) /\ Len(Jn) > 0 /\ Terminal(Jn[Len(Jn)])
      BY <1>1, <1>3 DEF Closed
    <2>2. st.cur >= 1 /\ Terminal(Jn[st.cur])
      <3>1. st.cur \in Nat
        BY DEF FullInv, IndInv, TypeInv
      <3> QED
        BY <2>1, <3>1
    <2> QED
      BY <1>1, <1>3, <2>2 DEF FullInv, OrderInv, Live
  <1> QED
    BY <1>2, <1>3

LEMMA PollEndedFull ==
  ASSUME FullInv, PollEnded
  PROVE  FullInv'
  BY NoPollEnded

(***************************************************************************)
(* A request that does not migrate ends with an Error.                     *)
(***************************************************************************)

LEMMA FailFull ==
  ASSUME FullInv, IndInv', Live,
         re' = Observe([re EXCEPT !.pending = NONE], ErrEv),
         cons' = Receive(cons, ErrEv, "done"),
         mig' = NoMig,
         UNCHANGED <<lives, committed, st, adopted>>
  PROVE  FullInv'
  <1>1. re \in ReRec /\ cons \in ConsRec
    BY DEF FullInv, IndInv, TypeInv
  <1> DEFINE r0 == [re EXCEPT !.pending = NONE]
  <1>2. re' = [r0 EXCEPT !.open = FALSE, !.hasRec = FALSE]
    BY DEF Observe, ErrEv, Ev, Terminal
  <1>3. /\ re'.toks = re.toks /\ re'.score = re.score /\ re'.num = re.num
        /\ re'.resume = re.resume /\ re'.scheduled = re.scheduled /\ re'.pp = re.pp
        /\ re'.rep = re.rep /\ ~re'.hasRec
    BY <1>1, <1>2 DEF ReRec
  <1>4. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = "Error" /\ cons'.asked = cons.asked
    BY <1>1 DEF Receive, ErrEv, Ev, Terminal, ConsRec
  <1>5. NoMig.stage = NONE
    BY DEF NoMig
  <1>6. JournalInv'
    BY DEF FullInv, JournalInv, Journal, CommitLife
  <1>7. Jn' = Jn
    BY DEF Jn
  <1>8. OrderInv'
    BY <1>3, <1>4, <1>5, <1>7 DEF FullInv, OrderInv
  <1>9. TokInv'
    BY <1>3, <1>4, <1>5, <1>7 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
  <1>10. ScoreInv'
    BY <1>3, <1>4, <1>5, <1>7 DEF FullInv, ScoreInv
  <1>11. CommitInv'
    BY <1>3, <1>5 DEF FullInv, CommitInv
  <1> QED
    BY <1>6, <1>8, <1>9, <1>10, <1>11 DEF FullInv

(***************************************************************************)
(* A migration starts, its continuation is submitted, then accepted.       *)
(***************************************************************************)

LEMMA MigStartFull ==
  ASSUME FullInv, MigStart
  PROVE  FullInv'
  <1>1. IndInv'
    BY MigStartStep DEF FullInv
  <1> DEFINE c == re.pending
             r0 == [re EXCEPT !.pending = NONE]
             refused == \/ ~re.open
                        \/ ((~re.hasRec \/ ~re.hold) /\ "MigrateWithoutRecord" \notin Hazards)
                        \/ (c \in Counted /\ re.counted >= MaxMigrations /\ "SkipBudget" \notin Hazards)
  <1>2. Live /\ UNCHANGED <<lives, committed, st, adopted>>
    BY DEF MigStart
  <1>3. CASE refused
    <2>1. Fail(r0)
      BY <1>3 DEF MigStart
    <2> QED
      BY <1>1, <1>2, <2>1, FailFull DEF Fail, ErrEv
  <1>4. CASE ~refused
    <2>1. /\ re' = re
          /\ mig' = [stage |-> "ready", cause |-> c, life |-> 0, rec |-> NoRec]
          /\ cons' = [cons EXCEPT !.phase = "mig"]
      BY <1>4 DEF MigStart, Dropping
    <2>2. re.open /\ re.hasRec /\ re.hold
      BY <1>4
    <2>3. cons \in ConsRec
      BY DEF FullInv, IndInv, TypeInv
    <2>4. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
          /\ cons'.term = cons.term /\ cons'.asked = cons.asked
      BY <2>1, <2>3 DEF ConsRec
    <2>5. mig'.stage = "ready" /\ mig'.stage # NONE /\ mig'.stage # "accept"
      BY <2>1
    <2>6. adopted = 0
      BY <2>2 DEF FullInv, OrderInv
    <2>7. JournalInv'
      BY <1>2 DEF FullInv, JournalInv, Journal, CommitLife
    <2>8. Jn' = Jn
      BY <1>2 DEF Jn
    <2>9. OrderInv'
      BY <1>2, <2>1, <2>4, <2>6, <2>8 DEF FullInv, OrderInv
    <2>10. TokInv'
      BY <1>2, <2>1, <2>2, <2>4, <2>5, <2>8 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
    <2>11. ScoreInv'
      BY <1>2, <2>1, <2>4, <2>5, <2>8 DEF FullInv, ScoreInv
    <2>12. CommitInv'
      BY <1>2, <2>1, <2>5 DEF FullInv, CommitInv
    <2> QED
      BY <1>1, <2>7, <2>9, <2>10, <2>11, <2>12 DEF FullInv
  <1> QED
    BY <1>3, <1>4

\* The life a submitted continuation starts as holds its journal invariant.
LEMMA NewLifeJournal ==
  ASSUME NEW g \in Nat, g <= MaxGen, NEW s \in BOOLEAN, NEW t \in BOOLEAN, NEW r \in Nat,
         NEW c \in Nat, r <= c
  PROVE  JournalC(NewLife(g, s, t, r), c)
  <1> DEFINE N == NewLife(g, s, t, r)
             cached == IF s /\ g = 0 THEN 0 ELSE Min2(r, PromptLen - 1)
  <1>1. /\ N \in LifeRec /\ N.journal = <<>>
    BY NewLifeType
  <1>2. /\ N.gen0 = g /\ N.made = 0 /\ ~N.adm /\ N.declared = r
        /\ N.score = (s /\ g = 0)
        /\ N.pos = IF g > 0 THEN PromptLen ELSE cached
    BY DEF NewLife
  <1>3. cached \in Nat /\ cached <= PromptLen - 1
    BY DEF Min2
  <1>4. Len(N.journal) = 0
    BY <1>1
  <1>5. OrderLife(N)
    BY <1>2, <1>4 DEF OrderLife
  <1>6. TokLife(N)
    BY <1>2, <1>3, <1>4 DEF TokLife
  <1>7. ScoreLife(N)
    <2>1. N.score => N.pos = 0
      BY <1>2
    <2> QED
      BY <1>4, <2>1 DEF ScoreLife
  <1>8. CommitLifeC(N, c)
    BY <1>2, <1>4 DEF CommitLifeC
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8 DEF JournalC

LEMMA MigReadyFull ==
  ASSUME FullInv, MigReady
  PROVE  FullInv'
  <1>1. IndInv'
    BY MigReadyStep DEF FullInv
  <1>2. /\ Live /\ cons.phase = "mig" /\ mig.stage = "ready"
        /\ UNCHANGED <<committed, st, adopted>>
    BY DEF MigReady
  <1>3. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ st.life \in 0..Len(lives)
    BY ConsumerStart DEF FullInv
  <1>4. re.hasRec /\ re.toks = cons.toks /\ Len(cons.toks) <= MaxGen /\ adopted = 0
    BY <1>2 DEF FullInv, TokInv, OrderInv
  <1>5. CASE RouteFails /\ Fail([re EXCEPT !.pending = NONE]) /\ UNCHANGED <<lives, spent>>
    BY <1>1, <1>2, <1>5, FailFull DEF Fail, ErrEv
  <1>6. CASE ~(RouteFails /\ Fail([re EXCEPT !.pending = NONE]) /\ UNCHANGED <<lives, spent>>)
    <2> DEFINE c == mig.cause
               r1 == [re EXCEPT !.score = IF Len(re.toks) > 0 THEN FALSE ELSE @,
                                !.transfer = IF c = "Handoff" THEN FALSE ELSE @,
                                !.resume = Max2(@, re.num)]
               routed == IF c = "Loss" /\ Len(re.toks) = 0 /\ "Handoff" \in Causes
                         THEN BOOLEAN
                         ELSE IF c \in {"Loss", "Handoff"} THEN {FALSE} ELSE {r1.transfer}
    <2>1. PICK tr \in routed :
            LET r2 == [r1 EXCEPT !.transfer = tr]
                gen0 == IF "ForgetTokens" \in Hazards THEN 0 ELSE Len(r2.toks)
            IN /\ lives' = Append(lives, NewLife(gen0, r2.score, r2.transfer, r2.resume))
               /\ mig' = [mig EXCEPT !.stage = "accept", !.life = Len(lives) + 1,
                                     !.rec = [score |-> r2.score, transfer |-> r2.transfer,
                                              resume |-> r2.resume]]
               /\ UNCHANGED <<re, cons, spent>>
      BY <1>6 DEF MigReady
    <2> DEFINE sc == IF Len(re.toks) > 0 THEN FALSE ELSE re.score
               rs == Max2(re.resume, re.num)
               g == Len(re.toks)
               N == NewLife(g, sc, tr, rs)
    <2>2. tr \in BOOLEAN /\ sc \in BOOLEAN /\ g \in Nat /\ rs \in Nat
      BY <1>3, LenProperties DEF ReRec, Max2
    <2>3. /\ lives' = Append(lives, N)
          /\ mig' = [mig EXCEPT !.stage = "accept", !.life = Len(lives) + 1,
                                !.rec = [score |-> sc, transfer |-> tr, resume |-> rs]]
          /\ UNCHANGED <<re, cons, spent>>
      BY <1>3, <2>1 DEF ReRec
    <2>4. N \in LifeRec /\ N.gen0 = g /\ N.score = (sc /\ g = 0)
      BY <2>2, NewLifeType DEF NewLife
    <2>5. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives) + 1
          /\ \A j \in 1..Len(lives) : lives'[j] = lives[j]
          /\ lives'[Len(lives) + 1] = N
      BY <1>3, <2>3, <2>4, AppendProperties
    <2>6. /\ mig'.stage = "accept" /\ mig'.life = Len(lives) + 1
          /\ mig'.rec.score = sc /\ mig'.rec.resume = rs
      BY <1>3, <2>3 DEF MigRec
    <2>7. committed \in Nat /\ rs <= committed
      BY DEF FullInv, CommitInv, Max2
    <2>8. JournalInv'
      <3>1. \A j \in 1..Len(lives') : JournalC(lives'[j], committed')
        <4> SUFFICES ASSUME NEW j \in 1..Len(lives') PROVE JournalC(lives'[j], committed')
          OBVIOUS
        <4>1. CASE j \in 1..Len(lives)
          BY <1>2, <2>5, <4>1, JournalNow DEF FullInv
        <4>2. CASE j = Len(lives) + 1
          <5>1. g <= MaxGen
            BY <1>4
          <5> QED
            BY <1>2, <2>2, <2>5, <2>7, <4>2, <5>1, NewLifeJournal
        <4>3. Len(lives) \in Nat
          BY DomainLives DEF FullInv
        <4> QED
          BY <2>5, <4>1, <4>2, <4>3
      <3> QED
        BY <3>1, JournalPrimed
    <2>9. Jn' = Jn /\ (st.life # 0 => lives'[st.life] = lives[st.life])
      BY <1>2, <1>3, <2>5 DEF Jn
    <2>10. OrderInv'
      BY <1>2, <1>4, <2>3, <2>5, <2>9 DEF FullInv, OrderInv
    <2>11. TokInv'
      <3>1. lives'[mig'.life].gen0 = Len(cons.toks)
        BY <1>4, <2>4, <2>5, <2>6
      <3>2. mig'.stage # NONE => re.hasRec /\ re.hold /\ re.open
        BY <1>2 DEF FullInv, TokInv
      <3> QED
        BY <1>2, <2>3, <2>6, <2>9, <3>1, <3>2 DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
    <2>12. ScoreInv'
      <3>1. Len(cons.toks) = 0 => /\ mig'.rec.score = cons.asked
                                 /\ (cons.asked => lives'[mig'.life].score)
        <4> SUFFICES ASSUME Len(cons.toks) = 0
                     PROVE  /\ mig'.rec.score = cons.asked
                            /\ (cons.asked => lives'[mig'.life].score)
          OBVIOUS
        <4>1. g = 0 /\ sc = re.score /\ re.score = cons.asked
          BY <1>4 DEF FullInv, ScoreInv
        <4> QED
          BY <2>4, <2>5, <2>6, <4>1
      <3> QED
        BY <1>2, <2>3, <2>6, <2>9, <3>1 DEF FullInv, ScoreInv
    <2>13. CommitInv'
      BY <1>2, <2>3, <2>6 DEF FullInv, CommitInv
    <2> QED
      BY <1>1, <2>8, <2>10, <2>11, <2>12, <2>13 DEF FullInv
  <1> QED
    BY <1>5, <1>6 DEF MigReady

LEMMA MigAcceptFull ==
  ASSUME FullInv, MigAccept
  PROVE  FullInv'
  <1>1. IndInv'
    BY MigAcceptStep DEF FullInv
  <1> DEFINE counted == mig.cause \in Counted
  <1>2. /\ Live /\ cons.phase = "mig" /\ mig.stage = "accept"
        /\ re' = [re EXCEPT !.score = mig.rec.score, !.transfer = mig.rec.transfer,
                            !.resume = mig.rec.resume, !.pending = NONE,
                            !.counted = IF counted THEN @ + 1 ELSE @,
                            !.rep = re.pp, !.resumed = TRUE]
        /\ st' = [life |-> mig.life, cur |-> 0, open |-> TRUE, filed |-> TRUE, lastU |-> 0]
        /\ mig' = NoMig
        /\ cons' = [cons EXCEPT !.phase = "top"]
        /\ lives' = IF st.life # 0 /\ st.open /\ Running(st.life)
                    THEN [lives EXCEPT ![st.life].status = "cancelled"]
                    ELSE lives
        /\ UNCHANGED <<committed, adopted>>
    BY DEF MigAccept, Dropping
  <1>3. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ st.life \in 0..Len(lives)
    BY ConsumerStart DEF FullInv
  <1>4. mig.life = Last /\ mig.life \in 1..Len(lives)
    BY <1>2, <1>3 DEF FullInv, IndInv, LifeInv, Last
  <1>5. SameLives(lives')
    <2>1. CASE st.life # 0 /\ st.open /\ Running(st.life)
      BY <1>2, <1>3, <2>1, CancelKeeps DEF SameLives
    <2>2. CASE ~(st.life # 0 /\ st.open /\ Running(st.life))
      BY <1>2, <1>3, <2>2, SameRefl
    <2> QED
      BY <2>1, <2>2
  <1>6. FieldsEq(lives'[mig.life], lives[mig.life])
    BY <1>4, <1>5 DEF SameLives
  <1> DEFINE L == lives[mig.life]
  <1>7. Jn' = L.journal /\ L \in LifeRec /\ JournalC(L, committed)
    <2>1. Jn' = lives'[mig.life].journal
      BY <1>2, <1>4 DEF Jn
    <2> QED
      BY <1>3, <1>4, <1>6, <2>1, ElementOfSeq, JournalNow DEF FieldsEq, FullInv
  <1>8. /\ re.hasRec /\ re.toks = cons.toks /\ L.gen0 = Len(cons.toks)
        /\ adopted = 0
        /\ (Len(cons.toks) = 0 => mig.rec.score = cons.asked /\ (cons.asked => L.score))
        /\ mig.rec.resume = Max2(re.resume, re.num)
    BY <1>2 DEF FullInv, TokInv, ScoreInv, CommitInv, OrderInv
  <1>9. /\ re'.toks = re.toks /\ re'.hasRec = re.hasRec /\ re'.num = re.num
        /\ re'.scheduled = re.scheduled /\ re'.pp = re.pp /\ re'.rep = re.pp
        /\ re'.score = mig.rec.score /\ re'.resume = mig.rec.resume
        /\ re'.pending = NONE
    BY <1>2, <1>3 DEF ReRec
  <1>10. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
         /\ cons'.term = cons.term /\ cons'.asked = cons.asked
    BY <1>2, <1>3 DEF ConsRec
  <1>11. NoMig.stage = NONE
    BY DEF NoMig
  <1>12. JournalInv'
    BY <1>2, <1>5, SameJournalInv
  <1>13. /\ st'.life = mig.life /\ st'.life # 0 /\ st'.cur = 0
    BY <1>2, <1>4
  <1>14. OrderInv'
    <2>1. lives'[mig.life].adm = L.adm
      BY <1>6 DEF FieldsEq
    <2>2. Len(lives') = Len(lives)
      BY <1>5 DEF SameLives
    <2> QED
      BY <1>2, <1>8, <1>9, <1>10, <1>11, <1>13, <2>2 DEF FullInv, OrderInv
  <1>15. TokInv'
    <2>1. L.gen0 \in Nat /\ L.made \in Nat /\ Len(cons.toks) \in Nat
      BY <1>3, <1>7, LenProperties DEF LifeRec, ConsRec
    <2>2. \A i \in 1..Len(L.journal) : L.journal[i].k = "Tok" => L.journal[i].a > L.gen0
      BY <1>7 DEF JournalC, TokLife
    <2>3. lives'[st'.life].gen0 = L.gen0 /\ lives'[st'.life].made = L.made
      BY <1>6, <1>13 DEF FieldsEq
    <2> QED
      BY <1>2, <1>7, <1>8, <1>9, <1>10, <1>11, <1>13, <2>1, <2>2, <2>3
         DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
  <1>16. ScoreInv'
    <2>1. re.pp \in Nat /\ L.pos \in Nat
      BY <1>3, <1>7 DEF ReRec, LifeRec
    <2>2. \A i \in 1..Len(L.journal) : L.journal[i].a \in Nat
      BY <1>7, ElementOfSeq DEF LifeRec, EvRec
    <2>3. lives'[st'.life].score = L.score /\ lives'[st'.life].pos = L.pos
      BY <1>6, <1>13 DEF FieldsEq
    <2>4. re.rep <= re.pp /\ re.pp <= PromptLen /\ cons.scores = [i \in 1..re.pp |-> i - 1]
          /\ (cons.asked /\ Len(cons.toks) > 0 => re.pp = PromptLen)
      BY DEF FullInv, ScoreInv
    <2>5. re'.rep <= re'.pp /\ re'.pp <= PromptLen /\ cons'.scores = [i \in 1..re'.pp |-> i - 1]
      BY <1>9, <1>10, <2>1, <2>4
    <2>6. st'.life # 0 =>
             /\ \A i \in 1..st'.cur : Jn'[i].k = "Scores" => Jn'[i].b + re'.rep <= re'.pp
             /\ \A i \in (st'.cur + 1)..Len(Jn') :
                   Jn'[i].k = "Scores" => Jn'[i].a + re'.rep >= re'.pp
             /\ lives'[st'.life].score => re'.pp <= lives'[st'.life].pos + re'.rep
      BY <1>7, <1>9, <1>13, <2>1, <2>2, <2>3
    <2>7. /\ (cons'.asked /\ Len(cons'.toks) > 0 => re'.pp = PromptLen)
          /\ (cons'.asked /\ Len(cons'.toks) = 0 /\ st'.life # 0 => lives'[st'.life].score)
          /\ (Len(cons'.toks) = 0 => re'.score = cons'.asked)
      BY <1>8, <1>9, <1>10, <1>13, <2>3, <2>4
    <2>8. mig'.stage # "accept"
      BY <1>2, <1>11
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8 DEF ScoreInv
  <1>17. CommitInv'
    <2>1. committed \in Nat /\ re.num <= committed /\ re.resume <= committed
      BY DEF FullInv, CommitInv
    <2> QED
      BY <1>2, <1>8, <1>9, <1>11, <2>1 DEF CommitInv, Max2
  <1> QED
    BY <1>1, <1>12, <1>14, <1>15, <1>16, <1>17 DEF FullInv

(***************************************************************************)
(* The environment: a keep-alive expiry, a cancellation, an exec.          *)
(***************************************************************************)

\* A step that cancels lives at most, keeps the stream at its events or drops it, keeps what the
\* consumer received and the request's positions, and ends no migration it does not drop.
LEMMA FrameFull ==
  ASSUME FullInv, IndInv', SameLives(lives'), committed' = committed,
         st'.life = 0 \/ (st'.life = st.life /\ st'.cur = st.cur),
         cons'.toks = cons.toks, cons'.scores = cons.scores, cons'.nsched = cons.nsched,
         cons'.asked = cons.asked, cons'.term # "Ended",
         cons'.term = NONE => cons.term = NONE /\ re'.pending = re.pending,
         cons'.term = "Finished" => cons.term = "Finished",
         re'.pp = re.pp, re'.rep = re.rep, re'.score = re.score, re'.scheduled = re.scheduled,
         re'.hasRec => re.hasRec /\ re'.toks = re.toks,
         re'.num \in Nat, re'.resume \in Nat, re'.num <= committed, re'.resume <= committed,
         mig'.stage = NONE,
         adopted' # 0 => ~re'.hasRec /\ Len(lives) = adopted'
  PROVE  FullInv'
  <1>1. JournalInv'
    BY SameJournalInv
  <1>2. Len(lives') = Len(lives)
    BY DEF SameLives
  <1>3. st'.life # 0 =>
           /\ st'.life = st.life /\ st'.cur = st.cur /\ st.life # 0 /\ Jn' = Jn
           /\ FieldsEq(lives'[st.life], lives[st.life])
    <2> SUFFICES ASSUME st'.life # 0
                 PROVE  /\ st'.life = st.life /\ st'.cur = st.cur /\ st.life # 0 /\ Jn' = Jn
                        /\ FieldsEq(lives'[st.life], lives[st.life])
      OBVIOUS
    <2>1. st'.life = st.life /\ st'.cur = st.cur
      OBVIOUS
    <2> QED
      BY <2>1, SameJn DEF FullInv
  <1>4. OrderInv'
    <2>1. st'.life # 0 /\ st'.cur >= 1 /\ cons'.term = NONE /\ Terminal(Jn'[st'.cur])
             => re'.pending # NONE
      BY <1>3 DEF FullInv, OrderInv
    <2>2. st'.life # 0 /\ st'.cur >= 1 /\ lives'[st'.life].adm => re'.scheduled
      BY <1>3 DEF FullInv, OrderInv, FieldsEq
    <2>3. /\ (re'.scheduled => cons'.nsched > 0)
          /\ (Len(cons'.toks) > 0 => cons'.nsched > 0)
      BY DEF FullInv, OrderInv
    <2>4. adopted' # 0 => ~re'.hasRec /\ Len(lives') = adopted' /\ mig'.stage = NONE
      BY <1>2
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF OrderInv
  <1>5. TokInv'
    <2>1. E1_TokensExact' /\ Len(cons'.toks) <= MaxGen /\ E1_FinishedWhole'
      BY DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
    <2>2. re'.hasRec => re'.toks = cons'.toks
      BY DEF FullInv, TokInv
    <2>3. st'.life # 0 =>
             /\ lives'[st'.life].gen0 <= Len(cons'.toks)
             /\ Len(cons'.toks) <= lives'[st'.life].gen0 + lives'[st'.life].made
             /\ \A i \in 1..st'.cur : Jn'[i].k = "Tok" => Jn'[i].a <= Len(cons'.toks)
             /\ \A i \in (st'.cur + 1)..Len(Jn') : Jn'[i].k = "Tok" => Jn'[i].a > Len(cons'.toks)
      BY <1>3 DEF FullInv, TokInv, FieldsEq
    <2> QED
      BY <2>1, <2>2, <2>3 DEF TokInv
  <1>6. ScoreInv'
    <2>1. re'.rep <= re'.pp /\ re'.pp <= PromptLen /\ cons'.scores = [i \in 1..re'.pp |-> i - 1]
      BY DEF FullInv, ScoreInv
    <2>2. st'.life # 0 =>
             /\ \A i \in 1..st'.cur : Jn'[i].k = "Scores" => Jn'[i].b + re'.rep <= re'.pp
             /\ \A i \in (st'.cur + 1)..Len(Jn') :
                   Jn'[i].k = "Scores" => Jn'[i].a + re'.rep >= re'.pp
             /\ lives'[st'.life].score => re'.pp <= lives'[st'.life].pos + re'.rep
      BY <1>3 DEF FullInv, ScoreInv, FieldsEq
    <2>3. /\ (cons'.asked /\ Len(cons'.toks) > 0 => re'.pp = PromptLen)
          /\ (cons'.asked /\ Len(cons'.toks) = 0 /\ st'.life # 0 => lives'[st'.life].score)
          /\ (Len(cons'.toks) = 0 => re'.score = cons'.asked)
      BY <1>3 DEF FullInv, ScoreInv, FieldsEq
    <2> QED
      BY <2>1, <2>2, <2>3 DEF ScoreInv
  <1>7. CommitInv'
    BY DEF FullInv, CommitInv
  <1> QED
    BY <1>1, <1>4, <1>5, <1>6, <1>7 DEF FullInv

LEMMA IdleFull ==
  ASSUME FullInv, Idle
  PROVE  FullInv'
  <1>1. IndInv'
    BY IdleStep DEF FullInv
  <1>2. /\ lives' = AbandonLives /\ mig' = NoMig /\ cons' = [cons EXCEPT !.phase = "top"]
        /\ UNCHANGED <<committed, st, re, adopted>> /\ Live
    BY DEF Idle
  <1>3. SameLives(lives')
    BY <1>2, AbandonKeeps DEF FullInv
  <1>4. cons \in ConsRec /\ re \in ReRec
    BY DEF FullInv, IndInv, TypeInv
  <1>5. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = cons.term /\ cons'.asked = cons.asked
    BY <1>2, <1>4 DEF ConsRec
  <1>6. NoMig.stage = NONE
    BY DEF NoMig
  <1>7. re.num \in Nat /\ re.resume \in Nat /\ re.num <= committed /\ re.resume <= committed
    BY <1>4 DEF FullInv, CommitInv, ReRec
  <1>8. adopted # 0 => ~re.hasRec /\ Len(lives) = adopted
    BY DEF FullInv, OrderInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>5, <1>6, <1>7, <1>8, FrameFull DEF Live

LEMMA CancelFull ==
  ASSUME FullInv, Cancel
  PROVE  FullInv'
  <1>1. IndInv'
    BY CancelStep DEF FullInv
  <1> DEFINE l1 == AbandonLives
  <1>2. /\ lives' = IF st.life # 0 /\ st.open /\ l1[st.life].status = "running"
                       /\ "CancelSkipsEngine" \notin Hazards
                    THEN [l1 EXCEPT ![st.life].status = "cancelled"]
                    ELSE l1
        /\ st' = [st EXCEPT !.open = FALSE]
        /\ re' = [re EXCEPT !.open = FALSE, !.hasRec = FALSE, !.pending = NONE]
        /\ mig' = NoMig
        /\ cons' = [cons EXCEPT !.term = "Cancelled", !.phase = "done"]
        /\ UNCHANGED <<committed, adopted>>
    BY DEF Cancel
  <1>3. /\ st \in StRec /\ re \in ReRec /\ cons \in ConsRec /\ st.life \in 0..Len(lives)
    BY ConsumerStart DEF FullInv
  <1>4. SameLives(l1)
    BY AbandonKeeps DEF FullInv
  <1>5. SameLives(lives')
    <2>1. CASE st.life # 0 /\ st.open /\ l1[st.life].status = "running"
                  /\ "CancelSkipsEngine" \notin Hazards
      <3>1. st.life \in 1..Len(l1)
        BY <1>3, <1>4, <2>1 DEF SameLives
      <3> QED
        BY <1>2, <1>4, <2>1, <3>1, SameCancelAgain
    <2>2. CASE ~(st.life # 0 /\ st.open /\ l1[st.life].status = "running"
                 /\ "CancelSkipsEngine" \notin Hazards)
      BY <1>2, <1>4, <2>2
    <2> QED
      BY <2>1, <2>2
  <1>6. st'.life = st.life /\ st'.cur = st.cur
    BY <1>2, <1>3 DEF StRec
  <1>7. /\ re'.toks = re.toks /\ re'.score = re.score /\ re'.num = re.num
        /\ re'.resume = re.resume /\ re'.scheduled = re.scheduled /\ re'.pp = re.pp
        /\ re'.rep = re.rep /\ ~re'.hasRec /\ re'.pending = NONE
    BY <1>2, <1>3 DEF ReRec
  <1>8. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = "Cancelled" /\ cons'.asked = cons.asked
    BY <1>2, <1>3 DEF ConsRec
  <1>9. NoMig.stage = NONE
    BY DEF NoMig
  <1>10. re.num \in Nat /\ re.resume \in Nat /\ re.num <= committed /\ re.resume <= committed
    BY <1>3 DEF FullInv, CommitInv, ReRec
  <1>11. /\ adopted' # 0 => ~re'.hasRec /\ Len(lives) = adopted'
         /\ mig'.stage = NONE /\ committed' = committed
         /\ cons'.term # "Ended" /\ cons'.term # NONE /\ cons'.term # "Finished"
    BY <1>2, <1>7, <1>8, <1>9 DEF FullInv, OrderInv
  <1> QED
    BY <1>1, <1>5, <1>6, <1>7, <1>8, <1>10, <1>11, FrameFull

LEMMA ExecFull ==
  ASSUME FullInv, Exec
  PROVE  FullInv'
  <1>1. IndInv'
    BY ExecStep DEF FullInv
  <1> DEFINE l1 == AbandonLives
             kept == IF DropRecord THEN {re.hasRec, FALSE} ELSE {re.hasRec}
             resume == Max2(re.resume, re.num)
  <1>2. PICK withRecord \in kept :
          /\ lives' = l1
          /\ st' = IF re.pending # NONE
                   THEN [life |-> 0, cur |-> 0, open |-> TRUE, filed |-> TRUE, lastU |-> 0]
                   ELSE [life |-> st.life, cur |-> st.cur, open |-> TRUE,
                         filed |-> l1[st.life].status = "running" \/ st.cur < Len(Jn),
                         lastU |-> 0]
          /\ re' = [hasRec |-> withRecord,
                    toks |-> IF withRecord THEN re.toks ELSE <<>>,
                    score |-> re.score, transfer |-> re.transfer,
                    resume |-> IF withRecord THEN resume ELSE 0,
                    num |-> IF withRecord THEN resume ELSE 0,
                    hold |-> withRecord,
                    counted |-> re.counted,
                    pending |-> re.pending,
                    resumed |-> re.scheduled, scheduled |-> re.scheduled,
                    pp |-> re.pp, rep |-> re.rep, open |-> TRUE]
          /\ adopted' = IF ~withRecord /\ adopted = 0 THEN Len(lives) ELSE adopted
    BY DEF Exec, Dropping
  <1>3. /\ mig' = NoMig /\ cons' = [cons EXCEPT !.phase = "top"] /\ UNCHANGED committed
    BY DEF Exec
  <1>4. /\ st \in StRec /\ re \in ReRec /\ cons \in ConsRec /\ st.life \in 0..Len(lives)
    BY ConsumerStart DEF FullInv
  <1>5. SameLives(lives')
    BY <1>2, AbandonKeeps DEF FullInv
  <1>6. withRecord => re.hasRec
    BY <1>2
  <1>7. /\ cons'.toks = cons.toks /\ cons'.scores = cons.scores /\ cons'.nsched = cons.nsched
        /\ cons'.term = cons.term /\ cons'.asked = cons.asked
    BY <1>3, <1>4 DEF ConsRec
  <1>8. NoMig.stage = NONE
    BY DEF NoMig
  <1>9. st'.life = 0 \/ (st'.life = st.life /\ st'.cur = st.cur)
    BY <1>2
  <1>10. /\ re'.hasRec = withRecord /\ re'.toks = (IF withRecord THEN re.toks ELSE <<>>)
         /\ re'.score = re.score /\ re'.scheduled = re.scheduled /\ re'.pp = re.pp
         /\ re'.rep = re.rep /\ re'.pending = re.pending
         /\ re'.num = (IF withRecord THEN resume ELSE 0)
         /\ re'.resume = (IF withRecord THEN resume ELSE 0)
    BY <1>2
  <1>11. /\ re'.num \in Nat /\ re'.resume \in Nat
         /\ re'.num <= committed /\ re'.resume <= committed
    <2>1. committed \in Nat /\ re.num \in Nat /\ re.resume \in Nat
          /\ re.num <= committed /\ re.resume <= committed
      BY <1>4 DEF FullInv, CommitInv, ReRec
    <2> QED
      BY <1>10, <2>1 DEF Max2
  <1>12. adopted' # 0 => ~re'.hasRec /\ Len(lives) = adopted'
    <2>1. CASE withRecord
      <3>1. adopted = 0
        BY <1>6, <2>1 DEF FullInv, OrderInv
      <3> QED
        BY <1>2, <2>1, <3>1
    <2>2. CASE ~withRecord
      <3>1. adopted # 0 => Len(lives) = adopted
        BY DEF FullInv, OrderInv
      <3> QED
        BY <1>2, <1>10, <2>2, <3>1
    <2> QED
      BY <2>1, <2>2
  <1>13. cons.term # "Ended"
    BY DEF FullInv, OrderInv
  <1> QED
    BY <1>1, <1>3, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, FrameFull
=============================================================================
