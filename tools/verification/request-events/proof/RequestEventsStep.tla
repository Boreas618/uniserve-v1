-------------------------- MODULE RequestEventsStep ---------------------------
(***************************************************************************)
(* Inductive step of RequestEvents for every action of Next, and the      *)
(* theorem `Spec => []Safety'` for E2_NoMigratable, E2_OneTerminal, E3     *)
(* and E6.                                                                 *)
(***************************************************************************)
EXTENDS RequestEventsProof

USE Assumptions DEF Design, Sizes, NONE

(***************************************************************************)
(* Well-formed events: the events an engine writes.                        *)
(***************************************************************************)

WFEv(e) ==
    /\ e \in EvRec
    /\ e.k \in {"Sched", "Scores", "Commit", "Tok", "Mig", "Fin"}
    /\ (e.k = "Scores" => e.a < e.b)
    /\ (e.k = "Mig" => e.c \in AllCauses)

WFSeq(s) == s \in Seq(EvRec) /\ \A i \in 1..Len(s) : WFEv(s[i])
NoTerm(s) == \A i \in 1..Len(s) : ~Terminal(s[i])

LEMMA WFEmpty == WFSeq(<<>>) /\ NoTerm(<<>>)
  BY EmptySeq DEF WFSeq, NoTerm

LEMMA WFOne ==
  ASSUME NEW e, WFEv(e)
  PROVE  /\ WFSeq(<<e>>)
         /\ (~Terminal(e) => NoTerm(<<e>>))
  BY DEF WFSeq, WFEv, NoTerm

LEMMA WFConcat ==
  ASSUME NEW s, NEW t, WFSeq(s), WFSeq(t)
  PROVE  /\ WFSeq(s \o t)
         /\ Len(s \o t) = Len(s) + Len(t)
         /\ (NoTerm(s) /\ NoTerm(t) => NoTerm(s \o t))
  <1>1. s \in Seq(EvRec) /\ t \in Seq(EvRec)
    BY DEF WFSeq
  <1>2. /\ s \o t \in Seq(EvRec)
        /\ Len(s \o t) = Len(s) + Len(t)
        /\ \A i \in 1..Len(s) + Len(t) :
              (s \o t)[i] = IF i <= Len(s) THEN s[i] ELSE t[i - Len(s)]
    BY <1>1, ConcatProperties
  <1>3. Len(s) \in Nat /\ Len(t) \in Nat
    BY <1>1, LenProperties
  <1> QED
    BY <1>2, <1>3 DEF WFSeq, NoTerm

LEMMA DomainLives ==
  ASSUME IndInv
  PROVE  DOMAIN lives = 1..Len(lives) /\ Len(lives) \in Nat /\ Len(lives) >= 1
  BY LenProperties DEF IndInv, TypeInv

\* The events of the journals are well formed.
LEMMA JournalWF ==
  ASSUME IndInv, NEW l \in 1..Len(lives)
  PROVE  WFSeq(lives[l].journal) /\ lives[l] \in LifeRec
  <1>1. lives \in Seq(LifeRec)
    BY DEF IndInv, TypeInv
  <1>2. lives[l] \in LifeRec
    BY <1>1, ElementOfSeq
  <1> QED
    BY <1>2 DEF IndInv, TypeInv, WFSeq, WFEv, LifeRec

LEMMA EvType ==
  ASSUME NEW k \in EvKinds, NEW u \in Nat, NEW a \in Nat, NEW b \in Nat, NEW c \in CauseVals
  PROVE  Ev(k, u, a, b, c) \in EvRec /\ Ev(k, u, a, b, c).k = k /\ Ev(k, u, a, b, c).a = a
         /\ Ev(k, u, a, b, c).b = b /\ Ev(k, u, a, b, c).c = c
  BY DEF Ev, EvRec

(***************************************************************************)
(* The engines: a running life appends well-formed events to its journal  *)
(* and keeps running only if none of them is terminal.                     *)
(***************************************************************************)

EngineEffect(l, evs, status) ==
    /\ l \in 1..Len(lives) /\ Runs(l)
    /\ WFSeq(evs)
    /\ status \in Statuses
    /\ (status = "running" => NoTerm(evs))
    /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
    /\ \A j \in 1..Len(lives) : j # l => lives'[j] = lives[j]
    /\ lives'[l].journal = lives[l].journal \o evs
    /\ lives'[l].status = status
    /\ nextUnit' \in Nat /\ ends' \in Nat
    /\ UNCHANGED <<st, re, mig, cons, execs, idles, spent, adopted>>

LEMMA EngineEffectInv ==
  ASSUME IndInv, NEW l, NEW evs, NEW status, EngineEffect(l, evs, status)
  PROVE  IndInv'
  <1> USE DEF EngineEffect
  <1>1. WFSeq(lives[l].journal)
    BY JournalWF
  <1>2. /\ WFSeq(lives'[l].journal)
        /\ Len(lives'[l].journal) = Len(lives[l].journal) + Len(evs)
        /\ (NoTerm(lives[l].journal) /\ NoTerm(evs) => NoTerm(lives'[l].journal))
    BY <1>1, WFConcat
  <1>3. Len(evs) \in Nat
    BY LenProperties DEF WFSeq
  <1>4. cons.term = NONE
    BY DomainLives DEF IndInv, E3_NoOrphan, Runs
  <1>5. \A j \in 1..Len(lives) : WFSeq(lives'[j].journal)
    BY <1>2, JournalWF
  <1>6. TypeInv'
    <2>1. st.cur \in 0..Len(Jn')
      <3>1. CASE st.life = 0
        BY <3>1 DEF Jn, IndInv, TypeInv
      <3>2. CASE st.life = l
        <4>1. Jn = lives[l].journal /\ Jn' = lives'[l].journal
          BY <3>2 DEF Jn
        <4>2. Len(lives[l].journal) \in Nat
          BY <1>1, LenProperties DEF WFSeq
        <4>3. st.cur \in 0..Len(lives[l].journal)
          BY <4>1 DEF IndInv, TypeInv
        <4> QED
          BY <4>1, <4>2, <4>3, <1>2, <1>3
      <3>3. CASE st.life # 0 /\ st.life # l
        BY <3>3 DEF Jn, IndInv, TypeInv
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, <1>5 DEF IndInv, TypeInv, WFSeq, WFEv
  <1>7. LifeInv'
    <2>1. \A j \in 1..Len(lives) :
             lives'[j].status = "running" =>
                /\ j = Len(lives)
                /\ NoTerm(lives'[j].journal)
      <3> SUFFICES ASSUME NEW j \in 1..Len(lives), lives'[j].status = "running"
                   PROVE  j = Len(lives) /\ NoTerm(lives'[j].journal)
        OBVIOUS
      <3>1. CASE j = l
        <4>1. l = Len(lives) /\ NoTerm(lives[l].journal)
          BY DEF IndInv, LifeInv, Runs, NoTerm, Last
        <4> QED
          BY <3>1, <4>1, <1>2
      <3>2. CASE j # l
        BY <3>2 DEF IndInv, LifeInv, Runs, NoTerm, Last
      <3> QED
        BY <3>1, <3>2
    <2>2. l = Last
      BY DEF IndInv, LifeInv, Runs
    <2> QED
      BY <2>1, <2>2 DEF IndInv, LifeInv, Runs, NoTerm, Last, TypeInv
  <1> QED
    BY <1>4, <1>6, <1>7 DEF IndInv, MigInv, TermInv, E3_NoOrphan
\* The facts every engine action starts from.
LEMMA EngineStart ==
  ASSUME IndInv, NEW l \in DOMAIN lives
  PROVE  /\ l \in 1..Len(lives)
         /\ lives \in Seq(LifeRec)
         /\ lives[l] \in LifeRec
         /\ WFSeq(lives[l].journal)
         /\ nextUnit \in Nat
  BY DomainLives, JournalWF DEF IndInv, TypeInv

\* A life record changed in place keeps the sequence of lives, its length and the other lives.
LEMMA ReplaceLife ==
  ASSUME NEW l \in 1..Len(lives), lives \in Seq(LifeRec), NEW new \in LifeRec,
         lives' = [lives EXCEPT ![l] = new]
  PROVE  /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
         /\ \A j \in 1..Len(lives) : j # l => lives'[j] = lives[j]
         /\ lives'[l] = new
  BY ExceptSeq

LEMMA AdmitStep ==
  ASSUME IndInv, NEW l \in DOMAIN lives, EAdmit(l)
  PROVE  IndInv'
  <1> DEFINE e == Ev("Sched", nextUnit + 1, lives[l].cached, 0, NONE)
             new == [lives[l] EXCEPT !.journal = lives[l].journal \o <<e>>, !.adm = TRUE]
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ lives[l] \in LifeRec
        /\ WFSeq(lives[l].journal) /\ nextUnit \in Nat
    BY EngineStart
  <1>2. WFEv(e) /\ ~Terminal(e)
    <2>1. lives[l].cached \in Nat
      BY <1>1 DEF LifeRec
    <2> QED
      BY <1>1, <2>1 DEF Ev, EvRec, WFEv, EvKinds, CauseVals, Terminal
  <1>3. WFSeq(<<e>>) /\ NoTerm(<<e>>)
    BY <1>2, WFOne
  <1>4. WFSeq(lives[l].journal \o <<e>>)
    BY <1>1, <1>3, WFConcat
  <1>5. new \in LifeRec /\ new.journal = lives[l].journal \o <<e>> /\ new.status = lives[l].status
    BY <1>1, <1>4 DEF LifeRec, WFSeq
  <1>6. lives' = [lives EXCEPT ![l] = new]
    BY <1>1 DEF EAdmit
  <1>7. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
        /\ \A j \in 1..Len(lives) : j # l => lives'[j] = lives[j]
        /\ lives'[l] = new
    BY <1>1, <1>5, <1>6, ReplaceLife
  <1>8. EngineEffect(l, <<e>>, "running")
    BY <1>1, <1>3, <1>5, <1>7 DEF EAdmit, Emit, EngineEffect, Runs, Running, Statuses,
       IndInv, TypeInv
  <1> QED
    BY <1>8, EngineEffectInv

LEMMA PrefillStep ==
  ASSUME IndInv, NEW l \in DOMAIN lives, NEW n \in 1..MaxChunk, NEW endc, EPrefill(l, n, endc)
  PROVE  IndInv'
  <1> DEFINE L == lives[l]
             u == nextUnit + 1
             b == Min2(L.pos + n, PromptLen)
             t == L.gen0 + L.made + 1
             scores == IF L.score THEN <<Ev("Scores", u, L.pos, b, NONE)>> ELSE <<>>
             last == b = PromptLen
             handed == last /\ L.transfer /\ t < MaxGen
             finished == last /\ t = MaxGen
             body == IF last THEN <<Ev("Tok", u, t, 0, NONE)>> ELSE <<Ev("Commit", u, b, 0, NONE)>>
             tail == CASE finished -> <<Ev("Fin", u, 0, 0, NONE)>>
                       [] handed -> <<Ev("Mig", u, 0, 0, "Handoff")>>
                       [] endc = "Drain" -> <<Ev("Mig", u, 0, 0, "Drain")>>
                       [] OTHER -> <<>>
             status == CASE finished -> "finished"
                         [] handed \/ endc = "Drain" -> "migratable"
                         [] OTHER -> "running"
             new == [L EXCEPT !.journal = L.journal \o scores \o body \o tail,
                              !.status = status,
                              !.pos = b,
                              !.made = IF last THEN L.made + 1 ELSE L.made]
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ L \in LifeRec
        /\ WFSeq(L.journal) /\ nextUnit \in Nat
    BY EngineStart
  <1>2. /\ Running(l) /\ L.pos < PromptLen
        /\ endc \in DrainEnds
        /\ (endc = "Drain" => ~finished /\ ~handed)
        /\ Emit(scores \o body \o tail, endc = "Drain")
        /\ lives' = [lives EXCEPT ![l] = new]
        /\ UNCHANGED <<st, re, mig, cons, execs, idles, spent, adopted>>
    BY DEF EPrefill
  <1>3. /\ L.pos \in Nat /\ L.gen0 \in Nat /\ L.made \in Nat /\ u \in Nat /\ t \in Nat
        /\ b \in Nat /\ L.pos < b
    BY <1>1, <1>2 DEF LifeRec, Min2, Sizes
  <1>4. endc \in {NONE, "Drain"}
    BY <1>2 DEF DrainEnds
  <1>5. WFSeq(scores) /\ NoTerm(scores)
    <2>1. CASE L.score
      <3>1. WFEv(Ev("Scores", u, L.pos, b, NONE)) /\ ~Terminal(Ev("Scores", u, L.pos, b, NONE))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals, Terminal
      <3> QED
        BY <2>1, <3>1, WFOne
    <2>2. CASE ~L.score
      BY <2>2, WFEmpty
    <2> QED
      BY <2>1, <2>2
  <1>6. WFSeq(body) /\ NoTerm(body)
    <2>1. CASE last
      <3>1. WFEv(Ev("Tok", u, t, 0, NONE)) /\ ~Terminal(Ev("Tok", u, t, 0, NONE))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals, Terminal
      <3> QED
        BY <2>1, <3>1, WFOne
    <2>2. CASE ~last
      <3>1. WFEv(Ev("Commit", u, b, 0, NONE)) /\ ~Terminal(Ev("Commit", u, b, 0, NONE))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals, Terminal
      <3> QED
        BY <2>2, <3>1, WFOne
    <2> QED
      BY <2>1, <2>2
  <1>7. /\ WFSeq(tail)
        /\ status \in Statuses
        /\ (status = "running" => tail = <<>>)
    <2>1. CASE finished
      <3>1. ~handed /\ endc # "Drain"
        BY <2>1, <1>2, <1>3
      <3>2. tail = <<Ev("Fin", u, 0, 0, NONE)>> /\ status = "finished"
        BY <2>1, <3>1
      <3>3. WFEv(Ev("Fin", u, 0, 0, NONE))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals
      <3> QED
        BY <3>2, <3>3, WFOne DEF Statuses
    <2>2. CASE ~finished /\ handed
      <3>1. endc # "Drain"
        BY <2>2, <1>2
      <3>2. tail = <<Ev("Mig", u, 0, 0, "Handoff")>> /\ status = "migratable"
        BY <2>2, <3>1
      <3>3. WFEv(Ev("Mig", u, 0, 0, "Handoff"))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals, AllCauses
      <3> QED
        BY <3>2, <3>3, WFOne DEF Statuses
    <2>3. CASE ~finished /\ ~handed /\ endc = "Drain"
      <3>2. tail = <<Ev("Mig", u, 0, 0, "Drain")>> /\ status = "migratable"
        BY <2>3
      <3>3. WFEv(Ev("Mig", u, 0, 0, "Drain"))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals, AllCauses
      <3> QED
        BY <3>2, <3>3, WFOne DEF Statuses
    <2>4. CASE ~finished /\ ~handed /\ endc # "Drain"
      <3>2. tail = <<>> /\ status = "running"
        BY <2>4
      <3> QED
        BY <3>2, WFEmpty DEF Statuses
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>8. /\ WFSeq(scores \o body \o tail)
        /\ (status = "running" => NoTerm(scores \o body \o tail))
    <2>1. WFSeq(scores \o body) /\ NoTerm(scores \o body)
      BY <1>5, <1>6, WFConcat
    <2>2. WFSeq(scores \o body \o tail)
      BY <2>1, <1>7, WFConcat
    <2>3. status = "running" => NoTerm(scores \o body \o tail)
      BY <2>1, <1>7, WFConcat, WFEmpty
    <2> QED
      BY <2>2, <2>3
  <1>9. L.journal \o scores \o body \o tail = L.journal \o (scores \o body \o tail)
    <2>1. L.journal \in Seq(EvRec) /\ scores \in Seq(EvRec) /\ body \in Seq(EvRec)
          /\ tail \in Seq(EvRec)
      BY <1>1, <1>5, <1>6, <1>7 DEF WFSeq
    <2>2. (L.journal \o scores) \o body = L.journal \o (scores \o body)
      BY <2>1, ConcatAssociative
    <2>3. scores \o body \in Seq(EvRec) /\ L.journal \o scores \in Seq(EvRec)
      BY <2>1, ConcatProperties
    <2>4. (L.journal \o (scores \o body)) \o tail = L.journal \o ((scores \o body) \o tail)
      BY <2>1, <2>3, ConcatAssociative
    <2> QED
      BY <2>2, <2>4
  <1>10. new \in LifeRec /\ new.journal = L.journal \o (scores \o body \o tail)
         /\ new.status = status
    <2>1. L.journal \o (scores \o body \o tail) \in Seq(EvRec)
      BY <1>1, <1>8, WFConcat DEF WFSeq
    <2> QED
      BY <1>1, <1>3, <1>7, <1>9, <2>1 DEF LifeRec
  <1>11. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
         /\ \A j \in 1..Len(lives) : j # l => lives'[j] = lives[j]
         /\ lives'[l] = new
    BY <1>1, <1>2, <1>10, ReplaceLife
  <1>12. nextUnit' \in Nat /\ ends' \in Nat
    BY <1>1, <1>2 DEF Emit, IndInv, TypeInv
  <1>13. EngineEffect(l, scores \o body \o tail, status)
    BY <1>1, <1>2, <1>7, <1>8, <1>10, <1>11, <1>12 DEF EngineEffect, Runs, Running
  <1> QED
    BY <1>13, EngineEffectInv

LEMMA DecodeStep ==
  ASSUME IndInv, NEW l \in DOMAIN lives, NEW endc, EDecode(l, endc)
  PROVE  IndInv'
  <1> DEFINE L == lives[l]
             u == nextUnit + 1
             t == L.gen0 + L.made + 1
             finished == t = MaxGen
             tail == CASE finished -> <<Ev("Fin", u, 0, 0, NONE)>>
                       [] endc = "Drain" -> <<Ev("Mig", u, 0, 0, "Drain")>>
                       [] OTHER -> <<>>
             evs == <<Ev("Tok", u, t, 0, NONE)>> \o tail
             status == CASE finished -> "finished" [] endc = "Drain" -> "migratable"
                         [] OTHER -> "running"
             new == [L EXCEPT !.journal = L.journal \o evs, !.status = status, !.made = L.made + 1]
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ L \in LifeRec
        /\ WFSeq(L.journal) /\ nextUnit \in Nat
    BY EngineStart
  <1>2. /\ Running(l)
        /\ endc \in DrainEnds
        /\ (endc = "Drain" => ~finished)
        /\ Emit(evs, endc = "Drain")
        /\ lives' = [lives EXCEPT ![l] = new]
        /\ UNCHANGED <<st, re, mig, cons, execs, idles, spent, adopted>>
    BY DEF EDecode
  <1>3. /\ L.gen0 \in Nat /\ L.made \in Nat /\ u \in Nat /\ t \in Nat
    BY <1>1 DEF LifeRec
  <1>4. /\ WFSeq(tail)
        /\ status \in Statuses
        /\ (status = "running" => tail = <<>>)
    <2>1. CASE finished
      <3>1. endc # "Drain"
        BY <2>1, <1>2
      <3>2. tail = <<Ev("Fin", u, 0, 0, NONE)>> /\ status = "finished"
        BY <2>1, <3>1
      <3>3. WFEv(Ev("Fin", u, 0, 0, NONE))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals
      <3> QED
        BY <3>2, <3>3, WFOne DEF Statuses
    <2>2. CASE ~finished /\ endc = "Drain"
      <3>2. tail = <<Ev("Mig", u, 0, 0, "Drain")>> /\ status = "migratable"
        BY <2>2
      <3>3. WFEv(Ev("Mig", u, 0, 0, "Drain"))
        BY <1>3, EvType DEF WFEv, EvKinds, CauseVals, AllCauses
      <3> QED
        BY <3>2, <3>3, WFOne DEF Statuses
    <2>3. CASE ~finished /\ endc # "Drain"
      <3>2. tail = <<>> /\ status = "running"
        BY <2>3
      <3> QED
        BY <3>2, WFEmpty DEF Statuses
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>5. WFSeq(evs) /\ (status = "running" => NoTerm(evs))
    <2>1. WFEv(Ev("Tok", u, t, 0, NONE)) /\ ~Terminal(Ev("Tok", u, t, 0, NONE))
      BY <1>3, EvType DEF WFEv, EvKinds, CauseVals, Terminal
    <2>2. WFSeq(<<Ev("Tok", u, t, 0, NONE)>>) /\ NoTerm(<<Ev("Tok", u, t, 0, NONE)>>)
      BY <2>1, WFOne
    <2> QED
      BY <2>2, <1>4, WFConcat, WFEmpty
  <1>6. new \in LifeRec /\ new.journal = L.journal \o evs /\ new.status = status
    <2>1. L.journal \o evs \in Seq(EvRec)
      BY <1>1, <1>5, WFConcat DEF WFSeq
    <2> QED
      BY <1>1, <1>3, <1>4, <2>1 DEF LifeRec
  <1>7. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
        /\ \A j \in 1..Len(lives) : j # l => lives'[j] = lives[j]
        /\ lives'[l] = new
    BY <1>1, <1>2, <1>6, ReplaceLife
  <1>8. nextUnit' \in Nat /\ ends' \in Nat
    BY <1>1, <1>2 DEF Emit, IndInv, TypeInv
  <1>9. EngineEffect(l, evs, status)
    BY <1>1, <1>2, <1>4, <1>5, <1>6, <1>7, <1>8 DEF EngineEffect, Runs, Running
  <1> QED
    BY <1>9, EngineEffectInv

LEMMA EndStep ==
  ASSUME IndInv, NEW l \in DOMAIN lives, NEW c \in Causes, EEnd(l, c)
  PROVE  IndInv'
  <1> DEFINE e == Ev("Mig", nextUnit + 1, 0, 0, c)
             new == [lives[l] EXCEPT !.journal = lives[l].journal \o <<e>>, !.status = "migratable"]
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ lives[l] \in LifeRec
        /\ WFSeq(lives[l].journal) /\ nextUnit \in Nat
    BY EngineStart
  <1>2. c \in AllCauses
    BY DEF Sizes
  <1>3. WFEv(e)
    BY <1>1, <1>2, EvType DEF WFEv, EvKinds, CauseVals
  <1>4. WFSeq(<<e>>)
    BY <1>3, WFOne
  <1>5. new \in LifeRec /\ new.journal = lives[l].journal \o <<e>> /\ new.status = "migratable"
    <2>1. lives[l].journal \o <<e>> \in Seq(EvRec)
      BY <1>1, <1>4, WFConcat DEF WFSeq
    <2> QED
      BY <1>1, <2>1 DEF LifeRec, Statuses
  <1>6. lives' = [lives EXCEPT ![l] = new]
    BY DEF EEnd
  <1>7. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
        /\ \A j \in 1..Len(lives) : j # l => lives'[j] = lives[j]
        /\ lives'[l] = new
    BY <1>1, <1>5, <1>6, ReplaceLife
  <1>8. EngineEffect(l, <<e>>, "migratable")
    BY <1>1, <1>4, <1>5, <1>7 DEF EEnd, Emit, EngineEffect, Runs, Running, Statuses,
       IndInv, TypeInv
  <1> QED
    BY <1>8, EngineEffectInv

LEMMA EngineNextStep ==
  ASSUME IndInv, EngineNext
  PROVE  IndInv'
  <1>1. PICK l \in DOMAIN lives :
          \/ EngineStep(l)
          \/ \E n \in 1..MaxChunk : EPrefill(l, n, "Drain")
          \/ EDecode(l, "Drain")
          \/ \E c \in Causes : EEnd(l, c)
    BY DEF EngineNext
  <1> QED
    BY <1>1, AdmitStep, PrefillStep, DecodeStep, EndStep DEF EngineStep

(***************************************************************************)
(* What the consumer's reads do to the request's events and the consumer. *)
(***************************************************************************)

\* An event the consumer may receive: a well-formed one, the Error of a request that does not
\* migrate, or the rest of a chunk of scores.
RecvEv(e) ==
    /\ e \in EvRec
    /\ e.k \in {"Sched", "Scores", "Commit", "Tok", "Fin", "Err"}
    /\ (e.k = "Scores" => e.a < e.b)

ErrEv == Ev("Err", 0, 0, 0, NONE)

LEMMA ErrEvFacts == RecvEv(ErrEv) /\ Terminal(ErrEv) /\ ErrEv.k = "Err"
  BY DEF RecvEv, ErrEv, Ev, EvRec, EvKinds, CauseVals, Terminal

\* `Pends` under `Design`: a migratable end becomes the pending migration and reaches no one;
\* any other event reaches the consumer whole, or as the rest of its chunk of scores, or not at
\* all; the count of migrations is untouched.
LEMMA PendsFacts ==
  ASSUME NEW r \in ReRec, NEW e, WFEv(e)
  PROVE  LET p == Pends(r, e)
         IN /\ p.r \in ReRec
            /\ p.r.counted = r.counted
            /\ p.r.pending = IF e.k = "Mig" THEN e.c ELSE r.pending
            /\ e.k = "Mig" => p.out = NoEv
            /\ p.out # NoEv => RecvEv(p.out) /\ p.out.k = e.k
  <1> DEFINE p == Pends(r, e)
  <1>1. CASE e.k = "Mig"
    BY <1>1 DEF Pends, WFEv, ReRec, CauseVals, AllCauses
  <1>2. CASE e.k = "Commit"
    BY <1>2 DEF Pends, WFEv, ReRec, Max2, EvRec, NoEv, Ev
  <1>3. CASE e.k = "Sched"
    BY <1>3 DEF Pends, WFEv, ReRec, EvRec, NoEv, Ev, RecvEv
  <1>4. CASE e.k = "Scores"
    <2>1. CASE r.rep > 0
      <3> DEFINE d == Min2(r.rep, e.b - e.a)
      <3>1. d \in Nat /\ d > 0 /\ d <= e.b - e.a /\ d <= r.rep
        BY <1>4, <2>1 DEF Min2, WFEv, EvRec, ReRec
      <3>2. p = [r |-> [r EXCEPT !.rep = r.rep - d],
                 out |-> IF e.a + d < e.b THEN [e EXCEPT !.a = e.a + d] ELSE NoEv]
        BY <1>4, <2>1 DEF Pends
      <3>3. [r EXCEPT !.rep = r.rep - d] \in ReRec
        BY <3>1 DEF ReRec
      <3>4. e.a + d < e.b =>
              /\ [e EXCEPT !.a = e.a + d] \in EvRec
              /\ [e EXCEPT !.a = e.a + d].k = "Scores"
              /\ [e EXCEPT !.a = e.a + d].a < [e EXCEPT !.a = e.a + d].b
              /\ [e EXCEPT !.a = e.a + d] # NoEv
        BY <1>4, <3>1 DEF WFEv, EvRec, NoEv, Ev
      <3>5. /\ p.r = [r EXCEPT !.rep = r.rep - d]
            /\ p.out = IF e.a + d < e.b THEN [e EXCEPT !.a = e.a + d] ELSE NoEv
        BY <3>2
      <3>6. p.r \in ReRec /\ p.r.counted = r.counted /\ p.r.pending = r.pending
        BY <3>3, <3>5 DEF ReRec
      <3>7. p.out # NoEv => RecvEv(p.out) /\ p.out.k = e.k
        BY <1>4, <3>4, <3>5 DEF RecvEv
      <3> QED
        BY <1>4, <3>6, <3>7
    <2>2. CASE ~(r.rep > 0)
      BY <1>4, <2>2 DEF Pends, WFEv, ReRec, EvRec, NoEv, Ev, RecvEv
    <2> QED
      BY <2>1, <2>2
  <1>5. CASE e.k \in {"Tok", "Fin"}
    BY <1>5 DEF Pends, WFEv, ReRec, EvRec, NoEv, Ev, RecvEv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF WFEv

\* `Observe` keeps the pending migration and the count, and the request's events typed.
LEMMA ObserveFacts ==
  ASSUME NEW r \in ReRec, NEW e, RecvEv(e)
  PROVE  /\ Observe(r, e) \in ReRec
         /\ Observe(r, e).pending = r.pending
         /\ Observe(r, e).counted = r.counted
  <1>1. Len(r.toks) \in Nat
    BY LenProperties DEF ReRec
  <1>2. CASE e.k = "Tok"
    <2>1. Append(r.toks, e.a) \in Seq(Nat)
      BY AppendProperties DEF RecvEv, EvRec, ReRec
    <2>2. Observe(r, e) =
            IF r.hasRec
            THEN [r EXCEPT !.toks = Append(r.toks, e.a),
                           !.num = Max2(r.num, PromptLen + Len(r.toks))]
            ELSE r
      BY <1>1, <1>2 DEF Observe, Terminal
    <2>3. Max2(r.num, PromptLen + Len(r.toks)) \in Nat
      BY <1>1 DEF Max2, ReRec
    <2> QED
      BY <2>1, <2>2, <2>3 DEF ReRec
  <1>3. CASE e.k # "Tok"
    BY <1>3 DEF Observe, ReRec, Max2, RecvEv, EvRec, Terminal
  <1> QED
    BY <1>2, <1>3

\* `Receive` counts a terminal event and states the end it gives the response.
LEMMA ReceiveFacts ==
  ASSUME NEW c \in ConsRec, NEW e, RecvEv(e), NEW ph \in Phases
  PROVE  LET c2 == Receive(c, e, ph)
         IN /\ c2 \in ConsRec
            /\ c2.migs = c.migs
            /\ c2.terms = IF Terminal(e) THEN c.terms + 1 ELSE c.terms
            /\ c2.term = CASE e.k = "Fin" -> "Finished" [] e.k = "Err" -> "Error"
                           [] OTHER -> c.term
            /\ (Terminal(e) <=> e.k \in {"Fin", "Err"})
            /\ c2.phase = IF Terminal(e) THEN "done" ELSE ph
  <1>1. c.toks \in Seq(Nat) /\ c.scores \in Seq(Nat)
    BY DEF ConsRec
  <1>2. e.k = "Tok" => Append(c.toks, e.a) \in Seq(Nat)
    BY <1>1, AppendProperties DEF RecvEv, EvRec
  <1>3. e.k = "Scores" => c.scores \o [i \in 1..(e.b - e.a) |-> e.a + i - 1] \in Seq(Nat)
    <2> SUFFICES ASSUME e.k = "Scores"
                 PROVE  c.scores \o [i \in 1..(e.b - e.a) |-> e.a + i - 1] \in Seq(Nat)
      OBVIOUS
    <2>1. e.b - e.a \in Nat /\ e.a \in Nat
      BY DEF RecvEv, EvRec
    <2>2. [i \in 1..(e.b - e.a) |-> e.a + i - 1] \in Seq(Nat)
      BY <2>1, IsASeq
    <2> QED
      BY <1>1, <2>2, ConcatProperties
  <1> QED
    BY <1>2, <1>3 DEF Receive, ConsRec, RecvEv, Terminal, Terms, Phases

(***************************************************************************)
(* Lives a consumer action only cancels.                                   *)
(***************************************************************************)

\* `lives2` is `lives` with some lives cancelled: same length and journals, and a life that runs
\* in `lives2` ran in `lives`.
OnlyCancels(lives2) ==
    /\ lives2 \in Seq(LifeRec) /\ Len(lives2) = Len(lives)
    /\ \A j \in 1..Len(lives) :
          /\ lives2[j].journal = lives[j].journal
          /\ (lives2[j].status = "running" => lives[j].status = "running")

LEMMA CancelOne ==
  ASSUME NEW L2, L2 \in Seq(LifeRec), NEW k \in 1..Len(L2)
  PROVE  /\ [L2 EXCEPT ![k].status = "cancelled"] \in Seq(LifeRec)
         /\ Len([L2 EXCEPT ![k].status = "cancelled"]) = Len(L2)
         /\ \A j \in 1..Len(L2) :
               /\ [L2 EXCEPT ![k].status = "cancelled"][j].journal = L2[j].journal
               /\ [L2 EXCEPT ![k].status = "cancelled"][j].status =
                     IF j = k THEN "cancelled" ELSE L2[j].status
  <1>1. L2[k] \in LifeRec
    BY ElementOfSeq
  <1>2. [L2[k] EXCEPT !.status = "cancelled"] \in LifeRec
    BY <1>1 DEF LifeRec, Statuses
  <1> DEFINE n == [L2[k] EXCEPT !.status = "cancelled"]
  <1>3. [L2 EXCEPT ![k].status = "cancelled"] = [L2 EXCEPT ![k] = n]
    OBVIOUS
  <1>4. /\ [L2 EXCEPT ![k] = n] \in Seq(LifeRec)
        /\ Len([L2 EXCEPT ![k] = n]) = Len(L2)
        /\ \A j \in 1..Len(L2) : [L2 EXCEPT ![k] = n][j] = IF j = k THEN n ELSE L2[j]
    BY <1>2, ExceptSeq
  <1>5. n.journal = L2[k].journal /\ n.status = "cancelled"
    BY <1>1 DEF LifeRec
  <1> QED
    BY <1>3, <1>4, <1>5

LEMMA OnlyCancelsSame == lives \in Seq(LifeRec) => OnlyCancels(lives)
  BY DEF OnlyCancels

\* `AbandonLives` cancels the continuation an accepted migration submitted, if it still runs.
LEMMA AbandonFacts ==
  ASSUME IndInv
  PROVE  /\ OnlyCancels(AbandonLives)
         /\ mig.stage = "accept" => AbandonLives[Last].status # "running"
         /\ mig.stage # "accept" => AbandonLives = lives
  <1>1. lives \in Seq(LifeRec) /\ Len(lives) >= 1
    BY DomainLives DEF IndInv, TypeInv
  <1>2. mig.stage = "accept" => mig.life = Last /\ Last \in 1..Len(lives)
    BY <1>1 DEF IndInv, LifeInv, Last
  <1>3. CASE mig.stage = "accept" /\ lives[mig.life].status = "running"
    <2>1. AbandonLives = [lives EXCEPT ![Last].status = "cancelled"]
      BY <1>2, <1>3 DEF AbandonLives
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1, CancelOne DEF OnlyCancels
  <1>4. CASE ~(mig.stage = "accept" /\ lives[mig.life].status = "running")
    BY <1>1, <1>2, <1>4, OnlyCancelsSame DEF AbandonLives
  <1> QED
    BY <1>3, <1>4

\* The invariant parts about lives hold of lives a step only cancelled, the rest of the state
\* given.
LEMMA CancelsKeepLifeFacts ==
  ASSUME IndInv, OnlyCancels(lives')
  PROVE  /\ \A j \in 1..Len(lives') :
               lives'[j].status = "running" =>
                  /\ j = Len(lives')
                  /\ \A i \in 1..Len(lives'[j].journal) : ~Terminal(lives'[j].journal[i])
         /\ \A j \in 1..Len(lives) : WFSeq(lives'[j].journal)
         /\ Len(lives') >= 1
  BY JournalWF, DomainLives DEF OnlyCancels, IndInv, LifeInv, Runs, Last

(***************************************************************************)
(* Taking the stream's next event.                                         *)
(***************************************************************************)

LEMMA ConsumerStart ==
  ASSUME IndInv
  PROVE  /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
         /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
         /\ st.life \in 0..Len(lives) /\ st.cur \in 0..Len(Jn)
         /\ spent = re.counted
  BY DomainLives DEF IndInv, TypeInv, MigInv

LEMMA NextEvFacts ==
  ASSUME IndInv, Avail
  PROVE  /\ st.life \in 1..Len(lives)
         /\ Jn = lives[st.life].journal
         /\ st.cur + 1 \in 1..Len(Jn)
         /\ NextEv = lives[st.life].journal[st.cur + 1]
         /\ WFEv(NextEv)
         /\ (Terminal(NextEv) => ~Runs(st.life))
  <1>1. st.life \in 0..Len(lives) /\ st.cur \in 0..Len(Jn) /\ st.cur < Len(Jn)
    BY ConsumerStart DEF Avail
  <1>2. st.life # 0
    BY <1>1, EmptySeq DEF Jn
  <1>3. Jn = lives[st.life].journal
    BY <1>2 DEF Jn
  <1>4. WFSeq(lives[st.life].journal)
    BY <1>1, <1>2, JournalWF
  <1>5. Len(Jn) \in Nat
    BY <1>3, <1>4, LenProperties DEF WFSeq
  <1>6. Terminal(NextEv) => ~Runs(st.life)
    BY <1>1, <1>2, <1>3, <1>5 DEF NextEv, IndInv, LifeInv, Runs
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF NextEv, WFSeq

LEMMA TakeStFacts ==
  ASSUME IndInv, Avail
  PROVE  /\ TakeSt \in StRec
         /\ TakeSt.life = st.life /\ TakeSt.cur = st.cur + 1
         /\ TakeSt.open = (st.open /\ ~Terminal(NextEv))
  BY NextEvFacts, ConsumerStart DEF TakeSt, StRec, WFEv, EvRec

\* The consumer is not migrating.
LEMMA NotMigrating ==
  ASSUME IndInv, cons.phase # "mig"
  PROVE  mig.stage = NONE
  BY DEF IndInv, MigInv

LEMMA TakeStep ==
  ASSUME IndInv, Live, cons.phase \in {"top", "poll", "batch"}, re.pending = NONE, Avail,
         st' = TakeSt,
         Pends(re, NextEv).out = NoEv =>
            /\ re' = Pends(re, NextEv).r
            /\ cons' \in {[cons EXCEPT !.phase = "poll"], cons},
         Pends(re, NextEv).out # NoEv =>
            /\ re' = Observe(Pends(re, NextEv).r, Pends(re, NextEv).out)
            /\ cons' = Receive(cons, Pends(re, NextEv).out, "batch"),
         UNCHANGED <<lives, nextUnit, committed, ends, mig, execs, idles, spent, adopted>>
  PROVE  IndInv'
  <1> DEFINE e == NextEv
             p == Pends(re, e)
  <1>1. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ spent = re.counted
    BY ConsumerStart
  <1>2. /\ st.life \in 1..Len(lives) /\ Jn = lives[st.life].journal
        /\ st.cur + 1 \in 1..Len(Jn) /\ WFEv(e) /\ (Terminal(e) => ~Runs(st.life))
    BY NextEvFacts
  <1>3. mig.stage = NONE
    BY NotMigrating
  <1>4. st.life = Last
    BY <1>2, <1>3 DEF IndInv, LifeInv, Live
  <1>5. /\ p.r \in ReRec /\ p.r.counted = re.counted
        /\ p.r.pending = IF e.k = "Mig" THEN e.c ELSE NONE
        /\ (e.k = "Mig" => p.out = NoEv)
        /\ (p.out # NoEv => RecvEv(p.out) /\ p.out.k = e.k)
    BY <1>1, <1>2, PendsFacts
  <1>6. /\ TakeSt \in StRec /\ TakeSt.life = st.life /\ TakeSt.cur = st.cur + 1
        /\ TakeSt.open = (st.open /\ ~Terminal(e))
    BY TakeStFacts
  <1>7. Jn' = Jn
    BY <1>2, <1>6 DEF Jn
  <1>8. st'.life # 0 /\ ~st'.open => ~Runs(st'.life)
    BY <1>2, <1>6 DEF IndInv, LifeInv, Runs
  <1>9. cons.term = NONE /\ cons.terms = 0 /\ cons.migs = 0
    BY DEF Live, IndInv, TermInv
  <1>10. CASE p.out = NoEv
    <2>1. cons' \in ConsRec /\ cons'.term = cons.term /\ cons'.terms = cons.terms
          /\ cons'.migs = cons.migs /\ cons'.phase \in {"poll", cons.phase}
      BY <1>1, <1>10 DEF ConsRec, Phases
    <2>2. re'.pending # NONE => Terminal(e)
      BY <1>5, <1>10 DEF Terminal
    <2>3. TypeInv'
      BY <1>1, <1>2, <1>5, <1>6, <1>7, <1>10, <2>1 DEF IndInv, TypeInv
    <2>4. MigInv'
      BY <1>1, <1>3, <1>5, <1>10, <2>1 DEF IndInv, MigInv
    <2>5. TermInv'
      BY <2>1 DEF IndInv, TermInv
    <2>6. LifeInv'
      BY <1>2, <1>4, <1>3, <1>6, <1>8, <2>2 DEF IndInv, LifeInv, Last, Runs
    <2>7. E3_NoOrphan'
      BY <1>9, <2>1 DEF E3_NoOrphan
    <2> QED
      BY <2>3, <2>4, <2>5, <2>6, <2>7 DEF IndInv
  <1>11. CASE p.out # NoEv
    <2> DEFINE o == p.out
    <2>1. RecvEv(o) /\ o.k = e.k /\ e.k # "Mig" /\ o.k # "Err"
      BY <1>2, <1>5, <1>11 DEF WFEv
    <2>2. /\ re' \in ReRec /\ re'.pending = NONE /\ re'.counted = re.counted
      BY <1>1, <1>5, <1>11, <2>1, ObserveFacts
    <2>3. /\ cons' \in ConsRec /\ cons'.migs = cons.migs
          /\ cons'.terms = IF Terminal(o) THEN cons.terms + 1 ELSE cons.terms
          /\ cons'.term = CASE o.k = "Fin" -> "Finished" [] o.k = "Err" -> "Error"
                           [] OTHER -> cons.term
          /\ (Terminal(o) <=> o.k \in {"Fin", "Err"})
          /\ cons'.phase = IF Terminal(o) THEN "done" ELSE "batch"
      BY <1>1, <1>11, <2>1, ReceiveFacts DEF Phases
    <2>4. /\ (Terminal(o) => cons'.term = "Finished" /\ cons'.terms = 1 /\ Terminal(e))
          /\ (~Terminal(o) => cons'.term = NONE /\ cons'.terms = 0)
      BY <1>9, <2>1, <2>3 DEF Terminal
    <2>5. TypeInv'
      BY <1>1, <1>2, <1>6, <1>7, <2>2, <2>3 DEF IndInv, TypeInv
    <2>6. MigInv'
      BY <1>1, <1>3, <2>2, <2>3 DEF IndInv, MigInv
    <2>7. TermInv'
      BY <1>9, <2>3, <2>4 DEF TermInv
    <2>8. LifeInv'
      BY <1>2, <1>4, <1>3, <1>6, <1>8, <2>2 DEF IndInv, LifeInv, Last, Runs
    <2>9. E3_NoOrphan'
      <3> SUFFICES ASSUME cons'.term # NONE, NEW j \in DOMAIN lives
                   PROVE  lives[j].status # "running"
        BY DEF E3_NoOrphan
      <3>1. Terminal(e)
        BY <2>4
      <3>2. ~Runs(Last)
        BY <3>1, <1>2, <1>4
      <3> QED
        BY <1>1, <3>2 DEF IndInv, LifeInv, Runs, Last
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8, <2>9 DEF IndInv
  <1> QED
    BY <1>10, <1>11

LEMMA PollTakeStep ==
  ASSUME IndInv, PollTake
  PROVE  IndInv'
  BY TakeStep DEF PollTake

\* A step that changes only the consumer's phase (and whether it wrote), outside a migration.
LEMMA PhaseStep ==
  ASSUME IndInv, Live, cons.phase # "mig",
         cons' \in ConsRec, cons'.phase # "mig",
         cons'.term = cons.term, cons'.terms = cons.terms, cons'.migs = cons.migs,
         UNCHANGED <<lives, nextUnit, committed, ends, st, re, mig, execs, idles, spent, adopted>>
  PROVE  IndInv'
  <1>1. mig.stage = NONE
    BY NotMigrating
  <1>2. Jn' = Jn
    BY DEF Jn
  <1>3. TypeInv'
    BY <1>2 DEF IndInv, TypeInv
  <1>4. MigInv' /\ TermInv'
    BY <1>1 DEF IndInv, MigInv, TermInv
  <1>5. LifeInv' /\ E3_NoOrphan'
    BY DEF IndInv, LifeInv, E3_NoOrphan, Last, Runs
  <1> QED
    BY <1>3, <1>4, <1>5 DEF IndInv

LEMMA BatchStep ==
  ASSUME IndInv, Batch
  PROVE  IndInv'
  <1>1. CASE re.pending # NONE \/ ~Avail \/ NextEv.u # st.lastU
    <2>1. /\ Live /\ cons.phase = "batch" /\ cons' = [cons EXCEPT !.phase = "fmt"]
          /\ UNCHANGED <<lives, nextUnit, committed, ends, st, re, mig, execs, idles, spent, adopted>>
      BY <1>1 DEF Batch
    <2>2. cons' \in ConsRec /\ cons'.phase = "fmt" /\ cons'.term = cons.term
          /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
      BY <2>1, ConsumerStart DEF ConsRec, Phases
    <2> QED
      BY <2>1, <2>2, PhaseStep
  <1>2. CASE ~(re.pending # NONE \/ ~Avail \/ NextEv.u # st.lastU)
    BY <1>2, TakeStep DEF Batch
  <1> QED
    BY <1>1, <1>2

LEMMA PollWaitStep ==
  ASSUME IndInv, PollWait
  PROVE  IndInv'
  <1>1. /\ Live /\ cons.phase = "poll" /\ cons' = [cons EXCEPT !.phase = "top"]
        /\ UNCHANGED <<lives, nextUnit, committed, ends, st, re, mig, execs, idles, spent, adopted>>
    BY DEF PollWait
  <1>2. cons' \in ConsRec /\ cons'.phase = "top" /\ cons'.term = cons.term
        /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
    BY <1>1, ConsumerStart DEF ConsRec, Phases
  <1> QED
    BY <1>1, <1>2, PhaseStep

LEMMA FmtStep ==
  ASSUME IndInv, Fmt
  PROVE  IndInv'
  <1>1. /\ Live /\ cons.phase = "fmt" /\ cons' = [cons EXCEPT !.phase = "top", !.wrote = TRUE]
        /\ UNCHANGED <<lives, nextUnit, committed, ends, st, re, mig, execs, idles, spent, adopted>>
    BY DEF Fmt
  <1>2. cons' \in ConsRec /\ cons'.phase = "top" /\ cons'.term = cons.term
        /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
    BY <1>1, ConsumerStart DEF ConsRec, Phases
  <1> QED
    BY <1>1, <1>2, PhaseStep

LEMMA PollEndedStep ==
  ASSUME IndInv, PollEnded
  PROVE  IndInv'
  <1>1. /\ Live /\ cons.phase \in {"top", "poll"} /\ re.pending = NONE /\ ~Avail /\ Closed
        /\ re' = [re EXCEPT !.open = FALSE, !.hasRec = FALSE]
        /\ cons' = [cons EXCEPT !.term = "Ended", !.phase = "done"]
        /\ UNCHANGED <<lives, nextUnit, committed, ends, st, mig, execs, idles, spent, adopted>>
    BY DEF PollEnded
  <1>2. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ st.life \in 0..Len(lives)
    BY ConsumerStart
  <1>3. mig.stage = NONE
    BY <1>1, NotMigrating
  <1>4. st.life # 0
    BY <1>1 DEF IndInv, LifeInv, Live
  <1>5. st.life = Last
    BY <1>1, <1>3, <1>4 DEF IndInv, LifeInv, Live
  <1>6. ~Runs(st.life)
    <2>1. Jn = lives[st.life].journal /\ Len(Jn) > 0 /\ Terminal(Jn[Len(Jn)])
      BY <1>1, <1>4 DEF Closed, Jn
    <2>2. WFSeq(lives[st.life].journal)
      BY <1>2, <1>4, JournalWF
    <2>3. Len(Jn) \in 1..Len(lives[st.life].journal)
      BY <2>1, <2>2, LenProperties DEF WFSeq
    <2> QED
      BY <1>2, <1>4, <2>1, <2>3 DEF IndInv, LifeInv, Runs
  <1>7. cons.terms = 0
    BY <1>1 DEF IndInv, TermInv, Live
  <1>8. re' \in ReRec /\ re'.pending = NONE /\ re'.counted = re.counted
    BY <1>1, <1>2 DEF ReRec
  <1>9. cons' \in ConsRec /\ cons'.term = "Ended" /\ cons'.phase = "done" /\ cons'.terms = 0
        /\ cons'.migs = cons.migs
    BY <1>1, <1>2, <1>7 DEF ConsRec, Terms, Phases
  <1>10. Jn' = Jn
    BY <1>1 DEF Jn
  <1>11. E3_NoOrphan'
    BY <1>1, <1>2, <1>5, <1>6 DEF E3_NoOrphan, IndInv, LifeInv, Runs, Last
  <1> QED
    BY <1>1, <1>3, <1>8, <1>9, <1>10, <1>11
       DEF IndInv, TypeInv, MigInv, TermInv, LifeInv, Last, Runs

\* The Error the stream ends with when the request does not migrate.
LEMMA FailStep ==
  ASSUME IndInv, Live, re.pending # NONE, mig.stage \in {NONE, "ready"},
         re' = Observe([re EXCEPT !.pending = NONE], ErrEv),
         cons' = Receive(cons, ErrEv, "done"),
         mig' = NoMig,
         UNCHANGED <<lives, nextUnit, committed, ends, st, execs, idles, spent, adopted>>
  PROVE  IndInv'
  <1>1. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ spent = re.counted
    BY ConsumerStart
  <1> DEFINE r0 == [re EXCEPT !.pending = NONE]
  <1>2. r0 \in ReRec /\ r0.pending = NONE /\ r0.counted = re.counted
    BY <1>1 DEF ReRec, CauseVals
  <1>3. re' \in ReRec /\ re'.pending = NONE /\ re'.counted = re.counted
    <2>1. RecvEv(ErrEv)
      BY ErrEvFacts
    <2>2. /\ Observe(r0, ErrEv) \in ReRec
          /\ Observe(r0, ErrEv).pending = r0.pending
          /\ Observe(r0, ErrEv).counted = r0.counted
      BY <1>2, <2>1, ObserveFacts
    <2> QED
      BY <1>2, <2>2
  <1>4. /\ cons' \in ConsRec /\ cons'.migs = cons.migs /\ cons'.terms = cons.terms + 1
        /\ cons'.term = "Error" /\ cons'.phase = "done"
    BY <1>1, ErrEvFacts, ReceiveFacts DEF Phases
  <1>5. cons.terms = 0 /\ cons.migs = 0
    BY DEF Live, IndInv, TermInv
  <1>6. ~Runs(Last)
    BY DEF IndInv, LifeInv
  <1>7. NoMig \in MigRec /\ NoMig.stage = NONE
    BY DEF NoMig, MigRec, NoRec, RecRec, CauseVals
  <1>8. Jn' = Jn
    BY DEF Jn
  <1>9. E3_NoOrphan'
    BY <1>1, <1>6 DEF E3_NoOrphan, IndInv, LifeInv, Runs, Last
  <1> QED
    BY <1>3, <1>4, <1>5, <1>7, <1>8, <1>9
       DEF IndInv, TypeInv, MigInv, TermInv, LifeInv, Last, Runs

LEMMA MigStartStep ==
  ASSUME IndInv, MigStart
  PROVE  IndInv'
  <1> DEFINE c == re.pending
             r0 == [re EXCEPT !.pending = NONE]
             refused == \/ ~re.open
                        \/ ((~re.hasRec \/ ~re.hold) /\ "MigrateWithoutRecord" \notin Hazards)
                        \/ (c \in Counted /\ re.counted >= MaxMigrations
                            /\ "SkipBudget" \notin Hazards)
  <1>1. /\ Live /\ cons.phase \in {"top", "poll"} /\ re.pending # NONE
        /\ IF refused
           THEN Fail(r0) /\ UNCHANGED spent
           ELSE /\ re' = re
                /\ spent' = spent
                /\ mig' = [stage |-> "ready", cause |-> c, life |-> 0, rec |-> NoRec]
                /\ cons' = [cons EXCEPT !.phase = "mig"]
        /\ UNCHANGED <<lives, nextUnit, committed, ends, st, execs, idles, adopted>>
    BY DEF MigStart, Dropping
  <1>2. mig.stage = NONE
    BY <1>1, NotMigrating
  <1>3. CASE refused
    BY <1>1, <1>2, <1>3, FailStep DEF Fail, ErrEv
  <1>4. CASE ~refused
    <2>1. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1
          /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
          /\ spent = re.counted
      BY ConsumerStart
    <2>2. c \in Counted => re.counted < MaxMigrations
      BY <1>4, <2>1 DEF ReRec
    <2>3. mig' \in MigRec /\ cons' \in ConsRec /\ cons'.phase = "mig"
          /\ cons'.term = cons.term /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
      BY <1>1, <1>4, <2>1 DEF MigRec, NoRec, RecRec, ReRec, ConsRec, Phases
    <2>4. Jn' = Jn
      BY <1>1 DEF Jn
    <2> QED
      BY <1>1, <1>2, <1>4, <2>1, <2>2, <2>3, <2>4
         DEF IndInv, TypeInv, MigInv, TermInv, LifeInv, E3_NoOrphan, Last, Runs
  <1> QED
    BY <1>3, <1>4

LEMMA MigReadyStep ==
  ASSUME IndInv, MigReady
  PROVE  IndInv'
  <1>1. /\ Live /\ cons.phase = "mig" /\ mig.stage = "ready"
        /\ UNCHANGED <<nextUnit, committed, ends, st, execs, idles, adopted>>
    BY DEF MigReady
  <1>2. re.pending # NONE /\ re.pending = mig.cause
    BY <1>1 DEF IndInv, MigInv
  <1>3. CASE RouteFails /\ Fail([re EXCEPT !.pending = NONE]) /\ UNCHANGED <<lives, spent>>
    BY <1>1, <1>2, <1>3, FailStep DEF Fail, ErrEv
  <1>4. CASE ~(RouteFails /\ Fail([re EXCEPT !.pending = NONE]) /\ UNCHANGED <<lives, spent>>)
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
      BY <1>4 DEF MigReady
    <2> DEFINE r2 == [r1 EXCEPT !.transfer = tr]
               new == NewLife(Len(re.toks), r2.score, r2.transfer, r2.resume)
    <2>2. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
          /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
          /\ st.life \in 0..Len(lives)
      BY ConsumerStart
    <2>3. /\ Len(re.toks) \in Nat /\ r2.score \in BOOLEAN /\ tr \in BOOLEAN
          /\ r2.transfer = tr /\ r2.resume \in Nat /\ r2.toks = re.toks
      BY <2>2, LenProperties DEF ReRec, Max2
    <2>4. new \in LifeRec /\ new.journal = <<>> /\ new.status = "running"
      BY <2>3, NewLifeType
    <2>5. /\ lives' = Append(lives, new)
          /\ mig' = [mig EXCEPT !.stage = "accept", !.life = Len(lives) + 1,
                                !.rec = [score |-> r2.score, transfer |-> r2.transfer,
                                         resume |-> r2.resume]]
          /\ UNCHANGED <<re, cons, spent>>
      BY <2>1, <2>3
    <2>6. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives) + 1
          /\ \A j \in 1..Len(lives) : lives'[j] = lives[j]
          /\ lives'[Len(lives) + 1] = new
      BY <2>2, <2>4, <2>5, AppendProperties
    <2>7. mig' \in MigRec /\ mig'.stage = "accept" /\ mig'.life = Len(lives) + 1
          /\ mig'.cause = mig.cause
      <3>1. Len(lives) + 1 \in Nat
        BY DomainLives
      <3> QED
        BY <2>2, <2>3, <2>5, <3>1 DEF MigRec, RecRec
    <2>8. ~Runs(Last)
      BY <1>1, <1>2 DEF IndInv, LifeInv
    <2>9. \A j \in 1..Len(lives) : ~Runs(j)
      BY <2>2, <2>8 DEF IndInv, LifeInv, Last
    <2>10. Jn' = Jn
      <3>1. st' = st
        BY <1>1
      <3>2. CASE st.life = 0
        BY <3>1, <3>2 DEF Jn
      <3>3. CASE st.life # 0
        <4>1. st.life \in 1..Len(lives)
          BY <2>2, <3>3
        <4> QED
          BY <3>1, <4>1, <2>6 DEF Jn
      <3> QED
        BY <3>2, <3>3
    <2>11. \A j \in 1..Len(lives') : WFSeq(lives'[j].journal)
      BY <2>2, <2>4, <2>6, JournalWF, WFEmpty
    <2>12. TypeInv'
      <3>1. Len(lives) \in Nat
        BY DomainLives
      <3>2. st'.life \in 0..Len(lives') /\ st'.cur \in 0..Len(Jn') /\ st' \in StRec
        BY <1>1, <2>2, <2>6, <2>10, <3>1 DEF IndInv, TypeInv
      <3>3. \A l \in 1..Len(lives') : \A i \in 1..Len(lives'[l].journal) :
              LET e == lives'[l].journal[i]
              IN /\ e.k \in {"Sched", "Scores", "Commit", "Tok", "Mig", "Fin"}
                 /\ (e.k = "Scores" => e.a < e.b)
                 /\ (e.k = "Mig" => e.c \in AllCauses)
        BY <2>11 DEF WFSeq, WFEv
      <3> QED
        BY <1>1, <2>2, <2>5, <2>6, <2>7, <3>1, <3>2, <3>3 DEF IndInv, TypeInv
    <2>13. MigInv'
      BY <1>1, <1>2, <2>5, <2>7 DEF IndInv, MigInv
    <2>14. LifeInv'
      <3>1. Len(lives) \in Nat /\ Len(lives') = Len(lives) + 1
        BY DomainLives, <2>6
      <3>2. st' = st /\ re' = re /\ st.life \in 0..Len(lives)
        BY <1>1, <2>2, <2>5
      <3>3. \A j \in 1..Len(lives') :
               lives'[j].status = "running" =>
                  /\ j = Len(lives')
                  /\ \A i \in 1..Len(lives'[j].journal) : ~Terminal(lives'[j].journal[i])
        BY <2>4, <2>6, <2>9, <3>1, EmptySeq DEF Runs
      <3>4. mig'.stage = "accept" => mig'.life = Len(lives') /\ st'.life # Len(lives')
        BY <2>7, <3>1, <3>2
      <3>5. st'.life = 0 /\ cons'.term = NONE => re'.pending # NONE
        BY <1>2, <3>2
      <3>6. st'.life # 0 /\ ~st'.open => lives'[st'.life].status # "running"
        BY <2>6, <2>9, <3>2 DEF Runs
      <3> QED
        BY <1>2, <2>7, <3>2, <3>3, <3>4, <3>5, <3>6 DEF LifeInv, Last, Runs
    <2> QED
      BY <1>1, <2>5, <2>12, <2>13, <2>14 DEF IndInv, TermInv, E3_NoOrphan, Live
  <1> QED
    BY <1>3, <1>4

LEMMA MigAcceptStep ==
  ASSUME IndInv, MigAccept
  PROVE  IndInv'
  <1> DEFINE counted == mig.cause \in Counted
  <1>1. /\ Live /\ cons.phase = "mig" /\ mig.stage = "accept"
        /\ re' = [re EXCEPT !.score = mig.rec.score, !.transfer = mig.rec.transfer,
                            !.resume = mig.rec.resume, !.pending = NONE,
                            !.counted = IF counted THEN @ + 1 ELSE @,
                            !.rep = re.pp, !.resumed = TRUE]
        /\ spent' = IF counted THEN spent + 1 ELSE spent
        /\ st' = [life |-> mig.life, cur |-> 0, open |-> TRUE, filed |-> TRUE, lastU |-> 0]
        /\ mig' = NoMig
        /\ cons' = [cons EXCEPT !.phase = "top"]
        /\ lives' = IF st.life # 0 /\ st.open /\ Running(st.life)
                    THEN [lives EXCEPT ![st.life].status = "cancelled"]
                    ELSE lives
        /\ UNCHANGED <<nextUnit, committed, ends, execs, idles, adopted>>
    BY DEF MigAccept, Dropping
  <1>2. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ st.life \in 0..Len(lives) /\ spent = re.counted
    BY ConsumerStart
  <1>3. mig.life = Last /\ (counted => re.counted < MaxMigrations) /\ re.counted <= MaxMigrations
    BY <1>1 DEF IndInv, LifeInv, MigInv
  <1>4. OnlyCancels(lives')
    <2>1. CASE st.life # 0 /\ st.open /\ Running(st.life)
      BY <1>1, <1>2, <2>1, CancelOne DEF OnlyCancels
    <2>2. CASE ~(st.life # 0 /\ st.open /\ Running(st.life))
      BY <1>1, <1>2, <2>2, OnlyCancelsSame
    <2> QED
      BY <2>1, <2>2
  <1>5. /\ \A j \in 1..Len(lives') :
              lives'[j].status = "running" =>
                 /\ j = Len(lives')
                 /\ \A i \in 1..Len(lives'[j].journal) : ~Terminal(lives'[j].journal[i])
        /\ \A j \in 1..Len(lives) : WFSeq(lives'[j].journal)
        /\ Len(lives') >= 1
    BY <1>4, CancelsKeepLifeFacts
  <1>6. re' \in ReRec /\ re'.pending = NONE
        /\ re'.counted = IF counted THEN re.counted + 1 ELSE re.counted
    BY <1>1, <1>2 DEF ReRec, MigRec, RecRec, CauseVals
  <1>7. st' \in StRec /\ st'.life = Last /\ st'.cur = 0 /\ st'.open
    BY <1>1, <1>2, <1>3 DEF StRec, Last
  <1>8. cons' \in ConsRec /\ cons'.phase = "top" /\ cons'.term = cons.term
        /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
    BY <1>1, <1>2 DEF ConsRec, Phases
  <1>9. NoMig \in MigRec /\ NoMig.stage = NONE
    BY DEF NoMig, MigRec, NoRec, RecRec, CauseVals
  <1>10. TypeInv'
    <2>1. Len(Jn') \in Nat
      BY <1>4, <1>5, <1>7, LenProperties DEF Jn, WFSeq, OnlyCancels, Last
    <2> QED
      BY <1>1, <1>2, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <2>1
         DEF IndInv, TypeInv, OnlyCancels, Last, WFSeq, WFEv
  <1>11. MigInv'
    <2>1. re.counted \in Nat
      BY <1>2 DEF ReRec
    <2>2. spent' = re'.counted /\ re'.counted <= MaxMigrations
      BY <1>1, <1>2, <1>3, <1>6, <2>1
    <2> QED
      BY <1>1, <1>8, <1>9, <2>2 DEF MigInv
  <1>12. LifeInv'
    <2>1. Len(lives') = Len(lives) /\ Len(lives) >= 1
      BY <1>2, <1>4 DEF OnlyCancels
    <2>2. st'.life = Len(lives') /\ st'.life # 0 /\ st'.open
      BY <1>7, <2>1 DEF Last
    <2> QED
      BY <1>5, <1>6, <1>9, <1>1, <2>2 DEF LifeInv, Last, Runs
  <1> QED
    BY <1>1, <1>8, <1>10, <1>11, <1>12 DEF IndInv, TermInv, E3_NoOrphan, Live

LEMMA IdleStep ==
  ASSUME IndInv, Idle
  PROVE  IndInv'
  <1>1. /\ Live /\ cons.phase = "mig"
        /\ lives' = AbandonLives
        /\ mig' = NoMig
        /\ cons' = [cons EXCEPT !.phase = "top"]
        /\ idles' = idles + 1
        /\ UNCHANGED <<nextUnit, committed, ends, st, re, execs, spent, adopted>>
    BY DEF Idle
  <1>2. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ st.life \in 0..Len(lives)
    BY ConsumerStart
  <1>3. mig.stage # NONE /\ re.pending # NONE
    BY <1>1 DEF IndInv, MigInv
  <1>4. /\ OnlyCancels(lives')
        /\ lives'[Last].status # "running"
    <2>1. CASE mig.stage = "accept"
      BY <1>1, <2>1, AbandonFacts
    <2>2. CASE mig.stage # "accept"
      <3>1. lives' = lives /\ OnlyCancels(lives)
        BY <1>1, <2>2, AbandonFacts
      <3>2. ~Runs(Last)
        BY <1>3, <2>2 DEF IndInv, LifeInv
      <3> QED
        BY <3>1, <3>2 DEF Runs
    <2> QED
      BY <2>1, <2>2
  <1>5. /\ \A j \in 1..Len(lives') :
              lives'[j].status = "running" =>
                 /\ j = Len(lives')
                 /\ \A i \in 1..Len(lives'[j].journal) : ~Terminal(lives'[j].journal[i])
        /\ \A j \in 1..Len(lives) : WFSeq(lives'[j].journal)
        /\ Len(lives') >= 1
    BY <1>4, CancelsKeepLifeFacts
  <1>6. Jn' = Jn
    BY <1>1, <1>2, <1>4 DEF Jn, OnlyCancels
  <1>7. cons' \in ConsRec /\ cons'.phase = "top" /\ cons'.term = cons.term
        /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
    BY <1>1, <1>2 DEF ConsRec, Phases
  <1>8. NoMig \in MigRec /\ NoMig.stage = NONE
    BY DEF NoMig, MigRec, NoRec, RecRec, CauseVals
  <1>9. TypeInv'
    BY <1>1, <1>2, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv, TypeInv, OnlyCancels, WFSeq, WFEv
  <1>10. MigInv'
    BY <1>1, <1>7, <1>8 DEF IndInv, MigInv
  <1>11. LifeInv'
    <2>1. Len(lives') = Len(lives)
      BY <1>4 DEF OnlyCancels
    <2>2. st.life # 0 /\ ~st.open => lives'[st.life].status # "running"
      <3> SUFFICES ASSUME st.life # 0, ~st.open PROVE lives'[st.life].status # "running"
        OBVIOUS
      <3>1. st.life \in 1..Len(lives)
        BY <1>2
      <3>2. lives[st.life].status # "running"
        BY DEF IndInv, LifeInv, Runs
      <3> QED
        BY <1>4, <3>1, <3>2 DEF OnlyCancels
    <2> QED
      BY <1>1, <1>3, <1>4, <1>5, <1>8, <2>1, <2>2 DEF LifeInv, Last, Runs
  <1>12. E3_NoOrphan'
    BY <1>1, <1>7 DEF E3_NoOrphan, Live
  <1> QED
    BY <1>7, <1>9, <1>10, <1>11, <1>12 DEF IndInv, TermInv

LEMMA CancelStep ==
  ASSUME IndInv, Cancel
  PROVE  IndInv'
  <1> DEFINE l1 == AbandonLives
             hit == st.life # 0 /\ st.open /\ l1[st.life].status = "running"
                    /\ "CancelSkipsEngine" \notin Hazards
  <1>1. /\ Live /\ cons.phase \in {"top", "mig", "fmt"}
        /\ lives' = IF hit THEN [l1 EXCEPT ![st.life].status = "cancelled"] ELSE l1
        /\ st' = [st EXCEPT !.open = FALSE]
        /\ re' = [re EXCEPT !.open = FALSE, !.hasRec = FALSE, !.pending = NONE]
        /\ mig' = NoMig
        /\ cons' = [cons EXCEPT !.term = "Cancelled", !.phase = "done"]
        /\ UNCHANGED <<nextUnit, committed, ends, execs, idles, spent, adopted>>
    BY DEF Cancel
  <1>2. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ st.life \in 0..Len(lives) /\ spent = re.counted
    BY ConsumerStart
  <1>3. OnlyCancels(l1) /\ (mig.stage = "accept" => l1[Last].status # "running")
        /\ (mig.stage # "accept" => l1 = lives)
    BY AbandonFacts
  <1>4. /\ OnlyCancels(lives') /\ (hit => lives'[st.life].status # "running")
        /\ (~hit => lives' = l1)
        /\ \A j \in 1..Len(lives) : lives'[j].status = "running" => l1[j].status = "running"
    <2>1. CASE hit
      <3>1. l1 \in Seq(LifeRec) /\ Len(l1) = Len(lives) /\ st.life \in 1..Len(l1)
        BY <1>2, <1>3, <2>1 DEF OnlyCancels
      <3>2. lives' = [l1 EXCEPT ![st.life].status = "cancelled"]
        BY <1>1, <2>1
      <3>3. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(l1)
            /\ \A j \in 1..Len(l1) :
                  /\ lives'[j].journal = l1[j].journal
                  /\ lives'[j].status = IF j = st.life THEN "cancelled" ELSE l1[j].status
        BY <3>1, <3>2, CancelOne
      <3>4. OnlyCancels(lives')
        BY <1>3, <3>1, <3>3 DEF OnlyCancels
      <3>5. lives'[st.life].status # "running"
        BY <3>1, <3>3
      <3>6. \A j \in 1..Len(lives) : lives'[j].status = "running" => l1[j].status = "running"
        BY <3>1, <3>3
      <3> QED
        BY <2>1, <3>4, <3>5, <3>6
    <2>2. CASE ~hit
      BY <1>1, <1>3, <2>2
    <2> QED
      BY <2>1, <2>2
  <1>5. lives'[Last].status # "running"
    <2>1. CASE mig.stage = "accept"
      <3>1. Last \in 1..Len(lives)
        BY <1>2 DEF Last
      <3> QED
        BY <1>3, <1>4, <2>1, <3>1
    <2>2. CASE mig.stage # "accept" /\ re.pending # NONE
      BY <1>3, <1>4, <2>2, <1>2 DEF OnlyCancels, Last, IndInv, LifeInv, Runs
    <2>3. CASE mig.stage # "accept" /\ re.pending = NONE
      <3>1. mig.stage = NONE
        BY <2>3 DEF IndInv, MigInv
      <3>2. st.life # 0 /\ st.life = Last
        BY <1>1, <2>3, <3>1 DEF IndInv, LifeInv, Live
      <3>3. l1 = lives
        BY <1>3, <2>3
      <3>4. CASE hit
        BY <1>4, <3>2, <3>4
      <3>5. CASE ~hit
        <4>1. ~st.open \/ lives[st.life].status # "running"
          BY <3>2, <3>3, <3>5
        <4>2. lives[st.life].status # "running"
          BY <4>1, <3>2 DEF IndInv, LifeInv, Runs
        <4> QED
          BY <1>4, <3>2, <3>3, <3>5, <4>2
      <3> QED
        BY <3>4, <3>5
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>6. \A j \in 1..Len(lives) : lives'[j].status # "running"
    BY <1>2, <1>4, <1>5 DEF OnlyCancels, IndInv, LifeInv, Runs, Last
  <1>7. /\ \A j \in 1..Len(lives) : WFSeq(lives'[j].journal)
        /\ Len(lives') >= 1
    BY <1>4, CancelsKeepLifeFacts
  <1>8. st' \in StRec /\ st'.life = st.life /\ st'.cur = st.cur /\ ~st'.open
    BY <1>1, <1>2 DEF StRec
  <1>9. Jn' = Jn
    BY <1>1, <1>2, <1>4, <1>8 DEF Jn, OnlyCancels
  <1>10. re' \in ReRec /\ re'.pending = NONE /\ re'.counted = re.counted
    BY <1>1, <1>2 DEF ReRec, CauseVals
  <1>11. cons' \in ConsRec /\ cons'.term = "Cancelled" /\ cons'.phase = "done"
         /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
    BY <1>1, <1>2 DEF ConsRec, Terms, Phases
  <1>12. cons.terms = 0
    BY <1>1 DEF IndInv, TermInv, Live
  <1>13. NoMig \in MigRec /\ NoMig.stage = NONE
    BY DEF NoMig, MigRec, NoRec, RecRec, CauseVals
  <1>14. TypeInv'
    BY <1>1, <1>2, <1>4, <1>7, <1>8, <1>9, <1>10, <1>11, <1>13
       DEF IndInv, TypeInv, OnlyCancels, WFSeq, WFEv
  <1>15. MigInv' /\ TermInv'
    BY <1>1, <1>2, <1>10, <1>11, <1>12, <1>13 DEF IndInv, MigInv, TermInv
  <1>16. LifeInv' /\ E3_NoOrphan'
    <2>1. lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
      BY <1>4 DEF OnlyCancels
    <2>2. DOMAIN lives' = 1..Len(lives)
      BY <2>1
    <2>3. \A j \in DOMAIN lives' : lives'[j].status # "running"
      BY <1>6, <2>2
    <2>4. st'.life # 0 /\ ~st'.open => lives'[st'.life].status # "running"
      BY <1>2, <1>6, <1>8
    <2>5. \A j \in 1..Len(lives') : lives'[j].status # "running"
      BY <2>1, <2>2, <2>3
    <2>6. cons'.term # NONE /\ mig'.stage = NONE /\ re'.pending = NONE
      BY <1>1, <1>10, <1>11, <1>13
    <2>7. LifeInv'
      BY <2>4, <2>5, <2>6 DEF LifeInv, Last, Runs
    <2>8. E3_NoOrphan'
      BY <2>3 DEF E3_NoOrphan
    <2> QED
      BY <2>7, <2>8
  <1> QED
    BY <1>14, <1>15, <1>16 DEF IndInv

LEMMA ExecStep ==
  ASSUME IndInv, Exec
  PROVE  IndInv'
  <1> DEFINE l1 == AbandonLives
             kept == IF DropRecord THEN {re.hasRec, FALSE} ELSE {re.hasRec}
             resume == Max2(re.resume, re.num)
             pending == re.pending
             scheduled == re.scheduled
  <1>1. /\ Live /\ cons.phase \in {"top", "mig"}
        /\ execs < MaxExecs
        /\ re.open
        /\ st.life # 0 \/ re.pending # NONE
        /\ \E withRecord \in kept :
              /\ lives' = l1
              /\ st' = IF pending # NONE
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
                        pending |-> pending,
                        resumed |-> scheduled, scheduled |-> scheduled,
                        pp |-> re.pp,
                        rep |-> re.rep,
                        open |-> TRUE]
              /\ adopted' = IF ~withRecord /\ adopted = 0 THEN Len(lives) ELSE adopted
        /\ mig' = NoMig
        /\ cons' = [cons EXCEPT !.phase = "top"]
        /\ execs' = execs + 1
        /\ UNCHANGED <<nextUnit, committed, ends, idles, spent>>
    BY DEF Exec, Dropping
  <1>2. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ st \in StRec /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ st.life \in 0..Len(lives) /\ st.cur \in 0..Len(Jn) /\ spent = re.counted
        /\ adopted \in Nat /\ execs \in Nat
    BY ConsumerStart DEF IndInv, TypeInv
  <1>3. PICK withRecord \in kept :
          /\ lives' = l1
          /\ st' = IF pending # NONE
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
                    pending |-> pending,
                    resumed |-> scheduled, scheduled |-> scheduled,
                    pp |-> re.pp,
                    rep |-> re.rep,
                    open |-> TRUE]
          /\ adopted' = IF ~withRecord /\ adopted = 0 THEN Len(lives) ELSE adopted
    BY <1>1
  <1>4. withRecord \in BOOLEAN
    BY <1>2 DEF ReRec
  <1>5. OnlyCancels(l1) /\ (mig.stage = "accept" => l1[Last].status # "running")
        /\ (mig.stage # "accept" => l1 = lives)
    BY AbandonFacts
  <1>6. /\ \A j \in 1..Len(lives') :
              lives'[j].status = "running" =>
                 /\ j = Len(lives')
                 /\ \A i \in 1..Len(lives'[j].journal) : ~Terminal(lives'[j].journal[i])
        /\ \A j \in 1..Len(lives) : WFSeq(lives'[j].journal)
        /\ Len(lives') >= 1
    BY <1>3, <1>5, CancelsKeepLifeFacts
  <1>7. pending # NONE => lives'[Last].status # "running"
    <2>1. CASE mig.stage = "accept"
      BY <1>3, <1>5, <2>1
    <2>2. CASE mig.stage # "accept"
      BY <1>3, <1>5, <2>2 DEF IndInv, LifeInv, Runs
    <2> QED
      BY <2>1, <2>2
  <1>8. pending = NONE => st.life # 0 /\ st.life = Last /\ mig.stage = NONE
    <2>1. pending = NONE => mig.stage = NONE
      BY DEF IndInv, MigInv
    <2> QED
      BY <1>1, <2>1 DEF IndInv, LifeInv, Live
  <1>9. /\ st' \in StRec /\ st'.open
        /\ st'.life \in 0..Len(lives)
        /\ st'.cur \in 0..Len(Jn')
        /\ (st'.life = 0 <=> pending # NONE)
        /\ (pending = NONE => st'.life = Last)
    <2>1. CASE pending # NONE
      <3>1. st' = [life |-> 0, cur |-> 0, open |-> TRUE, filed |-> TRUE, lastU |-> 0]
        BY <1>3, <2>1
      <3>2. Jn' = <<>>
        BY <3>1 DEF Jn
      <3>3. Len(lives) \in Nat
        BY DomainLives
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3, EmptySeq DEF StRec
    <2>2. CASE pending = NONE
      <3>1. Jn' = Jn
        BY <1>3, <1>5, <1>8, <2>2, <1>2 DEF Jn, OnlyCancels
      <3> QED
        BY <1>2, <1>3, <1>8, <2>2, <3>1 DEF StRec
    <2> QED
      BY <2>1, <2>2
  <1>10. re' \in ReRec /\ re'.pending = pending /\ re'.counted = re.counted
    BY <1>2, <1>3, <1>4, EmptySeq DEF ReRec, Max2
  <1>11. adopted' \in Nat
    BY <1>2, <1>3, LenProperties
  <1>12. cons' \in ConsRec /\ cons'.phase = "top" /\ cons'.term = cons.term
         /\ cons'.terms = cons.terms /\ cons'.migs = cons.migs
    BY <1>1, <1>2 DEF ConsRec, Phases
  <1>13. NoMig \in MigRec /\ NoMig.stage = NONE
    BY DEF NoMig, MigRec, NoRec, RecRec, CauseVals
  <1>14. TypeInv'
    BY <1>1, <1>2, <1>3, <1>5, <1>6, <1>9, <1>10, <1>11, <1>12, <1>13
       DEF IndInv, TypeInv, OnlyCancels, WFSeq, WFEv
  <1>15. MigInv'
    BY <1>1, <1>2, <1>10, <1>12, <1>13 DEF IndInv, MigInv
  <1>16. LifeInv'
    <2>1. Len(lives') = Len(lives)
      BY <1>3, <1>5 DEF OnlyCancels
    <2>2. mig'.stage = NONE /\ st'.open
      BY <1>1, <1>9, <1>13
    <2>3. st'.life # 0 /\ re'.pending = NONE => st'.life = Len(lives')
      BY <1>9, <1>10, <2>1 DEF Last
    <2>4. st'.life = 0 => re'.pending # NONE
      BY <1>9, <1>10
    <2>5. re'.pending # NONE => lives'[Len(lives')].status # "running"
      BY <1>7, <1>10, <2>1 DEF Last
    <2> QED
      BY <1>6, <2>2, <2>3, <2>4, <2>5 DEF LifeInv, Last, Runs
  <1>17. E3_NoOrphan'
    BY <1>1, <1>12 DEF E3_NoOrphan, Live
  <1> QED
    BY <1>12, <1>14, <1>15, <1>16, <1>17 DEF IndInv, TermInv

(***************************************************************************)
(* Every step keeps the invariant; the specification keeps it always.      *)
(***************************************************************************)

LEMMA StutterStep ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  BY DEF vars, IndInv, TypeInv, MigInv, TermInv, LifeInv, E3_NoOrphan, Jn, Last, Runs

LEMMA NextStep ==
  ASSUME IndInv, [Next]_vars
  PROVE  IndInv'
  BY EngineNextStep, PollTakeStep, PollEndedStep, PollWaitStep, MigStartStep, MigReadyStep,
     MigAcceptStep, BatchStep, FmtStep, IdleStep, CancelStep, ExecStep, StutterStep
     DEF Next, ConsumerStep

THEOREM Invariant == Spec => []IndInv
  <1>1. Init => IndInv
    BY InitInv
  <1>2. IndInv /\ [Next]_vars => IndInv'
    BY NextStep
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

THEOREM Safe ==
  Spec => [](/\ E2_NoMigratable /\ E2_OneTerminal
             /\ E3_OneServer /\ E3_NoOrphan
             /\ E6_MigrationBudget)
  BY Invariant, InvSafe, PTL

=============================================================================
