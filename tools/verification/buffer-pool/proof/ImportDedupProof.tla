------------------------- MODULE ImportDedupProof --------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `ImportDedup` (`core/src/buffer_pool/   *)
(* {mod,lends,take,pages,sessions}.rs`):                                   *)
(*     Spec => [](SessionScopedImportDedup /\ NoLeakOnClose)               *)
(* under `Design` (`Hazards = {}`) and arbitrary `Sessions`, `Owners`,     *)
(* `SrcBlocks`, `DstBlocks`.                                               *)
(***************************************************************************)
EXTENDS ImportDedupProps, TLAPS

ASSUME ImportDedupAssumptions ==
    /\ Hazards = {}
    /\ NONE \notin Sessions
    /\ NONE \notin DstBlocks
    /\ SrcOwner \in [SrcBlocks -> Sessions]

THEOREM InitInv == Init => ImportDedupIndInv
  BY ImportDedupAssumptions
  DEF Init, ImportDedupIndInv, TypeOK, SessionScopedImportDedup,
      NoCachePollution, CompletedOnly, DedupInjective, NoLeakOnClose,
      InflightBlocks

THEOREM StepInv == ImportDedupIndInv /\ [Next]_vars => ImportDedupIndInv'
  <1> SUFFICES ASSUME ImportDedupIndInv, [Next]_vars PROVE ImportDedupIndInv' OBVIOUS
  <1>1. CASE UNCHANGED vars
    BY <1>1 DEF vars, ImportDedupIndInv, TypeOK, SessionScopedImportDedup,
                NoCachePollution, CompletedOnly, DedupInjective, NoLeakOnClose,
                InflightBlocks
  <1>2. CASE \E dst \in Sessions, o \in Owners, src \in SrcBlocks :
             StartImportHit(dst, o, src)
    <2> PICK dst \in Sessions, o \in Owners, src \in SrcBlocks :
          StartImportHit(dst, o, src) BY <1>2
    <2>1. ~On("CrossSessionDedupLeak") BY ImportDedupAssumptions DEF On
    <2>2. PICK lookupSess \in Sessions :
            /\ lookupSess = dst
            /\ imported[<<lookupSess, src>>] # NONE
            /\ LET d == imported[<<lookupSess, src>>]
               IN pinnedBy' = [pinnedBy EXCEPT ![d] = @ \cup {<<dst, o>>}]
      BY <2>1 DEF StartImportHit
    <2> DEFINE d0 == imported[<<dst, src>>]
    <2>3. d0 \in DstBlocks /\ dstOwner[d0] = dst /\ d0 \notin InflightBlocks
      BY <2>2, ImportDedupAssumptions
      DEF ImportDedupIndInv, TypeOK, SessionScopedImportDedup, CompletedOnly
    <2>4. TypeOK'
      BY <2>2, <2>3 DEF StartImportHit, ImportDedupIndInv, TypeOK
    <2>5. SessionScopedImportDedup'
      <3>1. NoCachePollution' /\ CompletedOnly' /\ DedupInjective'
        BY DEF StartImportHit, ImportDedupIndInv, SessionScopedImportDedup,
               NoCachePollution, CompletedOnly, DedupInjective, InflightBlocks
      <3>2. \A p \in Sessions \X SrcBlocks :
              imported'[p] # NONE => p[1] \in open' /\ dstOwner'[imported'[p]] = p[1]
        BY DEF StartImportHit, ImportDedupIndInv, SessionScopedImportDedup
      <3>3. \A d \in DstBlocks : \A x \in pinnedBy'[d] :
              x[1] \in open' /\ dstOwner'[d] = x[1] /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
        <4> SUFFICES ASSUME NEW d \in DstBlocks, NEW x \in pinnedBy'[d]
                     PROVE  x[1] \in open' /\ dstOwner'[d] = x[1]
                            /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
          OBVIOUS
        <4>1. CASE d = d0 /\ x = <<dst, o>>
          BY <2>2, <2>3, <4>1 DEF StartImportHit
        <4>2. CASE ~(d = d0 /\ x = <<dst, o>>)
          <5>1. x \in pinnedBy[d] BY <2>2, <2>3, <4>2 DEF ImportDedupIndInv, TypeOK
          <5> QED BY <5>1 DEF StartImportHit, ImportDedupIndInv, SessionScopedImportDedup
        <4> QED BY <4>1, <4>2
      <3> QED BY <3>1, <3>2, <3>3 DEF SessionScopedImportDedup
    <2>6. NoLeakOnClose'
      BY DEF StartImportHit, ImportDedupIndInv, NoLeakOnClose
    <2>7. \A t \in inflight' : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {}
      <3> SUFFICES ASSUME NEW t \in inflight PROVE t.dst \in open /\ dstOwner[t.blk] = t.dst /\ pinnedBy'[t.blk] = {}
        BY DEF StartImportHit
      <3>1. t.blk \in InflightBlocks /\ t.blk \in DstBlocks /\ t.blk # d0
        BY <2>3 DEF ImportDedupIndInv, TypeOK, AllTasks, InflightBlocks
      <3> QED BY <2>2, <2>3, <3>1 DEF ImportDedupIndInv, TypeOK
    <2> QED BY <2>4, <2>5, <2>6, <2>7 DEF StartImportHit, ImportDedupIndInv
  <1>3. CASE \E dst \in Sessions, o \in Owners, src \in SrcBlocks, d \in DstBlocks :
             StartImportMiss(dst, o, src, d)
    <2> PICK dst \in Sessions, o \in Owners, src \in SrcBlocks, d \in DstBlocks :
          StartImportMiss(dst, o, src, d) BY <1>3
    <2>1. ~On("UnfinishedImportDedup") BY ImportDedupAssumptions DEF On
    <2>2. imported' = imported BY <2>1 DEF StartImportMiss
    <2>3. \A p \in Sessions \X SrcBlocks : imported[p] # d
      BY ImportDedupAssumptions DEF StartImportMiss, ImportDedupIndInv, SessionScopedImportDedup
    <2>4. pinnedBy[d] = {}
      BY ImportDedupAssumptions DEF StartImportMiss, ImportDedupIndInv, TypeOK, SessionScopedImportDedup
    <2>5. TypeOK'
      BY <2>2 DEF StartImportMiss, ImportDedupIndInv, TypeOK, AllTasks
    <2>6. SessionScopedImportDedup'
      BY <2>2, <2>3, <2>4, ImportDedupAssumptions
      DEF StartImportMiss, ImportDedupIndInv, TypeOK, SessionScopedImportDedup,
          NoCachePollution, CompletedOnly, DedupInjective, InflightBlocks
    <2>7. NoLeakOnClose'
      BY <2>2 DEF StartImportMiss, ImportDedupIndInv, TypeOK, NoLeakOnClose
    <2>8. (\A t \in inflight' : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {})
          /\ (\A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2)
          /\ (\A b \in DstBlocks : dstOwner'[b] # NONE =>
                (\E t \in inflight' : t.blk = b) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = b))
      BY <2>2, <2>4, ImportDedupAssumptions
      DEF StartImportMiss, ImportDedupIndInv, TypeOK, InflightBlocks, AllTasks
    <2> QED BY <2>5, <2>6, <2>7, <2>8 DEF ImportDedupIndInv
  <1>4. CASE \E t \in inflight, ok \in BOOLEAN : FinishImport(t, ok)
    <2> PICK t \in inflight, ok \in BOOLEAN : FinishImport(t, ok) BY <1>4
    <2>0. t \in AllTasks /\ t.dst \in open /\ dstOwner[t.blk] = t.dst /\ pinnedBy[t.blk] = {}
          /\ (\A t2 \in inflight : t2.blk = t.blk => t2 = t)
          /\ (\A p \in Sessions \X SrcBlocks : imported[p] # t.blk)
      BY ImportDedupAssumptions DEF ImportDedupIndInv, TypeOK, AllTasks, SessionScopedImportDedup, CompletedOnly, InflightBlocks
    <2>1. t.blk \notin InflightBlocks' /\ InflightBlocks' \subseteq InflightBlocks
      BY <2>0 DEF FinishImport, InflightBlocks
    <2>2. CASE ok /\ t.dst \in open /\ imported[<<t.dst, t.src>>] = NONE
      <3>1. imported' = [imported EXCEPT ![<<t.dst, t.src>>] = t.blk]
            /\ pinnedBy' = [pinnedBy EXCEPT ![t.blk] = @ \cup {<<t.dst, t.owner>>}]
            /\ dstOwner' = dstOwner
        BY <2>2 DEF FinishImport
      <3>2. TypeOK'
        BY <2>0, <3>1 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
      <3>3. SessionScopedImportDedup'
        <4>1. NoCachePollution' BY DEF FinishImport, ImportDedupIndInv, SessionScopedImportDedup, NoCachePollution
        <4>2. CompletedOnly'
          BY <2>0, <2>1, <3>1 DEF ImportDedupIndInv, TypeOK, SessionScopedImportDedup, CompletedOnly, AllTasks
        <4>3. DedupInjective'
          BY <2>0, <3>1 DEF ImportDedupIndInv, TypeOK, SessionScopedImportDedup, DedupInjective, AllTasks
        <4>4. \A p \in Sessions \X SrcBlocks :
                imported'[p] # NONE => p[1] \in open' /\ dstOwner'[imported'[p]] = p[1]
          BY <2>0, <3>1 DEF FinishImport, ImportDedupIndInv, TypeOK, SessionScopedImportDedup, AllTasks
        <4>5. \A d \in DstBlocks : \A x \in pinnedBy'[d] :
                x[1] \in open' /\ dstOwner'[d] = x[1] /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
          <5> SUFFICES ASSUME NEW d \in DstBlocks, NEW x \in pinnedBy'[d]
                       PROVE  x[1] \in open' /\ dstOwner'[d] = x[1]
                              /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
            OBVIOUS
          <5>1. CASE d = t.blk /\ x = <<t.dst, t.owner>>
            BY <2>0, <3>1, <5>1 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
          <5>2. CASE ~(d = t.blk /\ x = <<t.dst, t.owner>>)
            <6>1. x \in pinnedBy[d] BY <2>0, <3>1, <5>2 DEF ImportDedupIndInv, TypeOK, AllTasks
            <6>2. PICK s2 \in SrcBlocks : imported[<<x[1], s2>>] = d
              BY <6>1 DEF ImportDedupIndInv, SessionScopedImportDedup
            <6>3. <<x[1], s2>> # <<t.dst, t.src>> BY <2>2, <6>2, ImportDedupAssumptions
            <6>4. imported'[<<x[1], s2>>] = d BY <3>1, <6>2, <6>3 DEF ImportDedupIndInv, TypeOK
            <6> QED BY <3>1, <6>1, <6>4 DEF FinishImport, ImportDedupIndInv, SessionScopedImportDedup
          <5> QED BY <5>1, <5>2
        <4> QED BY <4>1, <4>2, <4>3, <4>4, <4>5 DEF SessionScopedImportDedup
      <3>4. NoLeakOnClose'
        BY <2>0, <3>1 DEF FinishImport, ImportDedupIndInv, TypeOK, NoLeakOnClose, AllTasks
      <3>5. (\A t2 \in inflight' : t2.dst \in open' /\ dstOwner'[t2.blk] = t2.dst /\ pinnedBy'[t2.blk] = {})
            /\ (\A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2)
            /\ (\A d \in DstBlocks : dstOwner'[d] # NONE =>
                  (\E t2 \in inflight' : t2.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d))
        <4>1. \A t2 \in inflight' : t2.blk # t.blk BY <2>0 DEF FinishImport
        <4>2. \A t2 \in inflight' : t2.dst \in open' /\ dstOwner'[t2.blk] = t2.dst /\ pinnedBy'[t2.blk] = {}
          BY <3>1, <4>1 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
        <4>3. \A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2
          BY DEF FinishImport, ImportDedupIndInv
        <4>4. \A d \in DstBlocks : dstOwner'[d] # NONE =>
                (\E t2 \in inflight' : t2.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d)
          <5> SUFFICES ASSUME NEW d \in DstBlocks, dstOwner'[d] # NONE
                       PROVE  (\E t2 \in inflight' : t2.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d)
            OBVIOUS
          <5>1. CASE d = t.blk
            BY <2>0, <3>1, <5>1 DEF ImportDedupIndInv, TypeOK, AllTasks
          <5>2. CASE d # t.blk
            <6>1. (\E t2 \in inflight : t2.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported[p] = d)
              BY <3>1 DEF ImportDedupIndInv
            <6>2. (\E t2 \in inflight : t2.blk = d) => (\E t2 \in inflight' : t2.blk = d)
              BY <5>2 DEF FinishImport
            <6>3. (\E p \in Sessions \X SrcBlocks : imported[p] = d) =>
                  (\E p \in Sessions \X SrcBlocks : imported'[p] = d)
              BY <2>2, <3>1, ImportDedupAssumptions DEF ImportDedupIndInv, TypeOK
            <6> QED BY <6>1, <6>2, <6>3
          <5> QED BY <5>1, <5>2
        <4> QED BY <4>2, <4>3, <4>4
      <3> QED BY <3>2, <3>3, <3>4, <3>5 DEF ImportDedupIndInv
    <2>3. CASE ok /\ t.dst \in open /\ imported[<<t.dst, t.src>>] # NONE
      <3> DEFINE ex == imported[<<t.dst, t.src>>]
      <3>0. ex \in DstBlocks /\ ex # t.blk /\ dstOwner[ex] = t.dst /\ ex \notin InflightBlocks
        BY <2>0, <2>3, ImportDedupAssumptions
        DEF ImportDedupIndInv, TypeOK, SessionScopedImportDedup, CompletedOnly, AllTasks
      <3>1. pinnedBy' = [pinnedBy EXCEPT ![ex] = @ \cup {<<t.dst, t.owner>>}]
            /\ dstOwner' = [dstOwner EXCEPT ![t.blk] = NONE]
            /\ imported' = imported
        BY <2>3, <3>0 DEF FinishImport
      <3>2. TypeOK'
        BY <2>0, <3>0, <3>1 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
      <3>3. SessionScopedImportDedup'
        <4>1. NoCachePollution' /\ CompletedOnly' /\ DedupInjective'
          BY <2>1, <3>1 DEF FinishImport, ImportDedupIndInv, SessionScopedImportDedup,
                            NoCachePollution, CompletedOnly, DedupInjective
        <4>2. \A p \in Sessions \X SrcBlocks :
                imported'[p] # NONE => p[1] \in open' /\ dstOwner'[imported'[p]] = p[1]
          BY <2>0, <3>1 DEF FinishImport, ImportDedupIndInv, TypeOK, SessionScopedImportDedup
        <4>3. \A d \in DstBlocks : \A x \in pinnedBy'[d] :
                x[1] \in open' /\ dstOwner'[d] = x[1] /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
          <5> SUFFICES ASSUME NEW d \in DstBlocks, NEW x \in pinnedBy'[d]
                       PROVE  x[1] \in open' /\ dstOwner'[d] = x[1]
                              /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
            OBVIOUS
          <5>1. CASE d = ex /\ x = <<t.dst, t.owner>>
            BY <2>0, <2>3, <3>0, <3>1, <5>1 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
          <5>2. CASE ~(d = ex /\ x = <<t.dst, t.owner>>)
            <6>1. x \in pinnedBy[d] BY <3>0, <3>1, <5>2 DEF ImportDedupIndInv, TypeOK
            <6>2. d # t.blk BY <2>0, <6>1
            <6> QED BY <3>1, <6>1, <6>2 DEF FinishImport, ImportDedupIndInv, TypeOK, SessionScopedImportDedup
          <5> QED BY <5>1, <5>2
        <4> QED BY <4>1, <4>2, <4>3 DEF SessionScopedImportDedup
      <3>4. NoLeakOnClose'
        BY <3>1, ImportDedupAssumptions DEF FinishImport, ImportDedupIndInv, TypeOK, NoLeakOnClose
      <3>5. (\A t2 \in inflight' : t2.dst \in open' /\ dstOwner'[t2.blk] = t2.dst /\ pinnedBy'[t2.blk] = {})
            /\ (\A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2)
            /\ (\A d \in DstBlocks : dstOwner'[d] # NONE =>
                  (\E t2 \in inflight' : t2.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d))
        <4>1. \A t2 \in inflight' : t2.blk # t.blk /\ t2.blk # ex
          BY <2>0, <3>0 DEF FinishImport, InflightBlocks
        <4>2. \A d \in DstBlocks : dstOwner'[d] # NONE => d # t.blk /\ dstOwner[d] # NONE
          BY <3>1 DEF ImportDedupIndInv, TypeOK
        <4> QED BY <2>0, <3>1, <4>1, <4>2 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
      <3> QED BY <3>2, <3>3, <3>4, <3>5 DEF ImportDedupIndInv
    <2>4. CASE ~(ok /\ t.dst \in open)
      <3>1. dstOwner' = [dstOwner EXCEPT ![t.blk] = NONE]
            /\ imported' = imported /\ pinnedBy' = pinnedBy
        BY <2>0, <2>4 DEF FinishImport
      <3>2. TypeOK' BY <2>0, <3>1 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
      <3>3. SessionScopedImportDedup'
        BY <2>0, <2>1, <3>1
        DEF FinishImport, ImportDedupIndInv, TypeOK, SessionScopedImportDedup,
            NoCachePollution, CompletedOnly, DedupInjective
      <3>4. NoLeakOnClose'
        BY <3>1, ImportDedupAssumptions DEF FinishImport, ImportDedupIndInv, TypeOK, NoLeakOnClose
      <3>5. (\A t2 \in inflight' : t2.dst \in open' /\ dstOwner'[t2.blk] = t2.dst /\ pinnedBy'[t2.blk] = {})
            /\ (\A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2)
            /\ (\A d \in DstBlocks : dstOwner'[d] # NONE =>
                  (\E t2 \in inflight' : t2.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d))
        <4>1. \A t2 \in inflight' : t2.blk # t.blk BY <2>0 DEF FinishImport
        <4>2. \A d \in DstBlocks : dstOwner'[d] # NONE => d # t.blk /\ dstOwner[d] # NONE
          BY <3>1 DEF ImportDedupIndInv, TypeOK
        <4> QED BY <2>0, <3>1, <4>1, <4>2 DEF FinishImport, ImportDedupIndInv, TypeOK, AllTasks
      <3> QED BY <3>2, <3>3, <3>4, <3>5 DEF ImportDedupIndInv
    <2> QED BY <2>2, <2>3, <2>4
  <1>5. CASE \E dst \in Sessions, o1, o2 \in Owners, d \in DstBlocks :
             TakeAdopt(dst, o1, o2, d)
    <2> PICK dst \in Sessions, o1, o2 \in Owners, d \in DstBlocks :
          TakeAdopt(dst, o1, o2, d) BY <1>5
    <2>1. dstOwner[d] = dst /\ d \notin InflightBlocks
      BY ImportDedupAssumptions DEF TakeAdopt, ImportDedupIndInv, TypeOK, SessionScopedImportDedup, CompletedOnly
    <2>2. TypeOK' BY DEF TakeAdopt, ImportDedupIndInv, TypeOK
    <2>3. SessionScopedImportDedup'
      <3>1. \A b \in DstBlocks : \A x \in pinnedBy'[b] :
              x[1] \in open' /\ dstOwner'[b] = x[1] /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = b)
        <4> SUFFICES ASSUME NEW b \in DstBlocks, NEW x \in pinnedBy'[b]
                     PROVE  x[1] \in open' /\ dstOwner'[b] = x[1]
                            /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = b)
          OBVIOUS
        <4>1. CASE b = d /\ x = <<dst, o2>>
          BY <2>1, <4>1 DEF TakeAdopt
        <4>2. CASE ~(b = d /\ x = <<dst, o2>>)
          <5>1. x \in pinnedBy[b] BY <4>2 DEF TakeAdopt, ImportDedupIndInv, TypeOK
          <5> QED BY <5>1 DEF TakeAdopt, ImportDedupIndInv, SessionScopedImportDedup
        <4> QED BY <4>1, <4>2
      <3> QED BY <3>1 DEF TakeAdopt, ImportDedupIndInv, SessionScopedImportDedup,
                          NoCachePollution, CompletedOnly, DedupInjective, InflightBlocks
    <2>4. \A t \in inflight' : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {}
      <3> SUFFICES ASSUME NEW t \in inflight PROVE pinnedBy'[t.blk] = {} BY DEF TakeAdopt, ImportDedupIndInv
      <3>1. t.blk # d BY <2>1 DEF InflightBlocks
      <3> QED BY <3>1 DEF TakeAdopt, ImportDedupIndInv, TypeOK, AllTasks
    <2> QED BY <2>2, <2>3, <2>4 DEF TakeAdopt, ImportDedupIndInv, NoLeakOnClose
  <1>6. CASE \E dst \in Sessions, o \in Owners : DetachOwner(dst, o)
    <2> PICK dst \in Sessions, o \in Owners : DetachOwner(dst, o) BY <1>6
    <2>1. TypeOK'
      BY ImportDedupAssumptions DEF DetachOwner, ImportDedupIndInv, TypeOK
    <2>2. \A p \in Sessions \X SrcBlocks :
            imported'[p] # NONE => imported'[p] = imported[p] /\ dstOwner'[imported'[p]] = dstOwner[imported[p]]
      BY ImportDedupAssumptions
      DEF DetachOwner, ImportDedupIndInv, TypeOK, SessionScopedImportDedup, DedupInjective
    <2>3. \A d \in DstBlocks :
            pinnedBy'[d] # {} =>
              dstOwner'[d] = dstOwner[d] /\ (\A p \in Sessions \X SrcBlocks : imported[p] = d => imported'[p] = d)
      BY DEF DetachOwner
    <2>4. SessionScopedImportDedup'
      <3>1. NoCachePollution' /\ CompletedOnly' /\ DedupInjective'
        BY <2>2 DEF DetachOwner, ImportDedupIndInv, SessionScopedImportDedup,
                    NoCachePollution, CompletedOnly, DedupInjective, InflightBlocks
      <3>2. \A p \in Sessions \X SrcBlocks :
              imported'[p] # NONE => p[1] \in open' /\ dstOwner'[imported'[p]] = p[1]
        BY <2>2 DEF DetachOwner, ImportDedupIndInv, SessionScopedImportDedup
      <3>3. \A d \in DstBlocks : \A x \in pinnedBy'[d] :
              x[1] \in open' /\ dstOwner'[d] = x[1] /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
        BY <2>3 DEF DetachOwner, ImportDedupIndInv, TypeOK, SessionScopedImportDedup
      <3> QED BY <3>1, <3>2, <3>3 DEF SessionScopedImportDedup
    <2>5. NoLeakOnClose'
      BY <2>2, ImportDedupAssumptions DEF DetachOwner, ImportDedupIndInv, TypeOK, NoLeakOnClose
    <2>6. (\A t \in inflight' : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {})
          /\ (\A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2)
          /\ (\A d \in DstBlocks : dstOwner'[d] # NONE =>
                (\E t \in inflight' : t.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d))
      <3>1. \A t \in inflight : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {}
        BY ImportDedupAssumptions DEF DetachOwner, ImportDedupIndInv, TypeOK, AllTasks, InflightBlocks
      <3>2. \A d \in DstBlocks : dstOwner'[d] # NONE =>
              (\E t \in inflight' : t.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d)
        BY ImportDedupAssumptions DEF DetachOwner, ImportDedupIndInv, TypeOK, SessionScopedImportDedup, InflightBlocks
      <3> QED BY <3>1, <3>2 DEF DetachOwner, ImportDedupIndInv
    <2> QED BY <2>1, <2>4, <2>5, <2>6 DEF ImportDedupIndInv
  <1>7. CASE \E dst \in Sessions, src \in SrcBlocks : EvictPast(dst, src)
    <2> PICK dst \in Sessions, src \in SrcBlocks : EvictPast(dst, src) BY <1>7
    <2> DEFINE d0 == imported[<<dst, src>>]
    <2>1. d0 \in DstBlocks /\ d0 \notin InflightBlocks /\ pinnedBy[d0] = {}
          /\ \A p \in Sessions \X SrcBlocks : p # <<dst, src>> => imported[p] # d0
      BY DEF EvictPast, ImportDedupIndInv, TypeOK, SessionScopedImportDedup, DedupInjective
    <2>2. TypeOK'
      BY <2>1 DEF EvictPast, ImportDedupIndInv, TypeOK
    <2>3. SessionScopedImportDedup'
      BY <2>1, ImportDedupAssumptions
      DEF EvictPast, ImportDedupIndInv, TypeOK, SessionScopedImportDedup,
          NoCachePollution, CompletedOnly, DedupInjective, InflightBlocks
    <2>4. NoLeakOnClose'
      BY <2>1, ImportDedupAssumptions DEF EvictPast, ImportDedupIndInv, TypeOK, NoLeakOnClose
    <2>5. (\A t \in inflight' : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {})
          /\ (\A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2)
          /\ (\A d \in DstBlocks : dstOwner'[d] # NONE =>
                (\E t \in inflight' : t.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d))
      BY <2>1, ImportDedupAssumptions DEF EvictPast, ImportDedupIndInv, TypeOK, AllTasks, InflightBlocks
    <2> QED BY <2>2, <2>3, <2>4, <2>5 DEF ImportDedupIndInv
  <1>8. CASE \E s \in Sessions : CloseSession(s)
    <2> PICK s \in Sessions : CloseSession(s) BY <1>8
    <2>0. ~On("LeakedImportDedupOnClose") BY ImportDedupAssumptions DEF On
    <2>1. TypeOK'
      BY <2>0, ImportDedupAssumptions DEF CloseSession, ImportDedupIndInv, TypeOK
    <2>2. \A src \in SrcBlocks : imported'[<<s, src>>] = NONE
      BY <2>0, ImportDedupAssumptions DEF CloseSession
    <2>3. \A d \in DstBlocks : dstOwner'[d] # s
      <3> SUFFICES ASSUME NEW d \in DstBlocks, dstOwner[d] = s PROVE dstOwner'[d] = NONE
        BY ImportDedupAssumptions DEF CloseSession
      <3>1. \A x \in pinnedBy'[d] : x[1] # s BY DEF CloseSession
      <3>2. pinnedBy'[d] = {}
        BY <3>1 DEF CloseSession, ImportDedupIndInv, SessionScopedImportDedup
      <3>3. d \notin InflightBlocks
        BY DEF CloseSession, ImportDedupIndInv, InflightBlocks
      <3>4. ~\E p \in Sessions \X SrcBlocks : imported'[p] = d
        <4> SUFFICES ASSUME NEW p \in Sessions \X SrcBlocks, imported'[p] = d PROVE FALSE OBVIOUS
        <4>1. imported[p] = d /\ p[1] # s
          BY <2>2, ImportDedupAssumptions DEF CloseSession
        <4>2. dstOwner[d] = p[1]
          BY <4>1, ImportDedupAssumptions DEF ImportDedupIndInv, SessionScopedImportDedup
        <4> QED BY <4>1, <4>2
      <3> QED BY <3>2, <3>3, <3>4, ImportDedupAssumptions DEF CloseSession
    <2>4. \A p \in Sessions \X SrcBlocks :
            imported'[p] # NONE => imported'[p] = imported[p] /\ p[1] \in open' /\ dstOwner'[imported'[p]] = p[1]
      BY <2>2, ImportDedupAssumptions
      DEF CloseSession, ImportDedupIndInv, TypeOK, SessionScopedImportDedup
    <2>5. SessionScopedImportDedup'
      <3>1. NoCachePollution' /\ CompletedOnly' /\ DedupInjective'
        BY <2>4 DEF CloseSession, ImportDedupIndInv, SessionScopedImportDedup,
                    NoCachePollution, CompletedOnly, DedupInjective, InflightBlocks
      <3>2. \A d \in DstBlocks : \A x \in pinnedBy'[d] :
              x[1] \in open' /\ dstOwner'[d] = x[1] /\ (\E s2 \in SrcBlocks : imported'[<<x[1], s2>>] = d)
        BY <2>0, ImportDedupAssumptions
        DEF CloseSession, ImportDedupIndInv, TypeOK, SessionScopedImportDedup
      <3> QED BY <2>4, <3>1, <3>2 DEF SessionScopedImportDedup
    <2>6. NoLeakOnClose'
      BY <2>2, <2>3, <2>4, ImportDedupAssumptions
      DEF CloseSession, ImportDedupIndInv, NoLeakOnClose
    <2>7. (\A t \in inflight' : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {})
          /\ (\A t1, t2 \in inflight' : t1.blk = t2.blk => t1 = t2)
          /\ (\A d \in DstBlocks : dstOwner'[d] # NONE =>
                (\E t \in inflight' : t.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d))
      <3>1. \A t \in inflight : t.dst \in open' /\ dstOwner'[t.blk] = t.dst /\ pinnedBy'[t.blk] = {}
        BY ImportDedupAssumptions DEF CloseSession, ImportDedupIndInv, TypeOK, AllTasks, InflightBlocks
      <3>2. \A d \in DstBlocks : dstOwner'[d] # NONE =>
              (\E t \in inflight' : t.blk = d) \/ (\E p \in Sessions \X SrcBlocks : imported'[p] = d)
        BY <2>5, ImportDedupAssumptions DEF CloseSession, ImportDedupIndInv, SessionScopedImportDedup, InflightBlocks
      <3> QED BY <3>1, <3>2 DEF CloseSession, ImportDedupIndInv
    <2> QED BY <2>1, <2>5, <2>6, <2>7 DEF ImportDedupIndInv
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF Next

THEOREM ImportDedupSafe == Spec => [](SessionScopedImportDedup /\ NoLeakOnClose)
  <1>1. Spec => []ImportDedupIndInv BY InitInv, StepInv, PTL DEF Spec
  <1>2. ImportDedupIndInv => (SessionScopedImportDedup /\ NoLeakOnClose) BY DEF ImportDedupIndInv
  <1> QED BY <1>1, <1>2, PTL

=============================================================================
