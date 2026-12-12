------------------------------ MODULE KvExecutor -----------------------------
(***************************************************************************)
(* The executor of one worker group, as the buffer pool model takes it:    *)
(* the group's ranks, the jobs the scheduler hands them, and the group's   *)
(* `completed` word. It is run by the parties of                           *)
(* core/src/executor.rs, which the engine's route, worker thread *)
(* and `Sequences` run: the `Sequencer` (the group's batch numbers,        *)
(* `nbatch`), one `Rank` per rank (the last job it launched, `launched`,   *)
(* the jobs still open and the number up to which they ended, `done`),     *)
(* `merge` (a release's stamp over the ranks) and the `Word` (each         *)
(* reporter's ended number, `ended`, and the group's word). Its guarantees *)
(* are the buffer pool model's assumptions A1 to A4                        *)
(* (../buffer-pool/README.md).                                             *)
(*                                                                         *)
(* Every job goes to every rank (`Route`'s lock). The table jobs go in one  *)
(* order: a completion to map, which writes a position's entry into the    *)
(* rank's device block table, and a request to stamp, which removes the    *)
(* entry and is stamped with the number of the last batch the rank had     *)
(* launched. The batches are numbered from 1 in the order handed, each     *)
(* with the number of table jobs it reads the tables behind. A rank        *)
(* applies the table jobs in their order and launches the batches in       *)
(* theirs, and interleaves the two as it finds time: it launches a batch   *)
(* once it applied the table jobs the batch reads the tables behind, and   *)
(* it applies a request to stamp once it launched the last batch handed    *)
(* before the request. A batch reads the entries of its rank's table when  *)
(* it is launched. A job of several turns ends after jobs launched behind  *)
(* it, so a rank's batches end in any order; once a batch ended, the rank  *)
(* states a number below every batch still open, and reports it. The       *)
(* group's word is the smallest ended number over its ranks, written under *)
(* a lock so that it only rises. A request is submitted with the largest   *)
(* stamp over the ranks, once every rank applied it.                       *)
(*                                                                         *)
(* Its neighbours: a scheduler that allocates a position's block, releases *)
(* it, and hands batches in any order (A1's half of the scheduler, a       *)
(* completion handed before any request naming its entry, is the order in *)
(* which the scheduler hands them, which `KvScheduler`'s S1 checks), and a *)
(* buffer pool that frees a released block once the word reaches its      *)
(* stamp (R3) and allocates a free unit to a position. Each hazard of a    *)
(* way the workers could be built is switched on by its name in `Hazards`. *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    Ranks,      \* the group's ranks
    Positions,  \* the positions of one owner's table
    Units,      \* the units of the group's region
    MaxBatch,   \* the batches the scheduler hands (a bound of the model)
    MaxJobs,    \* the jobs it hands in all (a bound of the model)
    Hazards     \* the hazards switched on, by name

None == "none"
On(h) == h \in Hazards

VARIABLES
    free,       \* the pool's free units
    owner,      \* [Positions -> Units \cup {None}]: the pool's entry of each position
    pending,    \* requests submitted to the pool and not taken: [p, u, s]
    tables,     \* the table jobs handed, in order: every rank applies them in this order
    needs,      \* per batch handed, by its number: the table jobs it reads the tables behind
    nbatch,     \* the number of the last batch handed
    applied,    \* [Ranks -> Nat]: the table jobs each rank has applied
    tbl,        \* [Ranks -> [Positions -> Units \cup {None}]]: each rank's device block table
    launched,   \* [Ranks -> Nat]: the last batch each rank launched
    running,    \* [Ranks -> SUBSET [n, reads]]: the batches on each rank's stream
    done,       \* [Ranks -> Nat]: the number up to which every batch each rank launched ended
    ended,      \* [Ranks -> Nat]: the number each rank last reported to the word
    stamps,     \* [Nat -> [Ranks -> Nat \cup {-1}]]: each stamp job's stamp per rank, -1 before
    releasing,  \* the positions whose release is handed and not yet taken by the pool
    sent,       \* the stamp jobs whose request was submitted to the pool
    word        \* the group's `completed` word

vars == <<free, owner, pending, tables, needs, nbatch, applied, tbl, launched, running, done,
          ended, stamps, releasing, sent, word>>

Min(S) == CHOOSE x \in S : \A y \in S : x <= y
Max(S) == CHOOSE x \in S : \A y \in S : x >= y

Init ==
    /\ free = Units
    /\ owner = [p \in Positions |-> None]
    /\ pending = {}
    /\ tables = <<>>
    /\ needs = <<>>
    /\ nbatch = 0
    /\ applied = [r \in Ranks |-> 0]
    /\ tbl = [r \in Ranks |-> [p \in Positions |-> None]]
    /\ launched = [r \in Ranks |-> 0]
    /\ running = [r \in Ranks |-> {}]
    /\ done = [r \in Ranks |-> 0]
    /\ ended = [r \in Ranks |-> 0]
    /\ stamps = <<>>
    /\ releasing = {}
    /\ sent = {}
    /\ word = 0

Room == Len(tables) + nbatch < MaxJobs
Hand(j) == tables' = Append(tables, j)

-----------------------------------------------------------------------------
(* The scheduler and the buffer pool.                                      *)

(* The pool allocates a free unit to a free position, and the scheduler    *)
(* hands the completion to map to the group.                               *)
Allocate(p, u) ==
    /\ Room
    /\ owner[p] = None /\ u \in free
    /\ free' = free \ {u}
    /\ owner' = [owner EXCEPT ![p] = u]
    /\ Hand([k |-> "map", p |-> p, u |-> u, id |-> 0, after |-> 0])
    /\ UNCHANGED <<pending, needs, nbatch, applied, tbl, launched, running, done, ended, stamps,
                   releasing, sent, word>>

(* The scheduler releases a position's block: the request goes to every   *)
(* rank to stamp, behind the last batch handed. It hands no second request *)
(* for an entry under way.                                                 *)
Release(p) ==
    /\ Room
    /\ owner[p] # None /\ p \notin releasing
    /\ Hand([k |-> "stamp", p |-> p, u |-> owner[p], id |-> Len(stamps) + 1, after |-> nbatch])
    /\ stamps' = Append(stamps, [r \in Ranks |-> -1])
    /\ releasing' = releasing \cup {p}
    /\ UNCHANGED <<free, owner, pending, needs, nbatch, applied, tbl, launched, running, done,
                   ended, sent, word>>

(* The scheduler hands a batch, numbered next, which reads the tables      *)
(* behind `need` of the table jobs handed: the last that gave an entry it  *)
(* reads, and the last request to stamp.                                   *)
Batch(need) ==
    /\ Room /\ nbatch < MaxBatch
    /\ need \in 0 .. Len(tables)
    /\ nbatch' = nbatch + 1
    /\ needs' = Append(needs, need)
    /\ UNCHANGED <<free, owner, pending, tables, applied, tbl, launched, running, done, ended,
                   stamps, releasing, sent, word>>

(* Every rank applied a stamp job: the request goes to the pool with the   *)
(* largest stamp over the ranks.                                           *)
Submit(i) ==
    /\ tables[i].k = "stamp"
    /\ tables[i].id \notin sent
    /\ \A r \in Ranks : stamps[tables[i].id][r] >= 0
    /\ sent' = sent \cup {tables[i].id}
    /\ pending' = pending \cup
         {[p |-> tables[i].p, u |-> tables[i].u,
           s |-> Max({stamps[tables[i].id][r] : r \in Ranks})]}
    /\ UNCHANGED <<free, owner, tables, needs, nbatch, applied, tbl, launched, running, done,
                   ended, stamps, releasing, word>>

(* R3: the pool takes a release once the word reached its stamp, and the   *)
(* unit is free again.                                                     *)
Take(q) ==
    /\ q \in pending /\ word >= q.s
    /\ pending' = pending \ {q}
    /\ owner' = [owner EXCEPT ![q.p] = None]
    /\ free' = free \cup {q.u}
    /\ releasing' = releasing \ {q.p}
    /\ UNCHANGED <<tables, needs, nbatch, applied, tbl, launched, running, done, ended, stamps,
                   sent, word>>

-----------------------------------------------------------------------------
(* The workers.                                                            *)

(* Rank r applies its next table job. A request to stamp is applied once   *)
(* the rank launched the last batch handed before it: every batch that may *)
(* read the entry it takes away has read it. Hazard `EarlyStamp`: the rank *)
(* applies it as soon as it is next.                                       *)
Apply(r) ==
    /\ applied[r] < Len(tables)
    /\ LET j == tables[applied[r] + 1] IN
         /\ applied' = [applied EXCEPT ![r] = @ + 1]
         /\ CASE j.k = "map" ->
                   /\ tbl' = [tbl EXCEPT ![r][j.p] = j.u]
                   /\ UNCHANGED stamps
              [] j.k = "stamp" ->
                   \* The entry leaves the table, and the request takes the
                   \* number of the last batch the rank launched. Hazard
                   \* `EndedStamp`: it takes what the rank stated ended.
                   /\ On("EarlyStamp") \/ launched[r] >= j.after
                   /\ tbl' = [tbl EXCEPT ![r][j.p] = None]
                   /\ stamps' = [stamps EXCEPT ![j.id][r] =
                                   IF On("EndedStamp") THEN done[r] ELSE launched[r]]
    /\ UNCHANGED <<free, owner, pending, tables, needs, nbatch, launched, running, done, ended,
                   releasing, sent, word>>

(* Rank r launches the batch after the last it launched, once it applied   *)
(* the table jobs the batch reads the tables behind. Hazard `EarlyBatch`:  *)
(* it launches the batch as soon as it is next.                            *)
Launch(r) ==
    /\ launched[r] < nbatch
    /\ LET n == launched[r] + 1 IN
         /\ On("EarlyBatch") \/ applied[r] >= needs[n]
         \* A4: the batch reads and writes its rank's table's entries.
         /\ running' = [running EXCEPT ![r] =
              @ \cup {[n |-> n,
                       reads |-> {<<p, tbl[r][p]>> : p \in {x \in Positions : tbl[r][x] # None}}]}]
         /\ launched' = [launched EXCEPT ![r] = n]
    /\ UNCHANGED <<free, owner, pending, tables, needs, nbatch, applied, tbl, done, ended, stamps,
                   releasing, sent, word>>

(* Rank r's batch b ends, in any order, and the rank states every batch    *)
(* up to d ended: d is at or above what it stated before, at or below the  *)
(* last batch it launched, and below every batch still open. `Rank::end`   *)
(* states the largest such d: one below the smallest batch still open, or  *)
(* the last launched when none is.                                         *)
DeviceEnd(r, b, d) ==
    /\ b \in running[r]
    /\ running' = [running EXCEPT ![r] = @ \ {b}]
    /\ d \in done[r] .. launched[r]
    /\ \A y \in running'[r] : y.n > d
    /\ done' = [done EXCEPT ![r] = d]
    /\ UNCHANGED <<free, owner, pending, tables, needs, nbatch, applied, tbl, launched, ended,
                   stamps, releasing, sent, word>>

(* The rank reports what it stated ended (`Sequences::ended`, which runs  *)
(* `Word::report`), and the word rises to the smallest over the ranks.     *)
(* Hazard `LaunchReport`: a rank reports what it launched; `LargestWord`:  *)
(* the word is the largest over the ranks.                                 *)
Report(r) ==
    /\ LET now == IF On("LaunchReport") THEN launched[r] ELSE done[r]
           e == [ended EXCEPT ![r] = IF now > @ THEN now ELSE @]
           level == IF On("LargestWord") THEN Max({e[x] : x \in Ranks}) ELSE Min({e[x] : x \in Ranks})
       IN /\ e # ended
          /\ ended' = e
          /\ word' = IF level > word THEN level ELSE word
    /\ UNCHANGED <<free, owner, pending, tables, needs, nbatch, applied, tbl, launched, running,
                   done, stamps, releasing, sent>>

Next ==
    \/ \E p \in Positions, u \in Units : Allocate(p, u)
    \/ \E p \in Positions : Release(p)
    \/ \E need \in 0 .. Len(tables) : Batch(need)
    \/ \E i \in 1 .. Len(tables) : Submit(i)
    \/ \E q \in pending : Take(q)
    \/ \E r \in Ranks :
          \/ Apply(r)
          \/ Launch(r)
          \/ Report(r)
          \/ \E b \in running[r], d \in 0 .. MaxBatch : DeviceEnd(r, b, d)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ free \subseteq Units
    /\ owner \in [Positions -> Units \cup {None}]
    /\ applied \in [Ranks -> 0 .. MaxJobs]
    /\ tbl \in [Ranks -> [Positions -> Units \cup {None}]]
    /\ word \in 0 .. MaxBatch
=============================================================================
