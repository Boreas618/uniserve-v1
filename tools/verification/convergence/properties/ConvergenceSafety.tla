-------------------------- MODULE ConvergenceSafety --------------------------
(***************************************************************************)
(* What convergence guarantees, as formulas over `Convergence`.            *)
(*                                                                         *)
(* C2, generations: one batch runs one generation's graphs on every rank   *)
(* (`OneGeneration`), on graphs the rank holds (`HeldGraphs`); no batch    *)
(* runs a generation after a rollback of it, whether the rollback is the  *)
(* world's own job or the daemon's ended rollback, and no request computes *)
(* on a rolled-back target (`NoNewAfterRollback`); the earlier graphs are  *)
(* released only after the commit (`ReleasedAfterCommit`).                *)
(*                                                                         *)
(* C3, blocks: every block a request reads holds what its key names        *)
(* (`Faithful`, the data plane's D1), and a request under way, or lent by *)
(* a drain until its continuation imported it, holds its page in its       *)
(* epoch's storage (`Holding`).                                            *)
(*                                                                         *)
(* E1 to E4, what the data plane's model assumes of convergence, as        *)
(* properties of the steps: a role switch changes the role alone           *)
(* (`RoleOnly`); a replica's switch to another epoch moves no block        *)
(* (`SwitchMovesNoBlock`); a request keeps the epoch it was routed to      *)
(* (`KeptEpoch`); replicas switch one at a time (`OneAtATime`).            *)
(*                                                                         *)
(* C4, routing: requests are routed only to an epoch an engine of which   *)
(* started (`RoutedStarted`).                                              *)
(*                                                                         *)
(* C5, an update's step options and losses: an epoch update commits with  *)
(* every new request on its targets and the previous epoch drained         *)
(* (`CommitWhole`); a target lost on trial is being started again while    *)
(* the trial goes on, so one that did not start ends it                    *)
(* (`LostRelaunched`); an update whose plan does not relaunch lost targets *)
(* is on trial only while none was lost, the loss rolling it back at once  *)
(* (`LostRolledBack`); and every engine of the target epoch that runs is   *)
(* one of the update's targets, or one whose start the daemon has not yet  *)
(* taken (`TargetsTracked`).                                               *)
(*                                                                         *)
(* C6, an engine takes the next update: a serving engine that takes the   *)
(* prepare of an update newer than the one it last prepared for begins     *)
(* preparing it (`PrepareTaken`), whatever an earlier update whose         *)
(* commands did not reach it left prepared.                                *)
(*                                                                         *)
(* C8, sources before programs: a program update with the deployment      *)
(* package's source asks its first replica to build the target's modules  *)
(* only once every host of its engines was given the source              *)
(* (`SourceBeforeProgram`): an engine builds or installs a module of the   *)
(* source's digest from its own node's copy.                              *)
(*                                                                         *)
(* C1, revisions, is stated over `Revisions` (`RevisionsSafety.tla`).      *)
(***************************************************************************)
EXTENDS Convergence

TypeOK ==
    /\ next \in 1..(Len(Plan) + 1)
    /\ faults \in 0..Faults
    /\ misrun \in BOOLEAN /\ misread \in BOOLEAN /\ late \in BOOLEAN

OneGeneration ==
    \A w \in Worlds : \A i \in 1..Len(stream[w]) :
        Cardinality({x[4] : x \in {y \in ran : y[1] = w /\ y[2] = i}}) <= 1

HeldGraphs == ~misrun

NoNewAfterRollback ==
    /\ \A x \in ran :
          LET w == x[1]
              i == x[2]
              g == x[4]
          IN /\ \A j \in 1..(i - 1) : stream[w][j].k = "rollback" => stream[w][j].g # g
             /\ rolledAt[w] # 0 /\ i > rolledAt[w] => g \notin rolledGens[w]
    /\ ~late

\* C7: after a world's rollback ended, none of its batches runs a generation any world rolled back:
\* the daemon numbers each update's generation after the update, so a rolled-back generation's
\* number is no later or committed generation's, in its own world or another.
NoRunRolledElsewhere ==
    ~\E x \in ran : \E w \in Worlds : rolledAt[x[1]] # 0 /\ x[2] > rolledAt[x[1]] /\ x[4] \in rolledGens[w]

\* A commit decided: an update of the daemon entered `committed`.
CommitDecided == decided # {}

ReleasedAfterCommit ==
    \A r \in Launches : \A g \in released[r] :
        \/ \E j \in DOMAIN stream[Info[r].head] :
              stream[Info[r].head][j].k = "rollback" /\ stream[Info[r].head][j].g = g
        \/ CommitDecided

Faithful == ~misread

Holding ==
    /\ \A q \in Requests :
          req[q].st \in {"running", "lent"} =>
              /\ req[q].epoch \in pages[req[q].host][req[q].page].owners
              /\ pages[req[q].host][req[q].page].holder = q
    \* A weight record a target's load mapped in place stays a record while the target may read it.
    /\ \A s \in Sources :
          s.borrow /\ eng[s.launch].life \in {"parked", "serving", "draining"} => IsWeights(pages[s.host][s.page])

\* C12: a target's weight plan finds every record it reads: no claim or retention ends the last
\* retainer of a record while a target that reads it starts (its load would fail or read the
\* checkpoint, which the model takes no step for).
SourcesFound ==
    \A s \in Sources : eng[s.launch].life = "starting" => IsWeights(pages[s.host][s.page])

\* C12: once its load ended, a target retains no record of its host it only copied from.
CopiesReleased ==
    \A s \in Sources :
        /\ ~s.borrow /\ s.host = Info[s.launch].host /\ ~Borrows(s.launch, s.host, s.page)
        /\ eng[s.launch].life \in {"parked", "serving", "draining"}
        => ~IsWeights(pages[s.host][s.page]) \/ Retainer(s.launch) \notin pages[s.host][s.page].owners

Safety == OneGeneration /\ HeldGraphs /\ NoNewAfterRollback /\ ReleasedAfterCommit /\ Faithful /\ Holding

\* E1: a role switch changes which requests a replica takes and nothing else.
RoleOnly == [][role' # role => UNCHANGED <<pages, req, route>>]_vars
\* E2: a replica's switch to another epoch moves no block.
SwitchMovesNoBlock == [][route' # route => UNCHANGED pages]_vars
\* E3: a request under way keeps the epoch it was routed to.
KeptEpoch == [][\A q \in Requests : req[q].st = "running" /\ req'[q].st = "running" => req'[q].epoch = req[q].epoch]_vars
\* E4: replicas switch one at a time.
OneAtATime == [][Cardinality({r \in Replicas : route'[r] # route[r]}) <= 1]_vars

\* C5: an epoch update commits with the share whole and the previous epoch drained. A commit
\* records its phase while its claims run, so every commit is a state this constrains.
CommitWhole ==
    d.active /\ d.u.form = "epoch" /\ d.u.phase = "committed" =>
        d.u.share = Whole /\ d.u.draining /\ d.u.drained = DOMAIN d.u.nodes

\* C5: on trial, every target that was lost is being started again: one whose start failed has
\* rolled the trial back.
LostRelaunched ==
    d.active /\ d.u.form = "epoch" /\ d.u.phase = "trial" => d.u.tlost \subseteq d.u.trelaunchDue

\* C5: an epoch update whose plan does not relaunch lost targets asks no target's start, and is on
\* trial only while none of its targets was lost: a loss once the switch began rolled it back.
LostRolledBack ==
    d.active /\ d.u.form = "epoch" /\ ~d.u.relaunch =>
        /\ d.u.trelaunchDue = {}
        /\ d.u.phase = "trial" => \A j \in DOMAIN d.u.targets : d.u.targets[j].launch \notin d.u.texited

\* C5: while an epoch update has not ended, every engine of its target epoch that runs is one of
\* its targets, or one whose spawn or relaunch ended and waits for the daemon to take the end.
TargetsTracked ==
    d.active /\ d.u.form = "epoch" /\ ~Ended(d.u.phase) =>
        \A l \in Launches :
            Info[l].epoch = d.u.te /\ Alive(l) =>
                \/ \E j \in DOMAIN d.u.targets : d.u.targets[j].launch = l
                \/ \E i \in DOMAIN replies :
                      \/ replies[i].outcome.launch = l
                      \/ replies[i].effect.k = "spawn" /\ replies[i].effect.launch = l

\* What the daemon side of C2's rollbacks (`RollbackInvariant.tla`, `DoneFactR`) takes of a
\* relaunch's end: the engine started again is at a launch no serving engine or target of the
\* update is at. The leader numbers every start from the deployment's one counter, so a relaunch
\* starts only a launch no engine was started at (`EndsOf`), and the daemon learns that launch
\* from this end alone.
RelaunchedFresh ==
    \A i \in DOMAIN replies :
        replies[i].effect.k = "relaunch" /\ replies[i].outcome.k = "started" =>
            /\ \A k \in DOMAIN d.u.nodes : d.u.nodes[k].launch # replies[i].outcome.launch
            /\ \A k \in DOMAIN d.u.targets : d.u.targets[k].launch # replies[i].outcome.launch

\* C6: a serving engine takes a newer update's prepare: an update that ended without its rollback
\* reaching the engine (an undelivered switch or rollback) leaves nothing that refuses the next,
\* and the generation number the daemon gives is above every one the engine prepared.
PrepareTaken ==
    [][\A l \in Launches :
         /\ cmds[l] # << >> /\ Head(cmds[l]).k = "prepare" /\ Head(cmds[l]).n > eng[l].update
         /\ eng[l].life = "serving" /\ cmds'[l] = Tail(cmds[l]) /\ faults' = faults
         => eng'[l].gst = "preparing"]_vars

\* C4: requests are routed only to an epoch an engine of which started: a target that reported
\* serving, a previous engine serving again, or a replica's engine a recovery started.
RoutedStarted == [][served' # served => \E l \in Launches : Info[l].epoch = served' /\ eng'[l].life # "absent"]_vars

\* C8: the step that asks a program update's first program, the update carrying the deployment
\* package's source, is the one that took the end of the last of the update's copies, whose hosts
\* are every host of the update's engines, its nodes' and its parked standbys'. A copy that failed
\* ended the update instead.
SourceBeforeProgram ==
    [][/\ d'.active /\ d'.u.source /\ d'.u.program.on /\ d'.u.phase = "preparing" /\ d'.cont.k = "programs"
       /\ ~(d.active /\ d.u.n = d'.u.n /\ d.cont.k = "programs")
       => /\ d.active /\ d.u.n = d'.u.n
          /\ d.cont.k = "copies" /\ d.cont.next > Len(d.cont.hosts)
          /\ SourceHosts(d'.u) \subseteq ToSet(d.cont.hosts)]_vars
=============================================================================
