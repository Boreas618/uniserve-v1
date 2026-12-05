# The RequestEvents continuation model

The formal model of the daemon's cross-engine continuation of one token request ([Failure handling](../../../docs/architecture.md#failure-handling); `RequestEvents` in `backends/daemon/src/leader/migration.rs`). It models the engines that serve the request, each submission of the request being one life with the journal of events it wrote, grouped into the units a step writes (`EventStream::same_step`), which the engine keeps for a takeover. It models the daemon's engine stream of the life serving now (`EventStream`: the events consumed, whether it is open, whether the life's terminal event is filed to it). It models `RequestEvents` itself: the record, the position it states (`num_computed_tokens`), the pending migration, the migrations counted against `max_migrations`, the scheduling read, and the prompt positions received and still repeated. It models the migration a `recv` future carries out between its awaits (`migrate`: the hold or the route, the submission, the acceptance), and the response that consumes the request (`node/choices.rs`, `node/responses.rs`: the first event, the rest of its step, the format). Last, it models the environment: drains, losses of workers, failed transfers, a prefill replica's handoff, a route that refuses, a keep-alive expiry that drops the `recv` future, the consumer's drop, and a daemon exec that hands the request over (`RequestEvents::hand_over`, `Continuity`, `Migrator::take_over`).

A token's value is its generation index: every draw of a token request follows its seed and its position alone, so the sequence the consumer reads without any migration is 1, 2, .., `MaxGen`, and the prompt scores are those of positions 0, 1, .., `PromptLen` - 1. The model compares what the consumer receives against that sequence.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `RequestEvents.tla`: the engines (`EAdmit`, `EPrefill`, `EDecode`, `EEnd`), the consumer (`PollTake`, `PollEnded`, `PollWait`, `MigStart`, `MigReady`, `MigAccept`, `Batch`, `Fmt`) and the environment (`Idle`, `Cancel`, `Exec`). Eleven hazards switched on by name in `Hazards`, each removing one guard of the shipped code: `KeepMigratable`, `KeepRepeatedScores`, `DropFirstScheduled`, `ReachPastToken`, `ForgetTokens`, `SkipBudget`, `CancelSkipsEngine` and `MigrateWithoutRecord`. Three more restore the behaviour of `dd0dbec143` before the continuation fixes: `DropPendingOnAbandon` (the migration taken out of the request's events before it is carried out), `ResetPositionsOnExec` and `ResetCountOnExec` |
| `properties/` | `RequestEventsSafety.tla`: E1 to E6 (below); `RequestEventsLiveness.tla`: `FairSpec` and E7; `RequestEventsWitness.tla`: 12 reachability witnesses |
| `configs/` | `MC_Drain`, `MC_Migrate`, `MC_Exec`, `MC_Abandon` (below), each checking `TypeOK`, E1 to E6 and `E4_PositionMonotone` |
| `scripts/` | `tlc.sh` (one configuration; `LIVE=1` checks E7 under `FairSpec`), `suite.sh` (`design`, `hazards`, `witnesses`, `liveness`, at most `SUITE_JOBS` checks at once) |
| `log.md` | Every run with its prediction and its recorded outcome |

| Property | States |
| --- | --- |
| E1 (`E1_TokensExact`, `E1_ScoresExact`, `E1_FinishedWhole`, `E1_ScoresWhole`) | Across drains, handoffs, losses, failed transfers, keep-alive expiries and execs, the consumer's tokens are the request's sequence without migration, none repeated or missing, and so are its prompt scores; a request that finishes delivered its whole sequence and every prompt score it asked for |
| E2 (`E2_NoMigratable`, `E2_OneTerminal`, `E2_EndsWithTerminal`, `E2_ScheduledFirst`) | An `Event::Migratable` never reaches the consumer; the consumer receives at most one terminal event; a request that ends otherwise than by its consumer's drop ends with its terminal event (Finished, or the one Error of a request that does not migrate), never with a stream that just stops; the consumer reads the scheduling before its first token |
| E3 (`E3_OneServer`, `E3_NoOrphan`) | One engine serves the request at a time, and once the response ended no engine still runs it: a drop cancels the request where it is served |
| E4 (`E4_PositionCommitted`, `E4_PositionMonotone`) | The position the record states (`num_computed_tokens`) and every continuation's declared position never exceed what an engine committed, and the record's position never goes back |
| E5 (`E5_AdoptedStays`) | A request an image took over without its record is served only by the engine that admitted it |
| E6 (`E6_MigrationBudget`) | A request survives `max_migrations` migrations caused by losses and failed transfers, together, over its whole life and across execs, and fails on the next one |
| E7 (`E7_RequestEnds`) | Every request ends, under weak fairness of every engine's progress and of the consumer's own steps (drains, losses, execs, expiries and cancellations are never forced) |

| Configuration | What it searches |
| --- | --- |
| `MC_Drain` | Drains only, one engine-caused end, no exec: a drain at every step of the prefill and the decode, with prompt scores asked or not |
| `MC_Migrate` | All four causes, two engine-caused ends, cancellations, refused routes: losses before and after the first token, a handoff after the first token, failed transfers against the budget, a drop during a continuation's acceptance |
| `MC_Exec` | `MC_Migrate` with one exec, which may pass the stream over without its record: an exec at every point of a request's life, a migration pending among them |
| `MC_Abandon` | Drains, losses and handoffs, one engine-caused end, one exec and one keep-alive expiry after the response head: a `recv` future dropped while it carries a migration out, then the next receive or the next image |

Every configuration has `PromptLen = 2`, `MaxGen = 2`, `MaxChunk = 2` and `MaxMigrations = 1`. `LifeBound` (3, 5, 5, 5) bounds the lives a behaviour submits; fairness ranges over `1..LifeBound`, and `TypeOK` checks the bound, so a bound too small fails as a safety violation.

## Running the checks

```bash
tools/verification/request-events/scripts/suite.sh                     # design, hazards, witnesses, liveness
tools/verification/request-events/scripts/tlc.sh MC_Exec               # one configuration
LIVE=1 tools/verification/request-events/scripts/tlc.sh MC_Exec        # E7 under FairSpec, with the safety properties
HAZARDS=DropPendingOnAbandon tools/verification/request-events/scripts/tlc.sh MC_Abandon
```

The tools, their discovery and the options of `tlc.sh` are those of [Running the checks](../README.md#running-the-checks); TLC's output goes to `artifacts/verification/request-events/`.

## What is established

- **Checked (TLC, exhaustive, `Hazards = {}`):** `TypeOK`, E1 to E6, `E4_PositionMonotone` and E7 under `FairSpec` hold in `MC_Drain` (719 distinct states), `MC_Migrate` (51,878), `MC_Abandon` (380,510) and `MC_Exec` (961,842) (`log.md` entry 4).
- **The shipped code before the continuation fixes violates them:** with the three hazards that restore `dd0dbec143`, a keep-alive expiry during a drain ends the response without a terminal event (`MC_Abandon`, E2_EndsWithTerminal, 10 states); an exec while a migration is carried out leaves the request never ending (`MC_Exec`, E7); an exec in a scoring prefill repeats prompt scores (`MC_Exec`, E1_ScoresExact, 19 states); and an exec resets the migration budget (`MC_Exec`, E6_MigrationBudget, 12 states). Each defect has a daemon behaviour test that fails before its fix and passes after it (`log.md` entries 1 to 3).
- **Each guard is needed:** all 11 hazards violate their target properties, and `DropPendingOnAbandon` also violates E7 in `MC_Exec` under `FairSpec` (`suite.sh hazards`, `log.md` entry 4).
- **Not vacuous:** all 12 reachability witnesses are violated, among them a finish after a migration, a prompt scored again by the next engine, a handoff's decode replica finishing the request, a cancelled continuation, a finish after an exec took the stream over, a migration handed over pending, and a finish after a keep-alive expiry dropped a migration (`suite.sh witnesses`).
- **The link's delivery:** the daemon stream reads the engine's journal directly and assumes the life's terminal event is filed to its connection (`filed`); the engine's process reports, such as `Drained`, are not modelled. Over TCP a report can reach the daemon before the events written ahead of it, and an epoch update that let go of the previous epoch's client at its commit answered those requests with an error. The [ClientRelease](../client-release/README.md) model checks that `filed` holds for the requests in flight on a retired client, with the report and the events on independent channels, under the release once nothing is in flight (`release_drained`), and that it fails under the release at the commit.
- **Scope:** the model is checked at the sizes above; no TLAPS proof extends it to every size. There is no trace conformance between the model and the daemon. Such a check would have to record the shipped `RequestEvents`' private state (the pending migration, the count, the prompt positions, the stream's consumed events) at every await point where a caller may drop the `recv` future, and drive a future's drop at a chosen await, which the daemon's public interface does not expose. The cross-check against the shipped code is instead the daemon behaviour tests that reproduce each counterexample through `Leader::submit`, `RequestEvents::recv`, `hand_over` and `take_over` over scripted engines (`backends/daemon/src/leader/migration.rs`, tests `a_migration_whose_receive_is_dropped_goes_on_at_the_next_receive`, `an_exec_after_a_handoff_step_continues_on_the_decode_replica`, `an_exec_in_a_scoring_prefill_repeats_no_prompt_score`, `an_exec_keeps_the_migrations_a_request_survived`).
