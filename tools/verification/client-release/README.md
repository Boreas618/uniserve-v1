# The ClientRelease model

The formal model of the daemon's release of a retired engine client at the end of an epoch update ([Updates](../../../docs/admin.md#updates); `follow_epoch` and `release_drained` in `backends/daemon/src/leader/updates/follow.rs`). It models the previous epoch's engine draining its requests (`backends/engine/src/process/mod.rs`): each running request's migratable end is written to the request link, and only then is `Drained` reported on the process connection. It models the two connections as independent channels, each in order, either of which may deliver later than the other, as a TCP link between hosts does. It models the core reading the report and committing the update with no trial, the committed update's stop of the engine, and the client's request link (`backends/daemon/src/engine/client/mod.rs`): `file` takes a request out of the table of requests in flight at its terminal event; `end_link` at the close of a stopped engine migrates whatever is still in flight as lost; and `detach`, which the update's last reference to a client of a supervised engine performs, makes `end_link` answer everything in flight with an error while what the link still carries is never read. Last, it models the continuation of a migrated request on the target, which the [RequestEvents](../request-events/README.md) model states in full.

`ReportOnLink` switches the abstraction RequestEvents makes, under which the report travels behind the ends on one ordered channel: its daemon stream reads the engine's journal directly and assumes the life's terminal event is filed to its connection (`filed`). That assumption hides the race this model exhibits.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `ClientRelease.tla`: the engine (`EFinish`, `EDrain`, `EMigratable`, `EReport`, `EStop`), the daemon (`LinkRead`, `ReportRead`, `Commit`, `Release`, `Continue`), `FairSpec` and the properties. One hazard, switched on by name in `Hazards`: `ReleaseAtCommit`, the update letting go of the client as it ends instead of once nothing is in flight on it (the shipped code before `release_drained`) |
| `configs/` | `MC_TwoChannels` (the report on the process connection), `MC_Drain` (the same, every request ended by the drain: `Finishes = FALSE`) and `MC_OneChannel` (`ReportOnLink`), each with three requests, checking `TypeOK`, R1 and, under `FairSpec`, R2 and R3; `MC_OneChannel` also checks `NoReportOvertakesEnd` |
| `scripts/` | `tlc.sh` (one configuration), `suite.sh` (the seven checks below) |
| `log.md` | Every run with its prediction and its recorded outcome |

| Property | States |
| --- | --- |
| R1 (`R1_NoError`) | No request in flight on the previous epoch's engine at the update ends with an error: each finishes on the engine or migrates |
| R2 (`R2_RequestsEnd`) | Every such request ends complete, under weak fairness of every step but a request's own finish |
| R3 (`R3_Released`) | The update lets go of the client: the wait for nothing in flight ends, because the committed update stops the engine, whose link closes behind everything it wrote with its end proven |
| `NoReportOvertakesEnd` | The core reads `Drained` only once no request's end is in transit; a witness of the race with two channels, an invariant with one |

## Running the checks

```bash
tools/verification/client-release/scripts/suite.sh
tools/verification/client-release/scripts/tlc.sh MC_TwoChannels
HAZARDS=ReleaseAtCommit tools/verification/client-release/scripts/tlc.sh MC_TwoChannels
```

The tools, their discovery and the options of `tlc.sh` are those of [Running the checks](../README.md#running-the-checks); TLC's output goes to `artifacts/verification/client-release/`.

## What is established

- **Checked (TLC, exhaustive, three requests):** with the release once nothing is in flight, `TypeOK`, R1, R2 and R3 hold in `MC_TwoChannels` (494 distinct states), `MC_Drain` (271) and `MC_OneChannel` (305) (`log.md` entry 1).
- **The release at the commit violates R1 with two channels:** the engine reports `Drained`, the core reads it and commits while the ends are in transit, and the release detaches the link: every request in flight ends with an error (`MC_TwoChannels` and `MC_Drain`, `ReleaseAtCommit`, 9 states each; in `MC_Drain` the three ends lost are the drain's migratable ends). The daemon test `a_committed_updates_predecessor_answers_its_requests_whose_ends_arrive_late` reproduces it over a TCP link whose engine-to-daemon direction is held back, fails without `release_drained` and passes with it.
- **The one-channel abstraction cannot exhibit it:** with `ReportOnLink`, the release at the commit satisfies R1 to R3 (`MC_OneChannel`, `ReleaseAtCommit`, 305 distinct states), and `NoReportOvertakesEnd` holds; with two channels it is violated in 7 states.
- **Scope:** one previous-epoch engine whose update commits; a rollback, which retires the targets the same way, is not modelled. The link's close is modelled behind every frame the engine wrote, as a stopped engine's orderly close delivers it; an abortive close that discards data in transit is outside the model. There is no trace conformance between the model and the daemon; the cross-check is the daemon test above.
