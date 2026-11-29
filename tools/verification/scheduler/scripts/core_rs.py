"""Rust sources the core scheduler's cross-checks share.

`trace.py`, `tlc_drive.py` and `rust_hazards.py` build their Rust from these.

`COMMON_RS` answers the step's decision the way a package does (`picks`: an answer made of the
decision's picks, built from plain batches), judges a step without changing the scheduler
(`lends`, `accepted`), reads the scheduler's state as `model/Scheduler.tla` names it (`snapshot`)
and compares `Scheduler::accepts` with the decision's judgment of the whole step
(`incremental`, R4).

`RUNS_RS` drives the scheduler through the workloads every Rust-side check shares (`workloads`),
recording each input as the `Scheduler.tla` action it takes, with the state before and after and
the outputs (`Run`, `Event`). A workload proposes answers a package may give; an answer the
decision does not lend is no answer any package can give, so it is not put (`Run::decide`), and
the hazards that lend more than the decision lends are what make it one.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent

COMMON_RS = (HERE / "common.rs").read_text()

RUNS_RS = (HERE / "runs.rs").read_text()
