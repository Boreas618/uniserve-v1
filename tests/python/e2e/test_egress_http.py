"""Outbound connections: a package dials through the leader daemon.

Qwen3-32B, a dense Qwen3, serves on one GPU as a deployment crate whose ``main``
registers the model package ``packages/models/qwen3`` and a probe, ``egress``,
attached to ``Schedule::pick``. The deployment's ``server_config.egress`` names
two addresses: a local listener, which answers, and a port nothing listens on.
At its first span the probe dials the port nothing listens on and an address the
allowlist does not name; then it dials the listener, writes ``hello``, reads at
each later span until the listener's ``pong`` arrived, writes ``ack:pong`` and
hangs up. The case shows each outcome a package's dial has:

- **Carried.** The listener reads ``hello``, then ``ack:pong`` after its own
  ``pong`` reached the package, then the connection's end: the package's
  bytes cross in order both ways, through the engine's process link, the
  leader's ``Connections`` machine and the dialed socket.
- **Failed.** The dial of the port nothing listens on fails as the dial's
  stated outcome (``DialFailed``), and the package's call returns the error.
- **Refused.** The dial of an address outside ``server_config.egress`` is
  refused before any socket is made.

The probe counts each outcome it saw (``egress_dials_total`` by
``outcome``), and every request is served throughout.
"""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from evoserve_testing import admin, chat, packages
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
]

#: The deployment's served model name.
NAME = "qwen3-egress"

#: How long the exchange may take once the deployment serves, in seconds:
#: the probe advances it at each scheduler step a request makes.
EXCHANGED_S = 120

#: The deployment's ``main``: the model package and the probe ``egress``,
#: whose addresses the case formats in (``answering``, ``closed``,
#: ``outside``).
MAIN = """
use evoserve::probe::{Function, Probe, Span};
use evoserve::stats::Metric;

const ANSWERING: &str = "{answering}";
const CLOSED: &str = "{closed}";
const OUTSIDE: &str = "{outside}";

/// Where the probe's exchange with the listener is.
#[derive(Default)]
enum Exchange {
    #[default]
    Dial,
    /// Wrote `hello` on the connection; the bytes read so far.
    Waiting(u32, Vec<u8>),
    Done,
}

/// Counts one dial's outcome.
fn counted(outcome: &str) {
    Metric {
        name: "egress_dials_total",
        labels: &[("outcome", outcome)],
    }
    .increment(1);
}

#[derive(Default)]
struct Egress {
    exchange: Exchange,
    refusals_tried: bool,
}

impl Probe for Egress {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Schedule::pick")
    }

    fn on_close(&mut self, _span: &Span) {
        if !self.refusals_tried {
            self.refusals_tried = true;
            let tried = [(CLOSED, "failed"), (OUTSIDE, "refused")];
            for (address, outcome) in tried {
                match evoserve::base::connect(address) {
                    Ok(_) => counted("unexpected"),
                    Err(_) => counted(outcome),
                }
            }
        }
        self.exchange = match std::mem::take(&mut self.exchange) {
            Exchange::Dial => match evoserve::base::connect(ANSWERING) {
                Ok(connection) => {
                    let hello = b"hello";
                    match evoserve::base::connection_write(connection, hello) {
                        Ok(()) => Exchange::Waiting(connection, Vec::new()),
                        Err(_) => Exchange::Done,
                    }
                }
                Err(_) => Exchange::Dial,
            },
            Exchange::Waiting(connection, mut read) => {
                match evoserve::base::connection_read(connection, 64) {
                    Ok(bytes) => read.extend(bytes),
                    Err(_) => return,
                }
                if read == b"pong" {
                    let ack = b"ack:pong";
                    let _ = evoserve::base::connection_write(connection, ack);
                    let _ = evoserve::base::connection_close(connection);
                    counted("carried");
                    Exchange::Done
                } else {
                    Exchange::Waiting(connection, read)
                }
            }
            Exchange::Done => Exchange::Done,
        };
    }
}

fn main() {
    qwen3::register();
    evoserve::register::probe("egress", Egress::default());
}
"""


def free_port() -> int:
    """A TCP port of the loopback interface nothing listens on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Listener:
    """A peer on the loopback interface that answers one connection: reads
    ``hello``, writes ``pong``, then reads to the connection's end.
    """  # noqa: D205

    def __init__(self) -> None:
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen(1)
        self.address = f"127.0.0.1:{self.socket.getsockname()[1]}"
        self.greeting = b""
        self.after = b""
        self.ended = threading.Event()
        self.failure: str | None = None
        self._thread = threading.Thread(target=self._answer, daemon=True)
        self._thread.start()

    def _answer(self) -> None:
        try:
            connection, _ = self.socket.accept()
            with connection:
                while len(self.greeting) < len(b"hello"):
                    chunk = connection.recv(64)
                    if not chunk:
                        break
                    self.greeting += chunk
                connection.sendall(b"pong")
                while chunk := connection.recv(64):
                    self.after += chunk
        except OSError as error:
            self.failure = repr(error)
        finally:
            self.ended.set()

    def close(self) -> None:
        self.socket.close()


def counted(server: Server) -> dict[str, float]:
    """The probe's dials by outcome, as the observation store holds them."""
    return {
        outcome: admin.counter(server, "egress_dials_total", outcome=outcome)
        for outcome in ("carried", "failed", "refused", "unexpected")
    }


def deployment(egress: list[str]) -> dict[str, Any]:
    """The options of the dense Qwen3 deployment that may dial `egress`."""
    return {
        "model": CHECKPOINTS["qwen3-dense"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "server_config": {"egress": egress},
    }


def test_a_package_dials_through_the_daemon_and_each_outcome_is_stated(
    deployments: Deployments, repository: Path
) -> None:
    """The probe's bytes cross to the listener and back in order, its dial of
    a port nothing listens on fails, its dial outside the allowlist is
    refused, and every request is served.
    """  # noqa: D205
    listener = Listener()
    closed = f"127.0.0.1:{free_port()}"
    outside = f"127.0.0.1:{free_port()}"
    main = (
        MAIN.replace("{answering}", listener.address)
        .replace("{closed}", closed)
        .replace("{outside}", outside)
    )
    try:
        with deployments.serve(
            deployment([listener.address, closed]),
            name="egress",
            dependencies={
                "evoserve": {"path": str(repository / "sdk" / "evoserve")},
                "qwen3": {
                    "path": str(packages.package_dir(repository, "qwen3"))
                },
            },
            main=main,
        ) as server:
            responses: list[str] = []
            deadline = time.monotonic() + server.scaled(EXCHANGED_S)
            # Each request's steps advance the probe's exchange.
            while not listener.ended.is_set():
                assert time.monotonic() < deadline, (
                    f"the exchange did not end within {EXCHANGED_S} s after "
                    f"{len(responses)} responses; the listener read "
                    f"{listener.greeting!r}, then {listener.after!r}"
                )
                # A thinking model's short answer may be reasoning alone:
                # each response is stated by its finish reason.
                response = chat.complete(
                    server.base_url,
                    chat.body(NAME, "Count from one to ten.", 16),
                )
                responses.append(response["choices"][0]["finish_reason"])
            # The probe's counts reach the store with its scheduler's next
            # statistics, once a second.
            outcomes = counted(server)
            while outcomes["carried"] < 1 and time.monotonic() < deadline:
                time.sleep(1)
                outcomes = counted(server)
    finally:
        listener.close()

    assert listener.failure is None, listener.failure
    assert listener.greeting == b"hello"
    assert listener.after == b"ack:pong"
    assert outcomes == {
        "carried": 1.0,
        "failed": 1.0,
        "refused": 1.0,
        "unexpected": 0.0,
    }, outcomes
    assert all(responses), responses
