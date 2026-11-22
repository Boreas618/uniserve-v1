"""The observation store's events as a stream of server-sent events.

``/admin/query`` with ``Accept: text/event-stream`` follows the ``events``
table (``docs/admin.md``, Observation): each message is the statement's rows
over the events appended since the previous message, named by the last of
them (``id:``), and the stream stays open until the client closes it.

Qwen3-MoE serves on one GPU. A client of the admin socket follows the
``request`` events, one of which the daemon appends as each request ends:

- **Each request is a message of the open stream.** Two requests, the second
  sent once the first one's message arrived, arrive as two messages on one
  connection, each holding its own request's row, the second named by a
  later event than the first.
- **A reconnecting client resumes after the event it names.** A second
  subscription whose ``Last-Event-ID`` is the first message's identity reads
  the second request's row and not the first's.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, NamedTuple

import httpx
import pytest
from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

SERVED_MODEL = "qwen3"


def requests_after(moment: int) -> str:
    """The statement the stream follows: the requests that ended after
    `moment` of the daemon's clock (:func:`evoserve_testing.admin.now`).
    """  # noqa: D205
    return (
        "SELECT kind, fields['finish_reason'] AS finish_reason FROM events "
        f"WHERE kind = 'request' AND CAST(time AS BIGINT) > {moment}"
    )


#: How long a message may take to arrive once its request ended, in seconds
#: (scaled): the daemon appends a request's event as the request ends.
MESSAGE_S = 60.0

MAX_TOKENS = 8


class Message(NamedTuple):
    """One server-sent event of the stream: its ``id:`` and its rows."""

    id: int
    rows: list[dict[str, Any]]


def messages(response: httpx.Response) -> Iterator[Message]:
    """The messages of the event stream `response`, as they arrive: the
    fields of each run of lines up to a blank line (HTML Living Standard,
    "Server-sent events").
    """  # noqa: D205
    fields: dict[str, str] = {}
    for line in response.iter_lines():
        if line:
            name, _, value = line.partition(":")
            fields[name] = value.removeprefix(" ")
            continue
        assert "event" not in fields, f"the stream ended with {fields}"
        if "data" in fields:
            yield Message(int(fields["id"]), json.loads(fields["data"]))
        fields = {}


def subscribe(
    client: httpx.Client, sql: str, last_event_id: int | None = None
) -> httpx.Response:
    """The response of a subscription to the statement `sql` on the admin
    socket of `client`, resuming after `last_event_id` when it names one.
    """  # noqa: D205
    headers = {"accept": "text/event-stream"}
    if last_event_id is not None:
        headers["last-event-id"] = str(last_event_id)
    request = client.build_request(
        "GET", admin.QUERY, params={"q": sql}, headers=headers
    )
    response = client.send(request, stream=True)
    assert response.status_code == 200, response.read()
    assert response.headers["content-type"] == "text/event-stream"
    return response


def admin_client(server: Server) -> httpx.Client:
    """A client of `server`'s admin socket whose reads wait at most
    :data:`MESSAGE_S` (scaled).
    """  # noqa: D205
    return httpx.Client(
        transport=httpx.HTTPTransport(uds=str(server.admin_socket)),
        base_url="http://admin",
        timeout=server.scaled(MESSAGE_S),
    )


def complete(server: Server, prompt: str) -> None:
    """One greedy chat completion of `prompt` on `server`."""
    chat.complete(
        server.base_url,
        chat.body(SERVED_MODEL, prompt, MAX_TOKENS, **chat.GREEDY),
    )


def test_a_subscription_streams_each_request_as_it_ends(
    deployments: Deployments,
) -> None:
    config = {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": SERVED_MODEL,
        "max_model_len": 4096,
    }
    with (
        deployments.serve(config, name="event-stream") as server,
        admin_client(server) as client,
    ):
        sql = requests_after(admin.now(server))
        stream = subscribe(client, sql)
        try:
            arrived = messages(stream)
            complete(server, "Name a color.")
            first = next(arrived)
            complete(server, "Name a fruit.")
            second = next(arrived)
        finally:
            stream.close()

        # Each message holds the one request that ended since the one before.
        assert [row["kind"] for row in first.rows] == ["request"], first
        assert [row["kind"] for row in second.rows] == ["request"], second
        assert second.id > first.id

        resumed = subscribe(client, sql, last_event_id=first.id)
        try:
            again = next(messages(resumed))
        finally:
            resumed.close()
        assert again == second
