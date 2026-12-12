"""A MiniMax-H3 video request preempted mid-trajectory continues exactly.

Serves the base MiniMax-H3 release on the two GPUs each case leases: a
Ulysses-2 denoiser and a TP2 text encoder beside the decoders and the media
stages. One ``t2va`` request is served uninterrupted as the reference. The
same request, as a video job, is then preempted at a denoising step
boundary, where the scheduler saves its trajectory (``Save``) into a host
block of the deployment's buffer pool under the trajectory's key, and later
restores it (``Restore``) into the slot of the admission that continues it:

- by a sleep, which serving uses to give back device storage, applied once
  the request completed its first step: the request waits in the hold
  until the wake, after which the engine restores the stored step and
  denoises the steps left;
- by an epoch change whose denoising computes the same (a change of the
  room of the main process's media pool, ``worker_config.host_queue_depth``,
  which starts a new epoch, applied with ``hlse serve`` run again): the
  switch promotes the target and drains the serving engine, which ends the
  request in flight at its next step boundary with its trajectory saved; the
  daemon migrates it to the target (``Drain``), which restores it and
  continues.

The serving epoch and the update's target run in one engine process, so the
serving engine is never paused: the drain lands mid-trajectory because the
request outlasts the target's preparation. The base release's schedule is 49
denoiser evaluations, a request of minutes on two GPUs against the tens of
seconds a target prepares in, so a job started once the target prepares and
its first step completed is still denoising when the switch begins. The case
asserts that it was: when the update enters ``switching`` the job is in its
denoising phase with steps left, and the daemon's log records the job's
migration by the drain carrying the calls the serving epoch computed.

A preemption ends a request once its calls in flight complete, and a
request whose denoising is scheduled whole finishes instead
(``docs/architecture.md``, Video preemption). A request holds at most its
denoising group's call window of steps in flight, its queue depth: the
group states a depth of 2, so a request offers its last step only after all
but two completed, and both the sleep and the drain find steps left to
offer.

Each preempted video is the reference video, frame for frame and sample
for sample. Preemption starts only after the public job status reports
that denoising has begun. The reference computes its prompt's encoder output
and commits it under its key; the job reads the same prompt, so each of its
admissions, on the serving epoch and on the one that resumes it, pins the
committed encoder output instead of encoding it, and the videos' equality
shows the stored output is the computed one.

An epoch change of the denoiser's parallel configuration, from Ulysses 2 on
both GPUs to the whole denoiser on the first, is another layout (``shrink``)
and computes the same: the target's one denoising rank restores the
trajectory both serving ranks saved, found by its key under any layout and
converted through the copy manifest of the two layouts' encodings, and
continues from the stored step. The steps after it run with another division
of the rows and so another order of reductions, which a parallel
configuration may change without changing what the denoiser computes: the
video is not expected to equal either configuration's uninterrupted video bit
for bit. The test asserts that the request survives the configuration change
and finishes with the reference's video and audio frame counts.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import httpx
import pytest
from hlse_testing import admin, assets, client, media, packages
from hlse_testing.deployments import Deployments
from hlse_testing.packages import merged
from hlse_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("minimax_h3"),
]

NAME = "MiniMax-H3"
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise, its breath steaming, "
    "while birds call from the pines."
)
# The one size the deployment serves.
SIZE = "1344x768"
# The shortest request duration bounds the deployment; its 107 frames are
# what each request asks for.
SECONDS = 4.0
FRAMES = 107
SEED = 4242

# How every deployment of the module changes: a short trial, after which a
# change commits by itself once the case read what it observes. The switch's
# drain ends the running request as migratable at the request's next
# denoising step boundary.
UPDATES = {"update_config": {"trial": "5s"}}

# The model group's queue depth, which bounds a request's denoising steps in
# flight (module documentation).
QUEUE_DEPTH = 2

# The model group's share of each GPU while an epoch change of the
# denoiser's parallel configuration runs: both epochs lie on the two GPUs
# during the change, the serving Ulysses-2 epoch with a transformer replica
# on each, and the default share leaves the target's second rank, which
# holds the text encoder and the decoders, less than one request slot's
# tensors beside it.
CHANGE_FRACTION = 0.85


def _layout(
    denoising_ranks: int = 2, fraction: float | None = None
) -> dict[str, Any]:
    """One group on two GPUs: the denoiser Ulysses-2 on both GPUs, or on the
    first alone for one denoising rank, beside the text encoder and the
    decoders; `fraction` is the group's share of each GPU
    (`mem_fraction_static`), the deployment's default without one.
    """  # noqa: D205
    transformer = (
        {"sequence_parallel": {"kind": "ulysses", "ulysses_degree": 2}}
        if denoising_ranks == 2
        else {"ranks": [0]}
    )
    model: dict[str, Any] = {
        "id": "model",
        "ranks": ["cuda:0-1"],
        "queue_depth": QUEUE_DEPTH,
        "blocks": {
            "transformer": transformer,
            "text_encoder": {"tensor_parallel_size": 2},
            "video_decoder": {"distribution": "temporal_units"},
            "audio_decoder": {"distribution": "temporal_units"},
        },
    }
    if fraction is not None:
        model["mem_fraction_static"] = fraction
    return client.layout([model])


def _serve(
    deployments: Deployments, repository: Path, layout: dict[str, Any]
) -> AbstractContextManager[Server]:
    """The deployment of the base MiniMax-H3 release, served by the MiniMax-H3
    package in the tree `repository`,
    that `layout` places, admitting one request of up to :data:`SECONDS` at
    :data:`SIZE`.
    """  # noqa: D205
    return deployments.serve(
        merged(
            {
                "model": assets.CHECKPOINTS["minimax-h3"].model,
                "served_model_name": NAME,
                "max_running_requests": 1,
                "max_model_len": 1024,
                # The default prompt-capacity ladder holds capacities below
                # the admitted length only, so the deployment states its one
                # capacity.
                "video_config": {
                    "text_capacities": [1024],
                    "sizes": [SIZE],
                    "max_seconds": SECONDS,
                },
            },
            UPDATES,
            layout,
        ),
        **packages.minimax_h3(repository),
    )


def _request() -> dict[str, Any]:
    """The request every case sends, as the reference and as a job."""
    return media.t2va_request(NAME, PROMPT, FRAMES, SEED, size=SIZE)


def _reference(server: Server) -> bytes:
    """The request's video served uninterrupted, once the schedule is long
    enough to be preempted mid-trajectory.
    """  # noqa: D205
    with media.api(server) as api:
        capabilities = api.get("/v1/capabilities").json()
        steps = capabilities["video"]["model"]["num_inference_steps"]
        # The released schedule's 50 sigma points are 49 denoiser
        # evaluations: the request outlasts a target's preparation.
        assert steps == 49, steps
        reference = api.post("/v1/videos/sync", json=_request())
    assert reference.status_code == 200, reference.text
    return reference.content


def _start_job(server: Server) -> str:
    response = httpx.post(f"{server.base_url}/v1/videos", json=_request())
    assert response.status_code in (200, 202), response.text
    return response.json()["id"]


def _denoised(steps: int) -> Callable[[dict[str, Any]], bool]:
    """Whether a job's record states `steps` denoising steps done; a job
    that completed first was never preempted, which fails the case.
    """  # noqa: D205

    def reached(record: dict[str, Any]) -> bool:
        assert record["status"] != "completed", record
        return (
            record.get("phase") == "denoising"
            and record["completed_steps"] >= steps
        )

    return reached


# A migration the daemon logs as it hands a video request to the engine that
# serves next (`leader::wal`), with the calls of its trajectory that earlier
# lives computed; ANSI styling is stripped first.
MIGRATED = re.compile(
    r"a media request migrated to the engine that serves next"
    r".*cause=(?P<cause>\w+).*num_computed_calls=(?P<calls>\d+)"
)
STYLE = re.compile(r"\x1b\[[0-9;]*m")


def _migrations(server: Server, since: int) -> list[tuple[str, int]]:
    """The media migrations the server's log records past its byte `since`:
    each one's cause and the calls it carried.
    """  # noqa: D205
    assert server.log_path is not None
    with Path(server.log_path).open("rb") as log:
        log.seek(since)
        text = STYLE.sub("", log.read().decode("utf-8", errors="replace"))
    return [
        (found["cause"], int(found["calls"]))
        for found in MIGRATED.finditer(text)
    ]


def _change_under_a_denoising_request(
    server: Server, changes: dict[str, Any]
) -> tuple[str, dict]:
    """Applies `changes` over the deployment's package as an epoch change
    while a video job denoises on the serving epoch; returns the job and the
    update as its trial began, once the change committed.

    The job starts once the target prepares and the case waits for its first
    denoising step. When the update enters ``switching`` the job is still
    denoising with steps left, and the switch's drain hands it to the target
    at a step boundary: the daemon logs one migration by the drain, carrying
    the calls the serving epoch computed.
    """  # noqa: D205
    assert server.log_path is not None
    since = Path(server.log_path).stat().st_size
    after = admin.now(server)
    with admin.changing(server, changes) as change:
        admin.wait_for_log(server, "update", after=after, phase="preparing")
        job = _start_job(server)
        media.wait_for_job(server, job, _denoised(1), "the job did not denoise")
        admin.wait_for_log(server, "update", after=after, phase="switching")
        record = media.job(server, job)
        assert record["phase"] == "denoising", record
        assert 0 < record["completed_steps"] < record["total_steps"], record
        trial = admin.wait_for_log(
            server, "update", after=after, phase="trial"
        ).fields
        revision = admin.revision(change.result())
    assert revision["effect"] == "epoch", revision
    migrations = _migrations(server, since)
    assert len(migrations) == 1, migrations
    cause, calls = migrations[0]
    assert cause == "Drain", migrations
    assert calls > 0, migrations
    return job, trial


@pytest.mark.gpus(2)
def test_a_preempted_video_request_continues_its_trajectory_exactly(
    deployments: Deployments,
    repository: Path,
) -> None:
    with _serve(deployments, repository, _layout()) as server:
        reference = _reference(server)

        # A sleep preempts the request at a step boundary; the wake resumes
        # it from the stored step.
        job = _start_job(server)
        media.wait_for_job(server, job, _denoised(1), "the job did not denoise")
        admin.revision(admin.change(server, {"asleep": True}))
        assert media.job(server, job)["status"] not in ("failed", "completed")
        admin.revision(admin.change(server, {"asleep": False}))
        media.assert_same_media(
            media.job_video(server, job).content, reference, tolerance=0
        )

        # An epoch change whose denoising computes the same keeps the layout;
        # its drain ends the request at a step boundary and the target
        # continues the trajectory.
        job, update = _change_under_a_denoising_request(
            server, {"worker_config": {"host_queue_depth": 5}}
        )
        assert update["shrink"] is False, update
        media.assert_same_media(
            media.job_video(server, job).content, reference, tolerance=0
        )


@pytest.mark.gpus(2)
def test_a_video_request_continues_under_another_parallel_configuration(
    deployments: Deployments, repository: Path, tmp_path: Path
) -> None:
    with _serve(
        deployments, repository, _layout(fraction=CHANGE_FRACTION)
    ) as server:
        reference = _reference(server)

        # The drain ends the Ulysses-2 epoch's request at a step boundary, as
        # the epoch change of the other test does; the target, another
        # layout, denoises on the first GPU alone: the served package with
        # the target's worker groups in place of its own.
        target = _layout(denoising_ranks=1, fraction=CHANGE_FRACTION)
        job, update = _change_under_a_denoising_request(server, target)
        assert update["shrink"] is True, update
        video = media.job_video(server, job).content
        # Kept beside the server's log, for comparison with the reference.
        (tmp_path / "reference.mp4").write_bytes(reference)
        (tmp_path / "continued.mp4").write_bytes(video)

        for kind in media.STREAMS:
            frames = media.decoded(video, kind)
            reference_frames = media.decoded(reference, kind)
            assert len(frames) == len(reference_frames) > 0, kind
            assert all(
                values.shape == wanted.shape
                for (_, values), (_, wanted) in zip(
                    frames, reference_frames, strict=True
                )
            ), kind
