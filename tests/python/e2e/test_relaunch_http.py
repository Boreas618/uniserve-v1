"""A streaming request survives the loss of its engine's process.

Qwen3 streams a long greedy count to a client. While it streams, the engine
process that serves it is killed: the process holds the scheduler and every
rank of the deployment's groups on this host, one executor thread per
device. The buffer pool sees the process exit and detaches its owners; what
the request committed stays cached. The
leader's daemon starts a new engine process, which finds its weights retained
at the Storage Server, and submits the request again with the tokens it
generated once the new engine serves; the request continues the count where
it stopped. The client reads one uninterrupted stream.

The stream decodes the tokens the engine decodes for the same request alone
afterwards, and its usage charges the same prompt and completion. The count
is a continuation that no near tie decides, so rounding differences between
the lost engine's decode of the generated tokens and the new engine's
prefill of them cannot change it. The deployment captures few graphs (decode
batches up to 8, prefill buckets of 512 tokens and the batch bound), so that
the engine starts again while the count streams.

Two schedulers that share their experts (``data_parallel_size = 2`` with
expert parallelism), or attention and expert workers exchanging through
DeepEP, form one expert epoch, whose main process keeps a parked standby
(``worker_config.standby``): once it serves, a second main process of the
same epoch starts beside it, captures its graphs and parks, its device
storage kept resident or suspended (``worker_config.standby_storage``:
suspended, it also releases its all-to-all workspaces and NCCL
communicators, which its ranks restore together at the promotion, and frees
DeepEP's windows, which cannot keep their addresses: the promotion rebuilds
them and captures the graphs that run expert steps again). Killing the
serving main process promotes the standby in place of a relaunch, and the
request continues on it.

Which main process serves before and after a kill is what the leader states
of the replica each second (:func:`hlse_testing.admin.replica`): the
serving process's launch generation (``hlse_replica_generation``) and
the parked standby's (``hlse_replica_standby_generation``), which a
promotion makes the serving one; the ``process`` events name the process of
each launch generation. Each test's deployment runs a Storage Server of its
own.

A relaunch starts on what its lost predecessor held. The Storage Server
keeps a lost process's reservations of its GPU's quota (its graph pool and
its process storage) for the process that replaces it, and the relaunch
loads into them: when the predecessor's cache had grown to the quota's
limit, the tables the relaunch's load allocates in its own process (dummy
weights, ``load_format = "dummy"``) fit only in that held reservation, and
no serving epoch is left to give room back.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from hlse_testing import admin, chat, client
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import Deployments
from hlse_testing.packages import LOCK, Config, merged, package_dir
from hlse_testing.servers import Server

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

NAME = "qwen3-relaunch"
# Tokens the client reads before a process is killed.
EARLY_TOKENS = 64

#: The count, greedy and with each token's logprob, whose tokens a stream
#: and a later response compare.
COUNT = chat.body(
    NAME,
    "Count from 1 to 5000, separated by commas and spaces. "
    "Write only the numbers.",
    16384,
    logprobs=True,
    return_tokens_as_token_ids=True,
    **chat.GREEDY,
    **chat.NO_THINKING,
)

#: Qwen3 under :data:`NAME` with few captured graphs, so that an engine
#: starts again while the count streams, and a small KV cache: 3 GiB hold
#: 32768 tokens of 96 KiB.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3"].model,
    "served_model_name": NAME,
    "kv_cache_config": {"arena_bytes": 3 << 30},
    "chat_config": {"reasoning_parser": "none"},
    "cuda_graph_config": {
        "prefill_token_sizes": [512],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}

#: How long a standby takes to park, in seconds (scaled): it starts as the
#: deployment's engine did, but maps the weights the serving epoch holds
#: instead of loading them, and captures the same few graphs.
STANDBY_S = 900.0

#: How long the stream may wait for its next line, in seconds (scaled):
#: across the kill, until another main process serves the request, which a
#: relaunch starts as the deployment's engine started, on retained weights.
KILL_GAP_S = 1800.0


@dataclass
class Killed:
    """What a stream through a kill read, and what the deployment reported.

    `streamed` and `usage` are the stream's tokens and usage, `reference`
    and `reference_usage` those of the count asked again afterwards.
    `before` and `after` are replica 0 as the leader stated it before the
    kill and once the count was asked again.
    """

    streamed: list[str]
    usage: dict[str, Any] | None
    reference: list[str]
    reference_usage: dict[str, Any]
    before: admin.Replica
    after: admin.Replica


def _stream_through_a_kill(
    deployments: Deployments, options: Config, standby: bool = False
) -> Killed:
    """Stream the count, killing the serving engine's process after the
    first tokens.

    The deployment serves with `options` over :data:`OPTIONS`; with
    `standby`, the stream starts once the deployment reports its standby
    parked.
    """  # noqa: D205
    streamed: list[str] = []
    usage = None
    with deployments.serve(merged(OPTIONS, options)) as server:
        if standby:
            # The leader states a standby's launch generations once it
            # parked.
            server.wait_until(
                lambda: admin.replica(server).standby,
                STANDBY_S,
                "the deployment reported no parked standby",
            )
        before = admin.replica(server)
        engine = admin.serving_engine(server)["pid"]
        with httpx.stream(
            "POST",
            f"{server.base_url}/v1/chat/completions",
            json=chat.stream_options(COUNT),
            timeout=server.scaled(KILL_GAP_S),
        ) as response:
            response.raise_for_status()
            killed = False
            for line in response.iter_lines():
                tokens, line_usage, done = chat.stream_tokens(line)
                if done:
                    break
                streamed.extend(tokens)
                usage = line_usage or usage
                if not killed and len(streamed) >= EARLY_TOKENS:
                    os.kill(engine, signal.SIGKILL)
                    killed = True
        response = chat.complete(
            server.base_url, COUNT, server.scaled(chat.COMPLETION_S)
        )
        after = admin.replica(server, after=admin.now(server))
    return Killed(
        streamed=streamed,
        usage=usage,
        reference=[
            entry["token"]
            for entry in response["choices"][0]["logprobs"]["content"]
        ],
        reference_usage=response["usage"],
        before=before,
        after=after,
    )


def _continued(killed: Killed) -> None:
    """The stream read the count the deployment responds alone, with the
    same usage: it continued where the kill stopped it, and the deployment
    serves again.
    """  # noqa: D205
    assert killed.streamed == killed.reference
    assert killed.usage == killed.reference_usage
    assert killed.after.state == "serving", killed.after


def test_a_request_continues_after_its_engine_process_is_lost(
    deployments: Deployments,
):
    killed = _stream_through_a_kill(deployments, {})
    _continued(killed)
    # The daemon started another engine process, which serves.
    assert killed.after.generation not in (
        None,
        killed.before.generation,
    ), (killed.before, killed.after)


#: Qwen3 over dummy weights, which the deployment's package registers at
#: ``load/dummy`` (``tests/packages/mock``): each load fills its weights in
#: tables of its own process rather than mapping weights the Storage Server
#: retains, and its cache, of no stated size, grows to what the GPU's quota
#: leaves.
FILLED: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3"].model,
    "served_model_name": NAME,
    "load_format": "dummy",
    "chat_config": {"reasoning_parser": "none"},
    "cuda_graph_config": OPTIONS["cuda_graph_config"],
}

#: The package's ``src/main.rs``: dummy weights alone, the model and its
#: sampling the base's.
DUMMY_WEIGHTS_MAIN = "fn main() {\n    mock::weights(42);\n}\n"

#: The tokens the request through the kill generates: dummy weights draw any
#: token, so the request ignores the end of sequence and generates them all.
FILLED_TOKENS = 1024

#: A request through the kill of an engine over :data:`FILLED`.
FILLED_COUNT = chat.body(
    NAME,
    "Count from 1 to 5000.",
    FILLED_TOKENS,
    logprobs=True,
    ignore_eos=True,
    **chat.GREEDY,
)


def _left(server: Any) -> tuple[float, float]:
    """What replica 0's GPU quota leaves, and what the process storage of
    its engine reserves there, in bytes.
    """  # noqa: D205
    (limit,) = admin.gauge(server, "hlse_gpu_quota_bytes")
    reserved = admin.gauge(
        server, "hlse_gpu_reserved_bytes", gpu=limit.labels["gpu"]
    )
    process = sum(
        sample.value
        for sample in reserved
        if sample.labels["item"] == "process"
    )
    return limit.value - sum(sample.value for sample in reserved), process


def test_a_lost_engine_whose_cache_filled_its_quota_is_relaunched(
    deployments: Deployments, repository: Path
):
    dependencies = {
        "mock": {"path": str(package_dir(repository, "mock"))},
        "hlse": {"path": str(package_dir(repository, "hlse"))},
    }
    with deployments.serve(
        FILLED,
        dependencies=dependencies,
        main=DUMMY_WEIGHTS_MAIN,
        lock=repository / LOCK,
    ) as server:
        # The cache took what the quota left: less than the process storage
        # the relaunch's load allocates again.
        left, process = _left(server)
        assert 0 < process and left < process, (left, process)

        # A request admitted before the kill migrates on the loss and waits
        # in the leader's hold while the daemon starts another engine, which
        # continues it; a relaunch that fails closes the hold, and the
        # stream ends with its reason. Every token it generates is one the
        # sampler drew, end-of-sequence included, until the bound.
        before = admin.replica(server)
        engine = admin.serving_engine(server)["pid"]
        streamed: list[str] = []
        usage = None
        lines: list[str] = []
        with httpx.stream(
            "POST",
            f"{server.base_url}/v1/chat/completions",
            json=chat.stream_options(FILLED_COUNT),
            timeout=server.scaled(KILL_GAP_S),
        ) as response:
            response.raise_for_status()
            killed = False
            for line in response.iter_lines():
                lines = [*lines[-4:], line]
                tokens, line_usage, done = chat.stream_tokens(line)
                if done:
                    break
                streamed.extend(tokens)
                usage = line_usage or usage
                if not killed and len(streamed) >= EARLY_TOKENS:
                    os.kill(engine, signal.SIGKILL)
                    killed = True
        assert killed, lines
        assert len(streamed) == FILLED_TOKENS, (len(streamed), lines)
        assert usage is not None, lines
        assert usage["completion_tokens"] == FILLED_TOKENS, usage

        # Another engine process serves.
        after = admin.replica(server, after=admin.now(server))
        assert after.state == "serving", after
        assert after.generation not in (None, before.generation), (
            before,
            after,
        )


def _expert_epoch(topology: str) -> dict[str, Any]:
    """The options of an expert epoch of two groups on the case's two GPUs.

    ``replicas``: two schedulers sharing their experts over the all-to-all.
    ``dedicated``: attention on the first GPU and the routed experts on the
    second, exchanging through DeepEP, whose windows a suspended standby
    frees and its promotion rebuilds.
    """
    if topology == "replicas":
        return {"data_parallel_size": 2}
    return client.dedicated_experts()


@pytest.mark.gpus(2)
@pytest.mark.parametrize("topology", ["replicas", "dedicated"])
@pytest.mark.parametrize("standby_storage", ["resident", "suspended"])
def test_an_expert_epoch_promotes_its_standby_when_its_engine_is_lost(
    deployments: Deployments,
    standby_storage: str,
    topology: str,
):
    options = merged(
        _expert_epoch(topology),
        {
            "moe_config": {"expert_parallel": True},
            "worker_config": {
                "standby": True,
                "standby_storage": standby_storage,
            },
        },
    )
    killed = _stream_through_a_kill(deployments, options, standby=True)
    _continued(killed)
    # The parked standby serves now, rather than an engine launched anew.
    standby = killed.before.standby
    assert killed.after.generation == standby[0], (
        killed.before,
        killed.after,
    )


#: Minimal C interposer for ``libnvidia-ml.so.1`` overriding only
#: ``NVML_FI_DEV_GET_GPU_RECOVERY_ACTION`` (field id 230) when a test control
#: file names a GPU's PCI bus ID. All other NVML queries forward directly to
#: the host driver's ``libnvidia-ml.so.1``.
_NVML_RECOVERY_SHIM_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned int nvmlReturn_t;
typedef void *nvmlDevice_t;

typedef union {
    double dVal;
    int siVal;
    unsigned int uiVal;
    unsigned long ulVal;
    unsigned long long ullVal;
    long long sllVal;
    unsigned short usVal;
} nvmlValue_t;

typedef struct {
    unsigned int fieldId;
    unsigned int scopeId;
    long long timestamp;
    long long latencyUsec;
    unsigned int valueType;
    nvmlReturn_t nvmlReturn;
    nvmlValue_t value;
} nvmlFieldValue_t;

_Static_assert(sizeof(nvmlFieldValue_t) == 40, "nvmlFieldValue_t size");

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static void *g_real = NULL;
static struct {
    nvmlDevice_t handle;
    char pci[64];
} g_handles[64];
static size_t g_handle_count = 0;

static void *real_lib(void) {
    if (!g_real) {
        g_real = dlopen(REAL_NVML_PATH, RTLD_LAZY | RTLD_LOCAL);
    }
    return g_real;
}

static void *sym(const char *name) {
    pthread_mutex_lock(&g_mu);
    void *lib = real_lib();
    pthread_mutex_unlock(&g_mu);
    return lib ? dlsym(lib, name) : NULL;
}

nvmlReturn_t nvmlInit_v2(void) {
    nvmlReturn_t (*fn)(void) = sym("nvmlInit_v2");
    return fn ? fn() : 12;
}

nvmlReturn_t nvmlShutdown(void) {
    nvmlReturn_t (*fn)(void) = sym("nvmlShutdown");
    return fn ? fn() : 0;
}

const char *nvmlErrorString(nvmlReturn_t result) {
    const char *(*fn)(nvmlReturn_t) = sym("nvmlErrorString");
    return fn ? fn(result) : "nvml shim error";
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion_v2(int *version) {
    nvmlReturn_t (*fn)(int *) = sym("nvmlSystemGetCudaDriverVersion_v2");
    return fn ? fn(version) : 12;
}

nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(
    const char *pci, nvmlDevice_t *device
) {
    nvmlReturn_t (*fn)(const char *, nvmlDevice_t *) =
        sym("nvmlDeviceGetHandleByPciBusId_v2");
    if (!fn) return 12;
    nvmlReturn_t rc = fn(pci, device);
    if (rc == 0 && pci && device && *device) {
        pthread_mutex_lock(&g_mu);
        for (size_t i = 0; i < g_handle_count; ++i) {
            if (g_handles[i].handle == *device) {
                snprintf(g_handles[i].pci, sizeof(g_handles[i].pci), "%s", pci);
                pthread_mutex_unlock(&g_mu);
                return rc;
            }
        }
        if (g_handle_count < 64) {
            g_handles[g_handle_count].handle = *device;
            snprintf(
                g_handles[g_handle_count].pci,
                sizeof(g_handles[g_handle_count].pci),
                "%s",
                pci
            );
            g_handle_count++;
        }
        pthread_mutex_unlock(&g_mu);
    }
    return rc;
}

nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(
    nvmlDevice_t dev, unsigned int *count, void *infos
) {
    nvmlReturn_t (*fn)(nvmlDevice_t, unsigned int *, void *) =
        sym("nvmlDeviceGetComputeRunningProcesses_v3");
    return fn ? fn(dev, count, infos) : 12;
}

nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(
    nvmlDevice_t dev, unsigned int *count, void *infos
) {
    nvmlReturn_t (*fn)(nvmlDevice_t, unsigned int *, void *) =
        sym("nvmlDeviceGetGraphicsRunningProcesses_v3");
    return fn ? fn(dev, count, infos) : 12;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t dev, void *mem) {
    nvmlReturn_t (*fn)(nvmlDevice_t, void *) =
        sym("nvmlDeviceGetMemoryInfo_v2");
    return fn ? fn(dev, mem) : 12;
}

nvmlReturn_t nvmlDeviceGetSamples(
    nvmlDevice_t dev,
    unsigned int kind,
    unsigned long long since,
    unsigned int *val_type,
    unsigned int *count,
    void *samples
) {
    nvmlReturn_t (*fn)(
        nvmlDevice_t,
        unsigned int,
        unsigned long long,
        unsigned int *,
        unsigned int *,
        void *
    ) = sym("nvmlDeviceGetSamples");
    return fn ? fn(dev, kind, since, val_type, count, samples) : 12;
}

static int lookup_override(nvmlDevice_t dev, unsigned int *action_out) {
    const char *path = getenv("HLSE_TEST_NVML_RECOVERY_FILE");
    if (!path || !*path) return 0;

    char pci[64] = {0};
    pthread_mutex_lock(&g_mu);
    for (size_t i = 0; i < g_handle_count; ++i) {
        if (g_handles[i].handle == dev) {
            snprintf(pci, sizeof(pci), "%s", g_handles[i].pci);
            break;
        }
    }
    pthread_mutex_unlock(&g_mu);
    if (!pci[0]) return 0;

    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line_pci[64];
    unsigned int code = 0;
    int found = 0;
    while (fscanf(f, "%63s %u", line_pci, &code) == 2) {
        if (strcasecmp(line_pci, pci) == 0) {
            *action_out = code;
            found = 1;
            break;
        }
    }
    fclose(f);
    return found;
}

nvmlReturn_t nvmlDeviceGetFieldValues(
    nvmlDevice_t dev, int count, nvmlFieldValue_t *values
) {
    nvmlReturn_t (*fn)(nvmlDevice_t, int, nvmlFieldValue_t *) =
        sym("nvmlDeviceGetFieldValues");
    if (!fn) return 12;
    nvmlReturn_t rc = fn(dev, count, values);
    unsigned int override_code = 0;
    if (rc == 0 && values && lookup_override(dev, &override_code)) {
        for (int i = 0; i < count; ++i) {
            if (values[i].fieldId == 230) {
                values[i].nvmlReturn = 0;
                values[i].valueType = 1; /* NVML_VALUE_TYPE_UNSIGNED_INT */
                values[i].value.uiVal = override_code;
            }
        }
    }
    return rc;
}
"""


def _find_real_nvml() -> str | None:
    """Locate the host NVIDIA driver's ``libnvidia-ml.so.1``: the file the
    dynamic loader maps for that name, as ``/proc/self/maps`` names it.

    The engine resolves the library by the same name through the same loader,
    so the interposer forwards to the very file the engine would otherwise
    load, on every architecture and whatever directories ``PATH`` lists.
    Returns None when the loader finds no such library on this host.
    """  # noqa: D205
    try:
        # Loading the library runs no NVML call: nvmlInit is never invoked here.
        ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None

    # Each line is `address perms offset device inode path`; the path is the
    # mapped file with its symbolic links resolved.
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) < 6:
            continue
        if Path(fields[5]).name.startswith("libnvidia-ml.so"):
            return fields[5]
    return None


def _closed_reason(server: Server) -> str | None:
    """Why the deployment's replicas are closed, as the admin API states it
    while no engine serves: the daemon answers ``503`` itself and names each
    closed replica and the reason it closed (``docs/admin.md``, Endpoints).
    ``None`` while an engine answers, or while no replica is closed, as
    while a lost engine is replaced.
    """  # noqa: D205
    response = admin.request(
        server, "POST", admin.QUERY, data={"q": "SELECT 1"}, timeout_s=10
    )
    if response.status_code != httpx.codes.SERVICE_UNAVAILABLE:
        return None
    message = str(response.json()["error"]["message"])
    return message if "is closed" in message else None


def _build_nvml_recovery_shim(directory: Path) -> Path:
    """Compile an external ``libnvidia-ml.so.1`` interposer in `directory`."""
    cc = shutil.which("cc") or shutil.which("gcc")
    real_nvml = _find_real_nvml()
    if cc is None or real_nvml is None:
        pytest.skip("requires C compiler and host libnvidia-ml.so.1")
    src = directory / "nvml_shim.c"
    lib = directory / "libnvidia-ml.so.1"
    src.write_text(_NVML_RECOVERY_SHIM_C)
    subprocess.run(
        [
            cc,
            "-shared",
            "-fPIC",
            "-O2",
            f'-DREAL_NVML_PATH="{real_nvml}"',
            str(src),
            "-o",
            str(lib),
            "-ldl",
            "-lpthread",
        ],
        check=True,
    )
    return directory


def _gpu_pci_bus_id(deployments: Deployments, logical_ordinal: int) -> str:
    """Resolve the PCI bus ID in ``/proc/driver/nvidia/gpus`` for an ordinal."""
    visible = (
        deployments.lease.visible
        if deployments.lease is not None
        else os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    target_entry: str | None = None
    if visible:
        entries = [part.strip() for part in visible.split(",") if part.strip()]
        target_entry = entries[logical_ordinal]
    target_minor = (
        int(target_entry)
        if target_entry is not None and target_entry.isdigit()
        else (logical_ordinal if target_entry is None else None)
    )
    gpus_dir = Path("/proc/driver/nvidia/gpus")
    for entry in sorted(gpus_dir.iterdir()):
        info = (entry / "information").read_text()
        minor: int | None = None
        uuid: str | None = None
        for line in info.splitlines():
            if line.startswith("Device Minor:"):
                minor = int(line.split(":", 1)[1].strip())
            elif line.startswith("GPU UUID:"):
                uuid = line.split(":", 1)[1].strip()
        if target_minor is not None and minor == target_minor:
            return entry.name
        if (
            target_entry is not None
            and uuid is not None
            and (uuid == target_entry or uuid.startswith(target_entry))
        ):
            return entry.name
    raise AssertionError(
        f"cannot resolve PCI bus ID for GPU {logical_ordinal} ({visible!r})"
    )


def _shim_variables(shim_dir: Path, recovery_file: Path) -> dict[str, str]:
    """Environment variables placing `shim_dir` first on the loader path."""
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    ld_path = f"{shim_dir}:{existing}" if existing else str(shim_dir)
    return {
        "LD_LIBRARY_PATH": ld_path,
        "HLSE_TEST_NVML_RECOVERY_FILE": str(recovery_file),
    }


@pytest.mark.gpus(2)
def test_an_unrecoverable_gpu_fails_over_to_a_free_healthy_gpu(
    deployments: Deployments, tmp_path: Path
):
    """When NVML reports GPU 0 requires reset after engine loss, the leader
    submits a ``failover`` revision relocating the replica onto free healthy
    GPU 1 and the streaming request completes uninterrupted.
    """  # noqa: D205
    shim_dir = _build_nvml_recovery_shim(tmp_path)
    recovery_file = tmp_path / "nvml-recovery.txt"
    gpu0_pci = _gpu_pci_bus_id(deployments, 0)

    options = merged(OPTIONS, {"device_config": {"devices": [0]}})
    streamed: list[str] = []
    usage = None
    with deployments.serve(
        options,
        variables=_shim_variables(shim_dir, recovery_file),
    ) as server:
        before_rev = admin.current(server).revision
        before = admin.replica(server)
        engine = admin.serving_engine(server)["pid"]
        with httpx.stream(
            "POST",
            f"{server.base_url}/v1/chat/completions",
            json=chat.stream_options(COUNT),
            timeout=server.scaled(KILL_GAP_S),
        ) as response:
            response.raise_for_status()
            killed = False
            for line in response.iter_lines():
                tokens, line_usage, done = chat.stream_tokens(line)
                if done:
                    break
                streamed.extend(tokens)
                usage = line_usage or usage
                if not killed and len(streamed) >= EARLY_TOKENS:
                    # NVML_GPU_RECOVERY_ACTION_GPU_RESET = 1
                    recovery_file.write_text(f"{gpu0_pci} 1\n")
                    os.kill(engine, signal.SIGKILL)
                    killed = True

        response = chat.complete(
            server.base_url, COUNT, server.scaled(chat.COMPLETION_S)
        )
        after_rev = admin.current(server)
        after = admin.replica(server, after=admin.now(server))

    reference = [
        entry["token"]
        for entry in response["choices"][0]["logprobs"]["content"]
    ]
    assert streamed == reference
    assert usage == response["usage"]
    assert after.state == "serving", after
    assert after.generation not in (None, before.generation), (before, after)
    assert after_rev.revision > before_rev, (before_rev, after_rev)
    rank0 = after_rev.config["worker_groups"][0]["ranks"][0]
    assert isinstance(rank0, str) and rank0.endswith("cuda:1"), after_rev.config


@pytest.mark.gpus(1)
def test_unrecoverable_gpu_without_free_gpu_closes_and_recovers_after_reset(
    deployments: Deployments, tmp_path: Path
):
    """When NVML reports GPU 0 requires reset and no free healthy GPU exists,
    the replica stays closed naming the GPU: no engine serves the admin API
    then, so the daemon's own ``503`` states the closed replica and the GPU
    (``docs/admin.md``, Endpoints), and the store keeps the transition to
    ``closed`` with its reason. Once NVML reports ``NONE`` again after reset,
    re-applying the package recovers immediately with no persisted quarantine
    state.
    """  # noqa: D205
    shim_dir = _build_nvml_recovery_shim(tmp_path)
    recovery_file = tmp_path / "nvml-recovery.txt"
    gpu0_pci = _gpu_pci_bus_id(deployments, 0)

    short_count = chat.body(
        NAME,
        "Count from 1 to 10, separated by commas and spaces. "
        "Write only the numbers.",
        64,
        **chat.GREEDY,
        **chat.NO_THINKING,
    )

    with deployments.serve(
        OPTIONS,
        variables=_shim_variables(shim_dir, recovery_file),
    ) as server:
        engine = admin.serving_engine(server)["pid"]
        killed = admin.now(server)
        # Mark GPU 0 as requiring GPU reset (action 1) and kill the engine.
        recovery_file.write_text(f"{gpu0_pci} 1\n")
        os.kill(engine, signal.SIGKILL)

        server.wait_until(
            lambda: _closed_reason(server) is not None,
            120.0,
            "the replica did not close when no healthy free GPU existed",
        )
        closed = _closed_reason(server)
        assert closed is not None
        assert "replica 0 is closed" in closed, closed
        assert "GPU 0" in closed and "reset" in closed, closed

        # Clear NVML recovery action (simulating hardware reset) and re-apply
        # the package: zero persisted quarantine means GPU 0 claims immediately.
        recovery_file.unlink()
        applied = admin.run(server)
        assert applied.code == 0, applied

        server.wait_until(
            lambda: admin.replica(server).state == "serving",
            KILL_GAP_S,
            "the replica did not recover after NVML recovery action cleared",
        )
        transitions = admin.logs(server, "engine", after=killed, replica="0")
        assert any(
            event.fields.get("to") == "closed"
            and "GPU 0" in str(event.fields.get("reason", ""))
            for event in transitions
        ), transitions
        reply = chat.complete(
            server.base_url, short_count, server.scaled(chat.COMPLETION_S)
        )
        numbers = [part.strip() for part in chat.content(reply).split(",")]
        assert numbers[:10] == [str(n) for n in range(1, 11)], reply
