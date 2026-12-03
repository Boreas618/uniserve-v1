"""A baseline server that changes by restart, for case 1's edits.

The protocol is ../iteration/protocol.md.

`serve STATE` runs the server of STATE/config.json (`system`, `port`) with the
edits active in STATE/edits.json, and starts it again whenever a change stopped
it; it exits when the server exits on its own. `change STATE EDIT apply|revert`
applies or reverts one edit by restart: it stops the server, edits the source
file or the arguments, waits for the new server's `/health` and a probe
request's first token, and appends the marked window `{"name", "start", "end",
...}` (wall-clock seconds) to STATE/windows.jsonl, which `evoserve-eval check-
case --windows` reads.
"""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
REPO = env.ROOT
CASES_WORK = env.cases_work()
SITE = {
    "vllm": CASES_WORK / "envs/vllm-0.34.0/lib/python3.12/site-packages",
    "sglang": CASES_WORK / "envs/sglang-0.5.23/lib/python3.12/site-packages",
}

# The edits a change applies or reverts, by name:
# - `shorter-drafts`: one draft token fewer per step (vLLM 2 speculative tokens;
#   SGLang 2 steps and 3 draft tokens);
# - `graph-sizes`: other captured graph sizes (vLLM's largest capture 256;
#   SGLang's largest decode batch 128);
# - `fp8-drafter`: the drafter quantized to FP8;
# - `concurrency-128`: at most 128 running requests;
# - `drafter-source`, `verify-source`, `scheduler-source`, `sampler-source`: a
#   line appended to the source of the drafter's model, the draft verification,
#   the scheduler or the sampler (`SOURCE_EDITS`).

# The source edits: per system, the file a line is appended to.
SOURCE_EDITS = {
    "vllm": {
        "drafter-source": "vllm/model_executor/models/qwen3_5_mtp.py",
        "verify-source": "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py",
        "scheduler-source": "vllm/v1/core/sched/scheduler.py",
        "sampler-source": "vllm/v1/worker/gpu/sample/sampler.py",
    },
    "sglang": {
        "drafter-source": "sglang/srt/models/qwen3_5_mtp.py",
        "verify-source": "sglang/kernels/ops/speculative/eagle.py",
        "scheduler-source": "sglang/srt/managers/scheduler.py",
        "sampler-source": "sglang/srt/layers/sampler.py",
    },
}
MARKER = (
    "# case-1 baseline edit {edit}: a line that changes the file and not its "
    "behaviour\n"
)


def command(system, port, edits):
    """The server's command line with `edits` active."""
    if system == "vllm":
        speculative = {
            "method": "mtp",
            "num_speculative_tokens": 2 if "shorter-drafts" in edits else 3,
        }
        if "fp8-drafter" in edits:
            speculative["quantization"] = "fp8"
        args = [
            str(SCRIPTS / "vllm-serve.sh"),
            str(port),
            "--speculative-config",
            json.dumps(speculative),
        ]
        if "graph-sizes" in edits:
            args += [
                "--compilation-config",
                json.dumps({"max_cudagraph_capture_size": 256}),
            ]
        if "concurrency-128" in edits:
            args += ["--max-num-seqs", "128"]
        return args
    steps, drafts = (2, 3) if "shorter-drafts" in edits else (3, 4)
    args = [
        str(SCRIPTS / "sglang-serve.sh"),
        str(port),
        "--speculative-algorithm",
        "EAGLE",
        "--speculative-num-steps",
        str(steps),
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        str(drafts),
    ]
    if "graph-sizes" in edits:
        args += ["--cuda-graph-max-bs-decode", "128"]
    if "fp8-drafter" in edits:
        args += ["--speculative-draft-model-quantization", "fp8"]
    if "concurrency-128" in edits:
        args += ["--max-running-requests", "128"]
    return args


def load(state, name, default):
    path = state / name
    return json.loads(path.read_text()) if path.exists() else default


def serve(state):
    config = load(state, "config.json", None)
    # Server logs are numbered on from any a previous supervisor of this state
    # left.
    restarts = len(list(state.glob("server-*.log")))
    while True:
        edits = load(state, "edits.json", [])
        log = open(state / f"server-{restarts:02d}.log", "w")
        child = subprocess.Popen(
            command(config["system"], config["port"], edits),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        (state / "child.json").write_text(
            json.dumps(
                {"pid": child.pid, "started": time.time(), "edits": edits}
            )
        )

        # Stop the server's whole process group when this supervisor is
        # stopped.
        def stop(signum, frame, child=child):
            os.killpg(child.pid, signal.SIGTERM)
            sys.exit(0)

        signal.signal(signal.SIGTERM, stop)
        status = child.wait()
        restart = state / "restart"
        if not restart.exists():
            # The server ended on its own (an edit it refuses to start with):
            # it stays down, marked as exited, until the next change starts it
            # again.
            record = json.loads((state / "child.json").read_text())
            record["exited"] = status
            (state / "child.json").write_text(json.dumps(record))
            while not restart.exists():
                time.sleep(0.5)
        # A change stopped the server: start the next one once its edit is in
        # place.
        go = state / "restart.go"
        while not go.exists():
            time.sleep(0.1)
        restart.unlink()
        go.unlink()
        restarts += 1


def get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status


def first_token(port, model):
    """Sends one streamed request; returns its first content chunk's time."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_completion_tokens": 8,
            "temperature": 0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        body,
        {"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                choice = json.loads(line[6:]).get("choices", [{}])
                delta = choice[0].get("delta", {}) if choice else {}
                if delta.get("content") or delta.get("reasoning_content"):
                    return time.time()
    raise RuntimeError("the probe received no token")


def change(state, edit, action):
    config = load(state, "config.json", None)
    system, port = config["system"], config["port"]
    edits = load(state, "edits.json", [])
    child = load(state, "child.json", None)
    start = time.time()

    # Stop the serving process group: SIGTERM, then SIGKILL after 30 s (a
    # server that exited on its own has nothing left to stop).
    (state / "restart").touch()
    try:
        os.killpg(child["pid"], signal.SIGTERM)
        deadline = time.time() + 30
        while time.time() < deadline:
            os.killpg(child["pid"], 0)
            time.sleep(0.2)
        os.killpg(child["pid"], signal.SIGKILL)
    except ProcessLookupError:
        pass
    stopped = time.time()

    # Edit while the server is down.
    source = SOURCE_EDITS[system].get(edit)
    if source:
        path = SITE[system] / source
        text = path.read_text()
        marker = MARKER.format(edit=edit)
        path.write_text(
            text + marker if action == "apply" else text.replace(marker, "")
        )
    edits = (
        sorted(set(edits) | {edit})
        if action == "apply"
        else sorted(set(edits) - {edit})
    )
    (state / "edits.json").write_text(json.dumps(edits))
    (state / "restart.go").touch()

    # The supervisor starts the new server once the old one exited.
    while load(state, "child.json", child)["pid"] == child["pid"]:
        time.sleep(0.2)
    started = time.time()
    while True:
        try:
            if get(f"http://127.0.0.1:{port}/health", 5) == 200:
                break
        except Exception:
            pass
        if "exited" in load(state, "child.json", {}):
            # The edited server refused to start: the change fails, and the
            # server stays down until the next change.
            window = {
                "name": f"{edit}-{action}",
                "start": start,
                "end": time.time(),
                "error": "the server exited with status "
                f"{load(state, 'child.json', {})['exited']}",
                "edits": edits,
            }
            with open(state / "windows.jsonl", "a") as out:
                out.write(json.dumps(window) + "\n")
            print(json.dumps(window))
            sys.exit(1)
        time.sleep(0.5)
    ready = time.time()
    token = first_token(port, "Qwen3.6-35B-A3B")
    window = {
        "name": f"{edit}-{action}",
        "start": start,
        "end": token,
        "stopped_s": stopped - start,
        "started_s": started - start,
        "ready_s": ready - start,
        "first_token_s": token - start,
        "edits": edits,
    }
    with open(state / "windows.jsonl", "a") as out:
        out.write(json.dumps(window) + "\n")
    print(json.dumps(window))


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(Path(sys.argv[2]))
    else:
        change(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
