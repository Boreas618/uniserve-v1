"""Case 3's baseline: replicas behind nginx, changed by rolling restarts.

The protocol is ../layers/protocol.md: replicas of vLLM or SGLang behind nginx
on rank-4.

`serve STATE` starts nginx and the replicas of STATE/config.json (`system`,
`port` of nginx) in their base configuration, writes the replica table to
STATE/replicas.json, and stops everything when it is stopped. `change STATE
NAME` moves every replica to the configuration of the change NAME (the base
configuration with that change alone) one replica at a time: out of the
upstream (nginx reloaded, connections in flight finish), drained, stopped,
started, probed and back in. Each replica's window `{"name", "start", "end",
...}` (wall-clock seconds) is appended to STATE/windows.jsonl for `evoserve-
eval check-case --windows`.
"""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
CASES = SCRIPTS.parent
REPO = Path(os.environ.get("EVOSERVE_ROOT", SCRIPTS.parents[2]))
CASES_WORK = Path(
    os.environ.get("EVOSERVE_CASES_WORK", REPO / "target/agents/cases")
)
MODELS_DIR = Path(os.environ.get("EVOSERVE_MODELS_DIR", "/workspace/models"))
SITE = {
    "vllm": CASES_WORK / "envs/vllm-0.34.0/lib/python3.12/site-packages",
    "sglang": CASES_WORK / "envs/sglang-0.5.23/lib/python3.12/site-packages",
}
MODEL_FILE = {
    "vllm": "vllm/model_executor/models/qwen3_5.py",
    "sglang": "sglang/srt/models/qwen3_5.py",
}
MARKER = (
    "# case-3 baseline edit: a line that changes the file and not its "
    "behaviour\n"
)
RESAVED = str(CASES_WORK / "checkpoints/Qwen3.6-35B-A3B-resaved")
NVFP4 = str(MODELS_DIR / "Qwen3.6-35B-A3B-NVFP4")
BASE_PORT = 18600
DRAIN_S = 300


_hosts = [
    h.strip()
    for h in os.environ.get("EVOSERVE_HOSTS", "").split(",")
    if h.strip()
]
# The host of the serving replicas, nginx and this script; the host change adds
# the other one.
LOCAL = os.environ.get("RANK4", _hosts[0] if _hosts else "rank-4")
REMOTE = os.environ.get(
    "RANK0", _hosts[1] if len(_hosts) > 1 else "rank-0"
)


def base_replicas():
    """Four TP1 replicas on the local host's GPUs."""
    return [
        {
            "name": f"r{gpu}",
            "host": LOCAL,
            "gpus": str(gpu),
            "port": BASE_PORT + gpu,
            "args": [],
            "env": {},
        }
        for gpu in range(4)
    ]


def changed(system, name, replica):
    """`replica` in the configuration of the change `name`.

    The base with that change alone.
    """
    replica = dict(replica, args=[], env={})
    if name == "option":
        replica["args"] = (
            ["--max-num-seqs", "128"]
            if system == "vllm"
            else ["--max-running-requests", "128"]
        )
    elif name == "kernel":
        replica["args"] = (
            ["--moe-backend", "triton"]
            if system == "vllm"
            else ["--moe-runner-backend", "triton"]
        )
    elif name == "schedule":
        replica["args"] = (
            ["--scheduling-policy", "priority"]
            if system == "vllm"
            else ["--schedule-policy", "fcfs"]
        )
    elif name == "weights-in-place":
        replica["env"] = {"MODEL": RESAVED}
    elif name == "weights-nvfp4":
        replica["env"] = {"MODEL": NVFP4}
    return replica


def command(system, replica):
    script = "vllm-serve.sh" if system == "vllm" else "sglang-serve.sh"
    args = [str(SCRIPTS / script), str(replica["port"])]
    tp = len(replica["gpus"].split(","))
    if tp > 1:
        args += (
            ["--tensor-parallel-size", str(tp)]
            if system == "vllm"
            else ["--tp", str(tp)]
        )
    return args + replica["args"]


def nginx_conf(state, port, replicas, down):
    servers = "\n".join(
        f"        server "
        f"{replica_address(r)}:{r['port']}"
        f"{' down' if r['name'] in down else ''};"
        for r in replicas
    )
    (state / "nginx.conf").write_text(f"""worker_processes 8;
pid {state}/nginx.pid;
error_log {state}/nginx-error.log;
events {{ worker_connections 4096; }}
http {{
    access_log {state}/nginx-access.log;
    log_format upstreams '$msec $request_time $upstream_addr $status';
    access_log {state}/nginx-upstreams.log upstreams;
    upstream replicas {{
{servers}
    }}
    server {{
        listen 127.0.0.1:{port};
        location / {{
            proxy_pass http://replicas;
            proxy_http_version 1.1;
            proxy_set_header Connection "";
            proxy_buffering off;
            proxy_read_timeout 3600s;
            proxy_next_upstream error timeout http_502 http_503;
        }}
    }}
}}
""")


# The hosts' addresses: ssh reaches them by name, nginx and HTTP clients by
# address.
ADDRESS = {
    LOCAL: "127.0.0.1",
    REMOTE: os.environ.get("RANK0_ADDR", "10.244.15.213"),
}


def replica_address(replica):
    return ADDRESS[replica["host"]]


def start(system, state, replica):
    """Starts one replica in a process group of its own.

    Its pid goes into the replica record.
    """
    log = state / f"{replica['name']}-{int(time.time())}.log"
    environment = " ".join(f"{k}={v}" for k, v in replica["env"].items())
    argv = " ".join(f"'{a}'" for a in command(system, replica))
    shell = (
        f"CUDA_VISIBLE_DEVICES={replica['gpus']} {environment} setsid "
        f"{argv} > {log} 2>&1 & echo "
        f"$!"
    )
    if replica["host"] == LOCAL:
        pid = subprocess.run(
            ["bash", "-c", shell], capture_output=True, text=True
        ).stdout.strip()
    else:
        pid = subprocess.run(
            ["ssh", replica["host"], f"cd /tmp; {shell}"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    replica["pid"] = int(pid)
    replica["log"] = str(log)


def stop(replica):
    """SIGTERM to the replica's process group, SIGKILL after 30 s."""
    group = f"-{replica['pid']}"
    script = (
        f"kill -TERM -- {group} 2>/dev/null; for i in $(seq 150); do "
        f"kill -0 -- {group} 2>/dev/null || exit 0; sleep 0.2; done; "
        f"kill -KILL -- {group}"
    )
    if replica["host"] == LOCAL:
        subprocess.run(["bash", "-c", script])
    else:
        subprocess.run(["ssh", replica["host"], script])


def url(replica, path):
    return f"http://{replica_address(replica)}:{replica['port']}{path}"


def wait_ready(replica):
    while True:
        try:
            with urllib.request.urlopen(
                url(replica, "/health"), timeout=5
            ) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)


def first_token(replica):
    body = json.dumps(
        {
            "model": "Qwen3.6-35B-A3B",
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_completion_tokens": 8,
            "temperature": 0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(
        url(replica, "/v1/chat/completions"),
        body,
        {"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                choices = json.loads(line[6:]).get("choices") or [{}]
                if choices[0].get("delta", {}).get("content"):
                    return time.time()
    raise RuntimeError("the probe received no token")


def running(system, replica):
    """The replica's requests running or waiting, from its metrics."""
    names = (
        ("vllm:num_requests_running", "vllm:num_requests_waiting")
        if system == "vllm"
        else ("sglang:num_running_reqs", "sglang:num_queue_reqs")
    )
    with urllib.request.urlopen(
        url(replica, "/metrics"), timeout=5
    ) as response:
        total = 0.0
        for line in response.read().decode().splitlines():
            if line.startswith(names):
                total += float(line.rsplit(" ", 1)[1])
        return total


def drain(system, replica):
    deadline = time.time() + DRAIN_S
    while time.time() < deadline:
        try:
            if running(system, replica) == 0:
                return True
        except Exception:
            return True
        time.sleep(0.5)
    return False


def reload_nginx(state):
    subprocess.run(
        ["nginx", "-c", str(state / "nginx.conf"), "-s", "reload"], check=True
    )


def save(state, config, replicas, down):
    (state / "replicas.json").write_text(
        json.dumps({"replicas": replicas, "down": sorted(down)}, indent=1)
    )
    nginx_conf(state, config["port"], replicas, down)


def serve(state):
    config = json.loads((state / "config.json").read_text())
    system = config["system"]
    replicas = base_replicas()
    for replica in replicas:
        start(system, state, replica)
    save(state, config, replicas, set())
    for replica in replicas:
        wait_ready(replica)
    nginx = subprocess.Popen(
        ["nginx", "-c", str(state / "nginx.conf"), "-g", "daemon off;"]
    )

    def shutdown(signum, frame):
        current = json.loads((state / "replicas.json").read_text())["replicas"]
        for replica in current:
            stop(replica)
        nginx.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    nginx.wait()


def mark(state, window):
    with open(state / "windows.jsonl", "a") as out:
        out.write(json.dumps(window) + "\n")
    print(json.dumps(window), flush=True)


def replace(system, state, config, replicas, down, old, new, name):
    """One replica out, `new` (a list of replicas) in its place.

    The window covers both.
    """
    begin = time.time()
    for replica in old:
        down.add(replica["name"])
    save(state, config, replicas, down)
    reload_nginx(state)
    # nginx's old workers hand requests they already accepted to the upstream
    # for a moment.
    time.sleep(2)
    drained = all(drain(system, replica) for replica in old)
    for replica in old:
        stop(replica)
    stopped = time.time()
    for replica in new:
        start(system, state, replica)
    for replica in new:
        wait_ready(replica)
    ready = time.time()
    token = max((first_token(replica) for replica in new), default=time.time())
    names = {replica["name"] for replica in old}
    label = "+".join(sorted(names or {replica["name"] for replica in new}))
    replicas[:] = [r for r in replicas if r["name"] not in names] + new
    for replica in old:
        down.discard(replica["name"])
    save(state, config, replicas, down)
    reload_nginx(state)
    mark(
        state,
        {
            "name": f"{name}/{label}",
            "start": begin,
            "end": time.time(),
            "drained": drained,
            "stopped_s": stopped - begin,
            "ready_s": ready - begin,
            "first_token_s": token - begin,
            "out_of_service_gpus": sum(len(r["gpus"].split(",")) for r in old),
        },
    )


def change(state, name):
    config = json.loads((state / "config.json").read_text())
    system = config["system"]
    record = json.loads((state / "replicas.json").read_text())
    replicas, down = record["replicas"], set(record["down"])
    begin = time.time()
    if name == "model-code":
        path = SITE[system] / MODEL_FILE[system]
        text = path.read_text()
        if MARKER not in text:
            path.write_text(text + MARKER)
    if name == "weights-in-place" and system == "sglang":
        # SGLang changes the weights in place without a restart.
        for replica in list(replicas):
            start_s = time.time()
            body = json.dumps({"model_path": RESAVED}).encode()
            request = urllib.request.Request(
                url(replica, "/update_weights_from_disk"),
                body,
                {"content-type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=1800) as response:
                answer = response.read().decode()
            mark(
                state,
                {
                    "name": f"{name}/{replica['name']}",
                    "start": start_s,
                    "end": time.time(),
                    "answer": answer[:300],
                    "out_of_service_gpus": 0,
                },
            )
    elif name == "mesh":
        # Two TP1 replicas become one TP2 replica, twice.
        for pair in (("r0", "r1"), ("r2", "r3")):
            old = [r for r in replicas if r["name"] in pair]
            gpus = ",".join(r["gpus"] for r in old)
            new = [
                {
                    "name": f"tp2-{pair[0]}",
                    "host": LOCAL,
                    "gpus": gpus,
                    "port": old[0]["port"],
                    "args": [],
                    "env": {},
                }
            ]
            replace(system, state, config, replicas, down, old, new, name)
    elif name == "gpu":
        # Back to four TP1 replicas, then one removed and added again.
        for replica in [r for r in replicas if r["name"].startswith("tp2-")]:
            first, second = (int(g) for g in replica["gpus"].split(","))
            new = [
                b for b in base_replicas() if int(b["gpus"]) in (first, second)
            ]
            replace(
                system,
                state,
                config,
                replicas,
                down,
                [replica],
                new,
                f"{name}/restore",
            )
        victim = [r for r in replicas if r["name"] == "r3"]
        replace(
            system, state, config, replicas, down, victim, [], f"{name}/remove"
        )
        replace(
            system,
            state,
            config,
            replicas,
            down,
            [],
            [dict(victim[0], args=[], env={})],
            f"{name}/add",
        )
    elif name == "host":
        added = [
            {
                "name": f"h{gpu}",
                "host": REMOTE,
                "gpus": str(gpu),
                "port": BASE_PORT + 10 + gpu,
                "args": [],
                "env": {},
            }
            for gpu in range(2)
        ]
        replace(system, state, config, replicas, down, [], added, f"{name}/add")
        time.sleep(60)
        replace(
            system, state, config, replicas, down, added, [], f"{name}/remove"
        )
    elif name == "killed":
        victim = [r for r in replicas if r["name"] == "r0"][0]
        begin = time.time()
        if victim["host"] == LOCAL:
            subprocess.run(["bash", "-c", f"kill -KILL -- -{victim['pid']}"])
        replicas[:] = [r for r in replicas if r["name"] != "r0"]
        restarted = dict(victim)
        start(system, state, restarted)
        wait_ready(restarted)
        token = first_token(restarted)
        replicas.append(restarted)
        save(state, config, replicas, down)
        mark(
            state,
            {
                "name": f"{name}/r0",
                "start": begin,
                "end": time.time(),
                "first_token_s": token - begin,
                "out_of_service_gpus": 1,
            },
        )
    else:
        # Every replica in turn into the change's configuration (`executable`:
        # the same one again).
        for replica in sorted(replicas, key=lambda r: r["name"]):
            replace(
                system,
                state,
                config,
                replicas,
                down,
                [replica],
                [changed(system, name, replica)],
                name,
            )
    if name == "model-code":
        path = SITE[system] / MODEL_FILE[system]
        path.write_text(path.read_text().replace(MARKER, ""))
    print(json.dumps({"change": name, "seconds": time.time() - begin}))


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(Path(sys.argv[2]))
    else:
        change(Path(sys.argv[2]), sys.argv[3])
