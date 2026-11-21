"""Case 2's baselines: a static prefill/decode split of vLLM or SGLang.

The protocol is ../shape/protocol.md: six TP1 instances over rank-0 and rank-4
behind the system's own proxy or router.

`serve STATE` starts the split of STATE/config.json (`system`, `prefill` k,
`port` of the proxy): prefill instances on the GPUs in the order rank-4 GPU
0..3 then rank-0 GPU 0..1, decode instances on the rest; then vLLM's toy proxy
(tag v0.34.0) or sglang-router 0.3.2 in its P/D mode. It stops everything when
it is stopped. `resplit STATE k` changes the split to k prefill instances by
restart (see `resplit`); its window `{"name", "start", "end"}` is appended to
STATE/windows.jsonl.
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
REPO = Path(os.environ.get("EVOSERVE_ROOT", SCRIPTS.parents[2]))
CASES_WORK = Path(
    os.environ.get("EVOSERVE_CASES_WORK", REPO / "target/agents/cases")
)
ENVS = CASES_WORK / "envs"

_hosts = [
    h.strip()
    for h in os.environ.get("EVOSERVE_HOSTS", "").split(",")
    if h.strip()
]
# The host the deployment's supervisor and proxy run on.
LOCAL = os.environ.get("RANK4", _hosts[0] if _hosts else "rank-4")
REMOTE = os.environ.get(
    "RANK0", _hosts[1] if len(_hosts) > 1 else "rank-0"
)
ADDRESS = {
    REMOTE: os.environ.get("RANK0_ADDR", "10.244.15.213"),
    LOCAL: os.environ.get("RANK4_ADDR", "10.244.19.78"),
}
SLOTS = [(LOCAL, gpu) for gpu in range(4)] + [
    (REMOTE, gpu) for gpu in range(2)
]
PORT = 18710
SIDE_PORT = 5600
BOOTSTRAP_PORT = 8998
# The hosts' active InfiniBand ports (mlx5_2 is Ethernet, mlx5_5 to mlx5_9 are
# down).
IB_DEVICES = ["mlx5_0", "mlx5_1", "mlx5_3", "mlx5_4"]


def instances(k, slots=None):
    """The instances of the split kP(n-k)D over `slots`.

    The six GPUs unless a smoke names fewer.
    """
    return [
        {
            "index": i,
            "host": host,
            "gpu": gpu,
            "role": "prefill" if i < k else "decode",
            "port": PORT + i,
            "address": ADDRESS[host],
        }
        for i, (host, gpu) in enumerate(slots or SLOTS)
    ]


def command(system, instance):
    if system == "vllm":
        transfer = json.dumps(
            {"kv_connector": "NixlConnector", "kv_role": "kv_both"}
        )
        env = (
            "VLLM_SSM_CONV_STATE_LAYOUT=DS "
            f"UCX_NET_DEVICES={','.join(d + ':1' for d in IB_DEVICES)} "
            f"VLLM_NIXL_SIDE_CHANNEL_PORT={SIDE_PORT + instance['index']} "
            f"VLLM_NIXL_SIDE_CHANNEL_HOST={instance['address']}"
        )
        return env, [
            str(SCRIPTS / "vllm-serve.sh"),
            str(instance["port"]),
            "--kv-transfer-config",
            transfer,
        ]
    return "", [
        str(SCRIPTS / "sglang-serve.sh"),
        str(instance["port"]),
        "--disaggregation-mode",
        instance["role"],
        "--disaggregation-transfer-backend",
        "mooncake",
        "--disaggregation-bootstrap-port",
        str(BOOTSTRAP_PORT + instance["index"]),
        "--disaggregation-ib-device",
        ",".join(IB_DEVICES),
        # Both roles must page the KV cache alike. Left to itself the prefill
        # role takes the Triton attention backend with pages of 1 token and the
        # decode role TRT-LLM's with 64, which SGLang refuses to pair; both
        # take the decode role's choice.
        "--attention-backend",
        "trtllm_mha",
        "--page-size",
        "64",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
    ]


def run_on(host, script):
    if host == LOCAL:
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True
        ).stdout.strip()
    return subprocess.run(
        ["ssh", host, script], capture_output=True, text=True
    ).stdout.strip()


def start(system, state, instance):
    env, argv = command(system, instance)
    log = (
        state / f"{instance['role']}-{instance['index']}-{int(time.time())}.log"
    )
    quoted = " ".join(f"'{a}'" for a in argv)
    script = (
        f"cd /tmp; CUDA_VISIBLE_DEVICES={instance['gpu']} {env} setsid "
        f"{quoted} > {log} 2>&1 & echo "
        f"$!"
    )
    instance["pid"] = int(run_on(instance["host"], script))
    instance["log"] = str(log)


def stop(instance):
    group = f"-{instance['pid']}"
    run_on(
        instance["host"],
        f"kill -TERM -- {group} 2>/dev/null; for i in $(seq 150); do kill -0 "
        f"-- {group} 2>/dev/null || exit 0; sleep 0.2; done; kill -KILL -- "
        f"{group}",
    )


def wait_ready(instance):
    while True:
        try:
            with urllib.request.urlopen(
                f"http://{instance['address']}:{instance['port']}/health",
                timeout=5,
            ) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)


def proxy_command(system, port, members):
    prefill = [m for m in members if m["role"] == "prefill"]
    decode = [m for m in members if m["role"] == "decode"]
    if system == "vllm":
        return [
            str(ENVS / "vllm-0.34.0/bin/python"),
            str(SCRIPTS / "vendor/vllm-v0.34.0-toy_proxy_server.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--prefiller-hosts",
            *[m["address"] for m in prefill],
            "--prefiller-ports",
            *[str(m["port"]) for m in prefill],
            "--decoder-hosts",
            *[m["address"] for m in decode],
            "--decoder-ports",
            *[str(m["port"]) for m in decode],
        ]
    argv = [
        str(ENVS / "sglang-0.5.23/bin/python"),
        "-m",
        "sglang_router.launch_router",
        "--pd-disaggregation",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    for m in prefill:
        argv += [
            "--prefill",
            f"http://{m['address']}:{m['port']}",
            str(BOOTSTRAP_PORT + m["index"]),
        ]
    for m in decode:
        argv += ["--decode", f"http://{m['address']}:{m['port']}"]
    return argv


def start_proxy(system, state, config, members):
    log = open(state / f"proxy-{int(time.time())}.log", "w")
    return subprocess.Popen(
        proxy_command(system, config["port"], members),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def save(state, members, proxy):
    (state / "instances.json").write_text(
        json.dumps({"instances": members, "proxy": proxy.pid}, indent=1)
    )


def serve(state):
    config = json.loads((state / "config.json").read_text())
    system = config["system"]
    members = instances(config["prefill"], config.get("slots"))
    for instance in members:
        start(system, state, instance)
    for instance in members:
        wait_ready(instance)
    proxy = start_proxy(system, state, config, members)
    save(state, members, proxy)

    def shutdown(signum, frame):
        record = json.loads((state / "instances.json").read_text())
        for instance in record["instances"]:
            stop(instance)
        subprocess.run(["kill", "-TERM", "--", f"-{record['proxy']}"])
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    while True:
        time.sleep(3600)


def restart_proxy(system, state, config, members, old_pid):
    subprocess.run(["kill", "-TERM", "--", f"-{old_pid}"])
    proxy = start_proxy(system, state, config, members)
    # The proxy serves once it answers its health route.
    path = "/healthcheck" if system == "vllm" else "/health"
    while True:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{config['port']}{path}", timeout=5
            ) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        time.sleep(0.2)
    save(state, members, proxy)
    return proxy.pid


def resplit(state, k):
    """Changes the split to kP(8-k)D by restart.

    Neither proxy changes its membership while it runs, so the proxy
    restarts with the new split. A vLLM instance with `kv_both` takes
    either role, so vLLM restarts its proxy alone; an SGLang instance's
    role is a launch option, so SGLang restarts its router without the
    instances that change, restarts them in their other role, and restarts
    the router with all eight. The window runs from the first stop to the
    last restart's end.
    """
    config = json.loads((state / "config.json").read_text())
    system = config["system"]
    record = json.loads((state / "instances.json").read_text())
    members, proxy_pid = record["instances"], record["proxy"]
    target = {i["index"]: i["role"] for i in instances(k, config.get("slots"))}
    moving = [m for m in members if m["role"] != target[m["index"]]]
    begin = time.time()
    if system == "sglang":
        staying = [m for m in members if m not in moving]
        proxy_pid = restart_proxy(system, state, config, staying, proxy_pid)
        for instance in moving:
            stop(instance)
            instance["role"] = target[instance["index"]]
            start(system, state, instance)
        for instance in moving:
            wait_ready(instance)
    else:
        for instance in moving:
            instance["role"] = target[instance["index"]]
    proxy_pid = restart_proxy(system, state, config, members, proxy_pid)
    window = {
        "name": f"resplit-{k}",
        "start": begin,
        "end": time.time(),
        "moved": [m["index"] for m in moving],
    }
    with open(state / "windows.jsonl", "a") as out:
        out.write(json.dumps(window) + "\n")
    print(json.dumps(window), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(Path(sys.argv[2]))
    else:
        resplit(Path(sys.argv[2]), int(sys.argv[3]))
