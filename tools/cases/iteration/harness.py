"""Runs Qwen Code 0.28.4 against case 1's serving deployment for the run budget.

The protocol is artifacts/cases/iteration/protocol.md and the task prompt is
artifacts/cases/iteration/harness-task.md.

Launched on rank-0 by `evoserve-eval` as a timeline change (or standalone)
while the chat load runs against http://127.0.0.1:18791. Records:
- `harness/session-NN.jsonl`: Qwen Code stream-json transcript (every turn,
  tool call, file edit timestamp, and API error if any);
- `harness/openai-logs/`: Qwen Code's raw OpenAI API request/response logs
  (for pass item 5: verifying zero failed, closed, or truncated harness calls);
- `harness/stats-snapshots.jsonl`: 60-second `evoserve stats` snapshots;
- `harness/stats-full.txt`: end-of-run 60-second windowed `evoserve stats` dump;
- `harness/iterations.md` and `harness/git-log.txt`: copies of the harness's
  log and final checkout state.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("EVOSERVE_ROOT", HERE.parents[2]))
ARTIFACTS = Path(os.environ.get("EVOSERVE_ARTIFACTS_DIR", REPO / "artifacts"))
CASES_WORK = Path(
    os.environ.get("EVOSERVE_CASES_WORK", REPO / "target/agents/cases")
)
TOOLS_BIN = os.environ.get(
    "EVOSERVE_TOOLS_BIN", "/root/.cargo/bin:/workspace/tools/uv"
)
WORK = CASES_WORK / "iteration"
NODE = Path(os.environ.get("NODE_BIN", "/usr/local/bin/node"))
QWEN = (
    CASES_WORK / "envs" / "qwen-code-0.28.4" / "node_modules" / ".bin" / "qwen"
)
TASK_MD = ARTIFACTS / "cases" / "iteration" / "harness-task.md"


def build_prompt(session: int, checkout: Path) -> str:
    task = TASK_MD.read_text().strip()
    details = (
        f"\n\nEnvironment notes:\n"
        f"- Working repository: `{checkout}` (current directory `.`).\n"
        f"- Deployment command: `evoserve serve .`\n"
        f"- Metrics command: `evoserve stats .` "
        f"(supports `--last SECONDS --every SECONDS`).\n"
        f"- Editable packages: `qwen36-mtp/`, `qwen36/` (`Model`), "
        f"`speculation/` (`Schedule`), `graph-runner/` (`Runner`), "
        f"`accept/` and `f16-weights/` (`Kernel`), "
        f"plus `src/main.rs` and `Cargo.toml`.\n"
        f"- Before editing, check `git status` and record kept changes.\n"
    )
    if session == 1:
        return task + details
    return (
        task
        + details
        + f"\nThis is continuation session {session}. Read `iterations.md`, "
        f"`git status`, and `evoserve stats .`, then continue iterating to "
        f"further reduce output-token latency until stopped.\n"
    )


def poll_stats(
    evoserve_bin: Path,
    checkout: Path,
    out_jsonl: Path,
    stop: threading.Event,
) -> None:
    """Samples `evoserve stats` every 60 s so 60 s windows persist live."""
    while not stop.is_set():
        ts = time.time()
        try:
            res = subprocess.run(
                [
                    str(evoserve_bin),
                    "stats",
                    str(checkout),
                    "--last",
                    "60",
                    "--every",
                    "60",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            record = {
                "timestamp": ts,
                "returncode": res.returncode,
                "stdout": res.stdout,
                "stderr": res.stderr,
            }
        except Exception as exc:  # noqa: BLE001
            record = {"timestamp": ts, "error": str(exc)}
        with out_jsonl.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        stop.wait(60.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-s", type=float, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18791/v1")
    parser.add_argument("--model", default="Qwen3.6-35B-A3B")
    parser.add_argument("--checkout", type=Path, default=WORK / "checkout")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.out or (WORK / "run" / "harness")
    openai_logs = run_dir / "openai-logs"
    qwen_home = WORK / "qwen-home"
    run_dir.mkdir(parents=True, exist_ok=True)
    openai_logs.mkdir(parents=True, exist_ok=True)
    qwen_home.mkdir(parents=True, exist_ok=True)

    evoserve_bin = WORK / "bin" / "evoserve"
    deadline = time.monotonic() + args.duration_s
    started = time.time()

    stop_stats = threading.Event()
    poller = threading.Thread(
        target=poll_stats,
        args=(
            evoserve_bin,
            args.checkout,
            run_dir / "stats-snapshots.jsonl",
            stop_stats,
        ),
        daemon=True,
    )
    poller.start()

    env = os.environ.copy()
    env.update(
        {
            "HOME": str(qwen_home),
            "PATH": (
                f"{WORK / 'bin'}:/usr/local/bin:{TOOLS_BIN}:/usr/bin:/bin"
            ),
            "OPENAI_BASE_URL": args.base_url,
            "OPENAI_API_KEY": "evoserve-local",
            "OPENAI_MODEL": args.model,
            "TMPDIR": str(WORK / "tmp"),
            "CARGO_BUILD_JOBS": "48",
            "MAX_JOBS": "16",
        }
    )

    sessions_meta: list[dict] = []
    active_proc: subprocess.Popen | None = None
    stopping = False

    def handle_signal(signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True
        if active_proc is not None and active_proc.poll() is None:
            active_proc.terminate()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    session = 0
    try:
        while not stopping:
            remaining = int(deadline - time.monotonic())
            if remaining < 15:
                break
            session += 1
            prompt = build_prompt(session, args.checkout)
            stdout_path = run_dir / f"session-{session:02d}.jsonl"
            stderr_path = run_dir / f"session-{session:02d}.stderr.log"
            cmd = [
                str(NODE),
                str(QWEN),
                "--auth-type",
                "openai",
                "--openai-base-url",
                args.base_url,
                "--openai-api-key",
                "evoserve-local",
                "--model",
                args.model,
                "--approval-mode",
                "yolo",
                "--bare",
                "--output-format",
                "stream-json",
                "--openai-logging",
                "--openai-logging-dir",
                str(openai_logs),
                "--max-wall-time",
                f"{remaining}s",
                "-p",
                prompt,
            ]
            t0 = time.time()
            with (
                stdout_path.open("w") as out_fh,
                stderr_path.open("w") as err_fh,
            ):
                active_proc = subprocess.Popen(
                    cmd,
                    cwd=str(args.checkout),
                    env=env,
                    stdout=out_fh,
                    stderr=err_fh,
                    start_new_session=True,
                )
                try:
                    rc = active_proc.wait(timeout=remaining + 30)
                except subprocess.TimeoutExpired:
                    os.killpg(active_proc.pid, signal.SIGTERM)
                    try:
                        rc = active_proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(active_proc.pid, signal.SIGKILL)
                        rc = active_proc.wait()
            t1 = time.time()
            active_proc = None
            sessions_meta.append(
                {
                    "session": session,
                    "start_s": t0,
                    "end_s": t1,
                    "returncode": rc,
                    "stdout": str(stdout_path),
                    "stderr": str(stderr_path),
                }
            )
            # Exit code 55 is Qwen Code's wall-time budget completion.
            if stopping or deadline - time.monotonic() < 15:
                break
            time.sleep(5.0)
    finally:
        stop_stats.set()
        poller.join(timeout=5.0)
        elapsed = int(max(60, time.time() - started + 60))
        try:
            full_stats = subprocess.run(
                [
                    str(evoserve_bin),
                    "stats",
                    str(args.checkout),
                    "--last",
                    str(elapsed),
                    "--every",
                    "60",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            (run_dir / "stats-full.txt").write_text(
                full_stats.stdout
                + (
                    "\n--- stderr ---\n" + full_stats.stderr
                    if full_stats.stderr
                    else ""
                )
            )
        except Exception as exc:  # noqa: BLE001
            (run_dir / "stats-full.txt").write_text(f"error: {exc}\n")

        iterations_md = args.checkout / "iterations.md"
        if iterations_md.exists():
            shutil.copy2(iterations_md, run_dir / "iterations.md")
        git_log = subprocess.run(
            ["git", "-C", str(args.checkout), "log", "--stat", "-n", "50"],
            capture_output=True,
            text=True,
            check=False,
        )
        (run_dir / "git-log.txt").write_text(git_log.stdout)
        git_diff = subprocess.run(
            ["git", "-C", str(args.checkout), "diff"],
            capture_output=True,
            text=True,
            check=False,
        )
        (run_dir / "git-diff.txt").write_text(git_diff.stdout)
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "start_s": started,
                    "end_s": time.time(),
                    "duration_s": args.duration_s,
                    "sessions": sessions_meta,
                },
                indent=2,
            )
        )

    print(
        f"harness finished: {len(sessions_meta)} session(s), "
        f"elapsed {time.time() - started:.1f}s, logs in {run_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
