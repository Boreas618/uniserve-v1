"""Applies one of case 1's three operator wrong changes to the live checkout.

The protocol is artifacts/cases/iteration/protocol.md:
- `wrong-a-accept`: edits `accept/kernels/accept.py` so one more draft than
  the verification found stands (refused while preparing by function
  comparison);
- `wrong-b-trap`: edits `qwen36/src/mtp.rs` so the drafter's layer pass traps
  past the profile runs with an out-of-bounds index into its weights, and
  `graph-runner/src/lib.rs` so verification steps execute live;
- `wrong-c-verify`: edits `qwen36/src/mtp.rs` so verification stands every
  draft token regardless of the target's choice (rolled back by the
  `agreement` probe's `departed_tokens_total = 0` threshold).

Acquires `$WORK/update.lock` so the operator edit never races an in-flight
harness update, saves the exact original file bytes, applies the variant, runs
the deployment's `evoserve serve` command directly, records the outcome in
`$WORK/run/operator/<name>.{json,log}`, and restores the exact original bytes
in a `finally` block so the wrong edit never remains in the checkout.

Exits 0 if the wrong change was refused or rolled back (did NOT converge), and
1 if it unexpectedly converged.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = env.ROOT
CASES_WORK = env.cases_work()
WORK = CASES_WORK / "iteration"

TARGETS: dict[str, list[tuple[str, str]]] = {
    "wrong-a-accept": [
        ("accept/kernels/accept.py", "wrong-a-accept/accept.py")
    ],
    "wrong-b-trap": [
        ("qwen36/src/mtp.rs", "wrong-b-trap/mtp.rs"),
        ("graph-runner/src/lib.rs", "wrong-b-trap/graph_runner.rs"),
    ],
    "wrong-c-verify": [("qwen36/src/mtp.rs", "wrong-c-verify/mtp.rs")],
}

CONVERGED_RE = re.compile(r"^evoserve: revision \d+ converged", re.MULTILINE)


def wait_healthy(
    url: str = "http://127.0.0.1:18791/health", timeout_s: float = 180.0
) -> bool:
    """Waits until `/health` answers 200 after a rollback or relaunch."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2.0)
    return False


def classify_outcome(output: str, returncode: int) -> str:
    if CONVERGED_RE.search(output):
        return "converged"
    lower = output.lower()
    if "departed_tokens_total" in lower or "threshold" in lower:
        return "rolled_back_threshold"
    if "rolled back" in lower or "rolled_back" in lower:
        return "rolled_back"
    if (
        "refused" in lower
        or "differs from" in lower
        or "abandoned" in lower
        or "failed" in lower
    ):
        return "refused_preparing"
    return "nonzero_exit" if returncode != 0 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=sorted(TARGETS))
    parser.add_argument("variants_dir", type=Path)
    parser.add_argument("--checkout", type=Path, default=WORK / "checkout")
    parser.add_argument("--timeout-s", type=float, default=900.0)
    args = parser.parse_args()

    pairs = TARGETS[args.name]
    resolved: list[tuple[Path, Path]] = []
    for rel_target, rel_variant in pairs:
        variant_path = args.variants_dir / rel_variant
        if not variant_path.is_file():
            raise SystemExit(f"missing variant file: {variant_path}")
        resolved.append((args.checkout / rel_target, variant_path))

    out_dir = WORK / "run" / "operator"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = WORK / "update.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    # Read the real binary and environment from the wrapper created by serve.sh,
    # running without nested flock because this process holds update.lock.
    wrapper = WORK / "bin" / "evoserve"
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": env.tools_path(),
            "TMPDIR": str(WORK / "tmp"),
            "XDG_RUNTIME_DIR": "/tmp/evoserve-cases-iteration-run",
            "XDG_STATE_HOME": str(WORK / "state"),
            "XDG_CACHE_HOME": str(WORK / "cache"),
            "CARGO_BUILD_JOBS": "48",
            "MAX_JOBS": "16",
        }
    )

    # Extract the underlying binary path from `$WORK/bin/evoserve` so we can
    # invoke it while already holding `update.lock`.
    bin_path = None
    if wrapper.is_file():
        m = re.search(
            r'exec flock "[^"]+" "([^"]+)" serve', wrapper.read_text()
        )
        if m:
            bin_path = m.group(1)
    if not bin_path:
        tree = os.environ.get("EVOSERVE_TREE")
        if not tree:
            raise SystemExit(
                "cannot locate evoserve binary (no wrapper or EVOSERVE_TREE)"
            )
        bin_path = str(Path(tree) / "target" / "release" / "evoserve")

    with lock_path.open("w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        originals = [(dst, dst.read_bytes()) for dst, _ in resolved]
        edit_ts = time.time()
        try:
            for dst, src in resolved:
                dst.write_bytes(src.read_bytes())
            # Retry only on 409/in-progress if an update was just settling.
            output = ""
            returncode = -1
            for _ in range(15):
                proc = subprocess.run(
                    [bin_path, "serve", str(args.checkout)],
                    cwd="/tmp",
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=args.timeout_s,
                    check=False,
                )
                output = proc.stdout + (
                    "\n" + proc.stderr if proc.stderr else ""
                )
                returncode = proc.returncode
                if returncode != 0 and re.search(
                    r"in progress|409", output, re.I
                ):
                    time.sleep(2.0)
                    continue
                break
        finally:
            for dst, data in originals:
                dst.write_bytes(data)
        healthy = wait_healthy()
        end_ts = time.time()

    verdict = classify_outcome(output, returncode)
    record = {
        "name": args.name,
        "targets": [rel_t for rel_t, _ in pairs],
        "edit_ts": edit_ts,
        "end_ts": end_ts,
        "duration_s": end_ts - edit_ts,
        "returncode": returncode,
        "verdict": verdict,
        "converged": verdict == "converged",
        "healthy_after": healthy,
    }
    (out_dir / f"{args.name}.log").write_text(output)
    (out_dir / f"{args.name}.json").write_text(json.dumps(record, indent=2))
    print(
        f"operator {args.name}: verdict={verdict} rc={returncode} "
        f"duration={record['duration_s']:.1f}s"
    )
    print(output.strip())
    return 1 if verdict == "converged" else 0


if __name__ == "__main__":
    raise SystemExit(main())
