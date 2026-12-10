"""The repository's verification wrappers fail when a prerequisite fails.

Each wrapper interprets the output of a tool it runs: a dependency graph from
``cargo tree`` or ``cargo metadata``, a Verus log, the Storage Server's tests
and the traces they record. A wrapper may report success only from evidence
that the tool ran and produced what the wrapper claims to check, so each case
injects a failing or empty tool through ``PATH`` and expects a non-zero exit
without the wrapper's success line; a control with the tool's expected output
shows the wrapper still passes and still rejects a real finding.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
VERUS_CORE = ROOT / "tools" / "verification" / "scripts" / "verus_core.sh"
VERUS_RUNNER = ROOT / "tools" / "verification" / "scripts" / "verus.sh"
MANIFEST_RUNNER = ROOT / "tools" / "verification" / "scripts" / "runner.py"
STORAGE_TESTS = (
    ROOT / "tools" / "verification" / "device-storage" / "scripts" / "tests.sh"
)

# A tool that fails as cargo does on an unreadable workspace.
FAILING = '#!/bin/sh\necho "error: injected failure" >&2\nexit 101\n'

# `cargo tree -p CRATE ...`: the crate's root line, and the edge
# `$EDGE_TO` below it when CRATE is `$EDGE_FROM`.
TREE = """\
#!/bin/sh
crate=$3
echo "$crate v1.0.0 (/workspace-of-the-fake/$crate)"
if [ "$crate" = "${EDGE_FROM:-}" ]; then
    echo "└── $EDGE_TO v1.0.0"
fi
"""


def _tools(directory: Path, **scripts: str) -> Path:
    """A directory of executables named by `scripts`, each with its text."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in scripts.items():
        path = directory / name
        path.write_text(text)
        path.chmod(0o755)
    return directory


def _run(
    command: list[str], tools: Path, tmp_path: Path, **env: str
) -> subprocess.CompletedProcess[str]:
    """`command` with `tools` first on PATH and no cargo home of its own.

    The verification scripts put `$CARGO_HOME/bin` before `PATH`, which would
    find the real cargo ahead of the injected one; an empty home has no `bin`.
    """
    environment = {
        **os.environ,
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "CARGO_HOME": str(tmp_path / "cargo-home"),
        **env,
    }
    return subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


# The in-place Verus proof of the core (`just verus-core`).


def _verus(results: str, ran: Path) -> str:
    """A Verus that records that it ran and prints `results`, exiting zero."""
    return f"#!/bin/sh\ntouch {ran}\necho '{results}'\nexit 0\n"


def test_verus_core_fails_before_the_proof_when_cargo_fails(
    tmp_path: Path,
) -> None:
    ran = tmp_path / "verus-ran"
    tools = _tools(
        tmp_path / "bin",
        cargo=FAILING,
        verus=_verus("verification results:: 9 verified, 0 errors", ran),
    )

    result = _run(
        [str(VERUS_CORE)],
        tools,
        tmp_path,
        VERUS=str(tools / "verus"),
        VERUS_LOGS=str(tmp_path / "logs"),
    )

    assert result.returncode != 0
    assert "cannot read the dependency graph of hlse-core" in result.stderr
    assert not ran.exists()


@pytest.mark.parametrize(
    ("results", "passes"),
    [
        ("verification results:: 3774 verified, 0 errors", True),
        ("verification results:: 0 verified, 0 errors", False),
        ("verification results:: 3764 verified, 10 errors", False),
        ("error: could not compile", False),
    ],
)
def test_verus_core_requires_a_results_line_with_functions_and_no_error(
    tmp_path: Path, results: str, passes: bool
) -> None:
    ran = tmp_path / "verus-ran"
    tools = _tools(tmp_path / "bin", cargo=TREE, verus=_verus(results, ran))

    result = _run(
        [str(VERUS_CORE)],
        tools,
        tmp_path,
        VERUS=str(tools / "verus"),
        VERUS_LOGS=str(tmp_path / "logs"),
    )

    assert ran.exists()
    assert (result.returncode == 0) is passes, result.stderr


# The Storage Server's tests checked against the device storage model.

# `cargo test`: passes, its test having recorded a trace file, as the
# integration tests' harness does under `$CARGO_TARGET_DIR/tmp`.
PASSING_TESTS = """\
#!/bin/sh
mkdir -p "$CARGO_TARGET_DIR/tmp/storage-traces/server.a_test"
echo record > "$CARGO_TARGET_DIR/tmp/storage-traces/server.a_test/trace-1"
echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"
"""

# `python3 trace.py RUN ...` accepting the run.
ACCEPTING = """\
#!/bin/sh
echo "accepted: server.a_test: 1 records, 1 steps"
exit 0
"""


def _storage_tests(
    tmp_path: Path, tools: Path
) -> subprocess.CompletedProcess[str]:
    return _run(
        [str(STORAGE_TESTS)],
        tools,
        tmp_path,
        CARGO_TARGET_DIR=str(tmp_path / "target"),
        TRACE_CHECKS=str(tmp_path / "checks"),
    )


def test_storage_tests_fail_when_the_tests_do_not_build(
    tmp_path: Path,
) -> None:
    tools = _tools(tmp_path / "bin", cargo=FAILING, python3=ACCEPTING)

    result = _storage_tests(tmp_path, tools)

    assert result.returncode != 0
    assert "cargo test -p storage-server --test it failed" in result.stderr


def test_storage_tests_fail_when_no_test_recorded_a_trace(
    tmp_path: Path,
) -> None:
    passing_without_traces = (
        "#!/bin/sh\necho 'test result: ok. 1 passed; 0 failed'\n"
    )
    tools = _tools(
        tmp_path / "bin", cargo=passing_without_traces, python3=ACCEPTING
    )

    result = _storage_tests(tmp_path, tools)

    assert result.returncode != 0
    assert "no test recorded a trace" in result.stderr


@pytest.mark.parametrize(
    ("checker", "passes"),
    [
        (ACCEPTING, True),
        # A checker that cannot start: exits 2 as argparse does, with no
        # verdict line of its own.
        ("#!/bin/sh\necho 'usage: trace.py' >&2\nexit 2\n", False),
        ("#!/bin/sh\nexit 0\n", False),
    ],
)
def test_storage_tests_count_a_run_only_with_its_verdict(
    tmp_path: Path, checker: str, passes: bool
) -> None:
    tools = _tools(tmp_path / "bin", cargo=PASSING_TESTS, python3=checker)

    result = _storage_tests(tmp_path, tools)

    assert (result.returncode == 0) is passes, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("results", "passes"),
    [
        ("verification results:: 177 verified, 0 errors", True),
        ("verification results:: 0 verified, 0 errors", False),
        ("verification results:: 176 verified, 1 errors", False),
    ],
)
def test_verus_runner_requires_verified_results_without_errors(
    tmp_path: Path, results: str, passes: bool
) -> None:
    ran = tmp_path / "verus-model-ran"
    tools = _tools(tmp_path / "bin", verus=_verus(results, ran))

    result = _run(
        [str(VERUS_RUNNER), "graph-lease"],
        tools,
        tmp_path,
        VERUS=str(tools / "verus"),
        VERUS_LOGS=str(tmp_path / "logs"),
    )

    assert ran.exists()
    assert (result.returncode == 0) is passes, result.stderr


def test_verification_manifests_validate() -> None:
    """Every verification model.toml manifest passes structural validation."""
    result = subprocess.run(
        ["python3", str(MANIFEST_RUNNER), "validate"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_active_verification_files_cite_only_existing_repo_paths() -> None:
    """Every repo path, Markdown link, or relative verification path cited in
    verification docs, specs, and scripts resolves to an existing file.
    """  # noqa: D205
    import re

    repo_path_pattern = re.compile(
        r"\b(?:core|backends|packages|cli|tests|tools)/[A-Za-z0-9_./-]+\.(?:rs|py|toml|tla|sh|json|cu)\b"
    )
    rel_path_pattern = re.compile(
        r"(?<![A-Za-z0-9_./-])(?:\.\./)?(?:scripts|properties|model|proof|configs)/[A-Za-z0-9_.-]+\.(?:sh|py|rs|tla|cfg|toml|smt2|sha256)\b"
    )
    md_link_pattern = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
    tracked = subprocess.check_output(
        ["git", "ls-files", "tools/verification/"], cwd=ROOT, text=True
    ).splitlines()
    missing: list[str] = []
    for rel in tracked:
        file_path = ROOT / rel
        text = file_path.read_text(errors="ignore")
        rel_parts = Path(rel).parts
        model_root = (
            ROOT / Path(*rel_parts[:3])
            if len(rel_parts) >= 4 and rel_parts[2] != "scripts"
            else ROOT / "tools" / "verification"
        )
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in repo_path_pattern.finditer(line):
                cited = match.group(0)
                if not (ROOT / cited).exists():
                    missing.append(f"{rel}:{lineno}: {cited}")
            if rel.endswith((".md", ".toml")):
                for match in rel_path_pattern.finditer(line):
                    cited = match.group(0)
                    if (
                        not (model_root / cited).exists()
                        and not (file_path.parent / cited).exists()
                    ):
                        missing.append(f"{rel}:{lineno}: {cited}")
            if rel.endswith(".md"):
                for match in md_link_pattern.finditer(line):
                    target = match.group(1).split("#", 1)[0]
                    if (
                        not target
                        or "://" in target
                        or target.startswith("mailto:")
                    ):
                        continue
                    if not (file_path.parent / target).exists():
                        missing.append(f"{rel}:{lineno}: link {target}")
    assert not missing, "\n".join(missing)
