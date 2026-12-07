"""The root directory of a session of HLSE's tests.

pytest roots a session before it loads the plugin, so the value of a plugin
option such as ``--hlse PATH`` counts as a path when pytest looks for the
configuration file that roots the session. A session rooted in another
checkout than the one holding its tests is refused with the remedy.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

#: The support package holding ``hlse_testing.plugin`` in this checkout.
SUPPORT = Path(__file__).resolve().parents[1] / "support" / "src"


def _pytest(checkout: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """A pytest session run in `checkout` over its one test, with `args`."""
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{SUPPORT}{os.pathsep}{existing}" if existing else str(SUPPORT)
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "hlse_testing.plugin",
            *args,
        ],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_session_rooted_in_another_checkout_is_refused(
    tmp_path: Path,
) -> None:
    # Two checkouts, each a pytest project; the program the run names lies in
    # the other one's `target`.
    other = tmp_path / "other"
    (other / "target").mkdir(parents=True)
    (other / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    program = other / "target" / "hlse"
    program.write_text("")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    (checkout / "test_one.py").write_text("def test_one():\n    pass\n")

    refused = _pytest(checkout, "--hlse", str(program), "test_one.py")
    assert refused.returncode == pytest.ExitCode.USAGE_ERROR, refused.stdout
    assert "--rootdir" in refused.stderr

    rooted = _pytest(
        checkout,
        f"--rootdir={checkout}",
        "--hlse",
        str(program),
        "test_one.py",
    )
    assert rooted.returncode == pytest.ExitCode.OK, rooted.stdout
    stated = _pytest(checkout, f"--hlse={program}", "test_one.py")
    assert stated.returncode == pytest.ExitCode.OK, stated.stdout
