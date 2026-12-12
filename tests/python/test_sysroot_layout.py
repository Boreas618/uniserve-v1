"""The sysroot an installation holds is a workspace Cargo loads as it is.

``setup.py`` installs the sysroot (``sysroot_files()``) under
``<prefix>/share/hlse``, and the installed executable reads the built-in
packages there with ``cargo metadata --locked``: the sysroot's lockfile must
already be the one its workspace resolves to, or every start of an
installation fails before it serves.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

#: The checkout holding these tests and its ``setup.py``.
REPOSITORY = Path(__file__).resolve().parents[2]


def test_the_installed_sysroot_loads_with_its_lockfile_unchanged(
    tmp_path: Path,
) -> None:
    """The files ``sysroot_files()`` installs, laid out as an installation
    lays them out, load with ``cargo metadata --locked`` (which refuses a
    lockfile it would have to change) from the built-in packages.
    """  # noqa: D205
    spec = importlib.util.spec_from_file_location(
        "hlse_setup", REPOSITORY / "setup.py"
    )
    assert spec is not None and spec.loader is not None
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)

    # Each entry is a directory relative to the prefix, with the files it
    # holds named relative to the repository.
    for directory, files in setup.sysroot_files():
        target = tmp_path / directory
        target.mkdir(parents=True, exist_ok=True)
        for file in files:
            shutil.copyfile(REPOSITORY / file, target / Path(file).name)

    sysroot = tmp_path / setup.DATADIR
    subprocess.run(
        ["cargo", "metadata", "--locked", "--offline", "--format-version=1"],
        cwd=sysroot / "packages" / "builtins",
        check=True,
        stdout=subprocess.DEVNULL,
    )
