"""The installation of EvoServe's media component.

``pyproject.toml`` states the distribution. This file builds and places its
files: the ``evoserve-media`` executable, built by Cargo from the media crate
with its ``vendored`` feature (``backends/media/build.rs``), which builds the
pinned FFmpeg 8.1.2 and libx264 from source, and those shared libraries. An
installation places the executable in ``<prefix>/bin`` and the libraries in
``<prefix>/lib/evoserve-media``; the executable is linked with the run path
``$ORIGIN/../lib/evoserve-media``, and every FFmpeg library with ``$ORIGIN``,
so the installation works wherever its prefix lies.

The package is built from a tree laid out as the EvoServe repository is: the
repository itself, or the component's source release
(``tools/release/media_source.sh``), whose ``backends/media/archives`` holds
the source archives so that the build fetches none. It has no source
distribution of its own: its Corresponding Source is that source release.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from setuptools import Command, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build import build
from setuptools.command.sdist import sdist

#: The workspace root: this file lies in ``backends/media/package``.
ROOT = Path(__file__).resolve().parents[3]

#: Where the libraries are installed, relative to the prefix.
LIBDIR = "lib/evoserve-media"

#: The executable's run path: the libraries, relative to ``<prefix>/bin``. The
#: media crate's build script embeds it in place of the build's library
#: directories (``EVOSERVE_MEDIA_RUNPATH``).
RUN_PATH = f"$ORIGIN/../{LIBDIR}"

#: A library by the name the loader opens it by (its soname), such as
#: ``libavcodec.so.62`` or ``libx264.so.165``: the files an installation
#: needs, without the development links (``libavcodec.so``) and the fully
#: versioned names they point to.
SONAME = re.compile(r"^lib\w+\.so\.\d+$")


def cargo_build() -> tuple[Path, Path]:
    """Builds ``evoserve-media`` with the vendored FFmpeg and libx264, linked
    with :data:`RUN_PATH`, and returns the executable and the library
    directory of the FFmpeg installation it links.
    """  # noqa: D205
    command = [
        os.environ.get("CARGO", "cargo"),
        "build",
        "--release",
        "--locked",
        "--package",
        "media",
        "--bin",
        "evoserve-media",
        "--features",
        "vendored",
        "--message-format=json-render-diagnostics",
    ]
    environment = dict(os.environ, EVOSERVE_MEDIA_RUNPATH=RUN_PATH)
    built = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    messages = [
        json.loads(line)
        for line in built.stdout.splitlines()
        if line.startswith("{")
    ]

    # The executable, and the output directory of its own package's build
    # script, where the build records the FFmpeg installation it linked.
    artifact = next(
        message
        for message in messages
        if message["reason"] == "compiler-artifact"
        and message["target"]["name"] == "evoserve-media"
    )
    script = next(
        message
        for message in messages
        if message["reason"] == "build-script-executed"
        and message["package_id"] == artifact["package_id"]
    )
    prefix = Path(Path(script["out_dir"], "prefix").read_text())
    return Path(artifact["executable"]), prefix / "lib"


class build_media(Command):  # noqa: N801
    """Builds the component into the build directory and names its files
    as the distribution's data files: the executable for ``bin`` and the
    libraries for :data:`LIBDIR`.
    """  # noqa: D205

    description = "build evoserve-media and the FFmpeg and libx264 it links"
    user_options: list = []

    def initialize_options(self) -> None:
        self.build_base = None

    def finalize_options(self) -> None:
        self.set_undefined_options("build", ("build_base", "build_base"))

    def run(self) -> None:
        executable, libraries = cargo_build()
        staged = Path(self.build_base, "evoserve-media")
        if staged.exists():
            shutil.rmtree(staged)
        (staged / "bin").mkdir(parents=True)
        (staged / LIBDIR).mkdir(parents=True)

        installed = shutil.copy2(executable, staged / "bin" / executable.name)
        # Each library is copied under its soname with the contents of the
        # file the name links to: a wheel holds no symbolic links.
        placed = [
            shutil.copy2(library, staged / LIBDIR / library.name)
            for library in sorted(libraries.iterdir())
            if SONAME.match(library.name)
        ]
        if not placed:
            raise RuntimeError(f"{libraries} holds no FFmpeg library")

        # The install command reads the data files when it runs, after the
        # build.
        self.distribution.data_files = [
            ("bin", [str(installed)]),
            (LIBDIR, [str(library) for library in placed]),
        ]


class build_component(build):  # noqa: N801
    """The build, which builds the component before anything else."""

    sub_commands = [("build_media", None), *build.sub_commands]


class bdist_component(bdist_wheel):  # noqa: N801
    """A wheel for the platform it was built on that holds no Python code:
    tagged ``py3-none-<platform>``.
    """  # noqa: D205

    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        _, _, platform = super().get_tag()
        return "py3", "none", platform


class sdist_refused(sdist):  # noqa: N801
    """Refuses a source distribution: one of this directory alone would not
    hold the sources the component is built from.
    """  # noqa: D205

    def run(self) -> None:
        raise SystemExit(
            "evoserve-media has no source distribution of its own: its "
            "Corresponding Source is the source release that "
            "tools/release/media_source.sh makes; build a wheel from this "
            "directory instead (`pip wheel`, `uv build --wheel`)"
        )


setup(
    cmdclass={
        "build": build_component,
        "build_media": build_media,
        "bdist_wheel": bdist_component,
        "sdist": sdist_refused,
    },
)
