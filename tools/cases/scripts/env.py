"""The case studies' configuration for their Python launchers and generators.

The same variables as `env.sh`, with the same defaults (README.md): every
value comes from the environment, and a value a case needs that has no
neutral default (the checkpoints' directory, the hosts of a two-host case)
fails with the remedy when it is unset. A script in a case directory imports
it after putting this directory on its path:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import env
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

#: The repository: `EVOSERVE_ROOT`, else the checkout holding this file.
ROOT = Path(
    os.environ.get("EVOSERVE_ROOT", Path(__file__).resolve().parents[3])
)


def artifacts_dir() -> Path:
    """Where results and run records go (`EVOSERVE_ARTIFACTS_DIR`)."""
    return Path(os.environ.get("EVOSERVE_ARTIFACTS_DIR", ROOT / "artifacts"))


def cases_work() -> Path:
    """The shared work tree (`EVOSERVE_CASES_WORK`).

    It holds the tree exports, environments, caches and logs.
    """
    return Path(os.environ.get("EVOSERVE_CASES_WORK", ROOT / "target/cases"))


def cases_state() -> Path:
    """Host-local state at the same path on every host.

    `EVOSERVE_CASES_STATE` holds buffer-pool traces, transfer calibrations and
    compiled modules.
    """
    return Path(
        os.environ.get("EVOSERVE_CASES_STATE", "/var/tmp/evoserve-cases")
    )


def tools_path() -> str:
    """The `PATH` of a launched process.

    It is `EVOSERVE_TOOLS_BIN`, when set, before this process's own `PATH`.
    """
    prefix = os.environ.get("EVOSERVE_TOOLS_BIN", "")
    path = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    return f"{prefix}:{path}" if prefix else path


def hf_hub_cache() -> Path:
    """The Hugging Face Hub cache, as the Hub client resolves it."""
    if "HF_HUB_CACHE" in os.environ:
        return Path(os.environ["HF_HUB_CACHE"])
    if "HF_HOME" in os.environ:
        return Path(os.environ["HF_HOME"]) / "hub"
    cache = os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
    return Path(cache) / "huggingface/hub"


def models_dir() -> Path:
    """The directory of the local checkpoints (`EVOSERVE_MODELS_DIR`).

    Raises:
        SystemExit: when the variable is unset.
    """
    value = os.environ.get("EVOSERVE_MODELS_DIR")
    if not value:
        raise SystemExit(
            "set EVOSERVE_MODELS_DIR to the directory of the local checkpoints"
        )
    return Path(value)


def hosts() -> tuple[str, str]:
    """The primary and secondary host of a two-host case.

    `EVOSERVE_HOSTS` names them as `<primary>,<secondary>`.

    Raises:
        SystemExit: when the variable does not name two hosts.
    """
    names = [
        name.strip()
        for name in os.environ.get("EVOSERVE_HOSTS", "").split(",")
        if name.strip()
    ]
    if len(names) != 2:
        raise SystemExit(
            "set EVOSERVE_HOSTS to the two hosts of the case, "
            "<primary>,<secondary>"
        )
    return names[0], names[1]


def address(host: str) -> str:
    """The IPv4 address the other hosts reach `host` at.

    It is the resolver's answer for the host's name.
    """
    return socket.gethostbyname(host)
