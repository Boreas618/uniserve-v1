"""Provision the MiniMax-H3 protocol's reference media into an inputs directory.

usage: python tests/python/e2e/data/minimax_h3/inputs.py INPUTS

Every row of the workload manifests beside this script that references media
names its media in ``metadata.condition_media``: each file's path under the
inputs directory, its source URL, its SHA-256 and, for a file cut from its
source, the derivation. This fetches each source and writes each file whose
bytes are the source's own (a file of no derivation), verified against its
SHA-256; a derived file is reproduced with its derivation (FFmpeg for the
clips and stills, Pillow for the square crops) and kept only when its SHA-256
matches, since another encoder build may write other bytes. It prints one
line per file and exits non-zero when any file is missing or does not match.
The end-to-end suites read the directory through ``MINIMAX_H3_INPUTS``
(``hlse_testing.assets``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from PIL import Image

#: The workload manifests the end-to-end suites send, beside this script.
WORKLOADS = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def media() -> dict[str, dict[str, str]]:
    """Every file the referenced workloads name, by its path under the
    inputs directory.
    """  # noqa: D205
    found: dict[str, dict[str, str]] = {}
    for manifest in sorted(WORKLOADS.glob("*.jsonl")):
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            metadata = json.loads(line).get("metadata") or {}
            entries = metadata.get("condition_media") or []
            for entry in entries:
                found[entry["media"]] = entry
    return found


def fetch(url: str, directory: Path, cache: dict[str, Path]) -> Path:
    """The source at `url`, downloaded once into `directory`."""
    if url not in cache:
        path = directory / hashlib.sha256(url.encode()).hexdigest()
        with (
            urllib.request.urlopen(url, timeout=300) as response,
            path.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        cache[url] = path
    return cache[url]


def crop_square(image: Path, target: Path) -> None:
    """`image`'s centred square of side min(width, height), written as PNG
    with Pillow's encoder, whose bytes the manifest's square images carry.
    """  # noqa: D205
    with Image.open(image) as picture:
        width, height = picture.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        square = picture.crop((left, top, left + side, top + side))
        square.save(target, format="PNG")


def derive(source: Path, derivation: str, target: Path) -> None:
    """`target` cut from `source` as the manifest's derivation states it.

    A clip is FFmpeg's stream copy of the source's leading two seconds with
    its index at the front (`+faststart`); a still is FFmpeg's decode of one
    frame, PNG-encoded; a square is Pillow's centred crop of the image.
    """
    if derivation.startswith("leading 2 s, stream copy"):
        command = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-t",
            "2",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(target),
        ]
        subprocess.run(command, check=True)

    elif derivation.startswith("frame at"):
        seconds = derivation.split()[2]
        frame = target.with_name(f"frame-{target.name}")
        command = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            seconds,
            "-i",
            str(source),
            "-frames:v",
            "1",
            str(frame),
        ]
        subprocess.run(command, check=True)
        crop_square(frame, target)
        frame.unlink()

    elif derivation == "centered 1:1 crop":
        crop_square(source, target)

    else:
        raise ValueError(f"unknown derivation: {derivation}")


def main() -> int:
    inputs = Path(sys.argv[1])
    failed = 0
    cache: dict[str, Path] = {}
    with tempfile.TemporaryDirectory() as scratch:
        for name, entry in sorted(media().items()):
            target = inputs / name
            if target.exists() and sha256(target) == entry["sha256"]:
                print(f"present  {name}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = fetch(entry["url"], Path(scratch), cache)
            candidate = Path(scratch) / Path(name).name
            try:
                if "derivation" in entry:
                    derive(source, entry["derivation"], candidate)
                else:
                    shutil.copyfile(source, candidate)
            except (OSError, subprocess.CalledProcessError) as error:
                failed += 1
                print(f"FAILED   {name}: {error}")
                continue
            if sha256(candidate) == entry["sha256"]:
                shutil.move(candidate, target)
                print(f"written  {name}")
            else:
                failed += 1
                cut = entry.get("derivation", "source bytes")
                print(f"MISMATCH {name}: {cut}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
