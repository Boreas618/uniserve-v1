#!/usr/bin/env bash
# Makes the source release of HLSE's media component: the Corresponding Source of the
# `hlse-media` package (backends/media/package/CORRESPONDING-SOURCE), from which the package
# builds without fetching anything but the Rust toolchain.
#
# The release is a tree laid out as the repository is, holding from the tracked files at REVISION:
#   - the media crate and every crate of the workspace it depends on by path (in any dependency
#     table, since Cargo loads every member's), with a workspace manifest whose members are those
#     crates alone, the lockfile, the toolchain file, the Cargo configuration, and HLSE's
#     LICENSE and NOTICE;
# and, added to them:
#   - `vendor/`: every crate of the lockfile, as `cargo vendor` places it, with the Cargo
#     configuration that builds from it;
#   - `backends/media/archives/`: the FFmpeg and libx264 source archives backends/media/sources.toml
#     pins, each verified against its SHA-256.
# It is written as OUT_DIR/hlse-media-VERSION-source.tar.gz (VERSION is the package's), whose
# path the script prints; the tree unpacks to `hlse-media-VERSION/`.
#
# Needs git, python3 (3.11 or later), cargo (rustup's) and curl. Exits non-zero at the first step
# that fails.
#   media_source.sh [REVISION] [OUT_DIR]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
revision=${1:-HEAD}
out=$(mkdir -p "${2:-$PWD}" && cd "${2:-$PWD}" && pwd)

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/tree"
git -C "$root" archive "$revision" | tar -x -C "$work/tree"

version=$(python3 -I -c '
import sys, tomllib
with open(sys.argv[1], "rb") as manifest:
    print(tomllib.load(manifest)["project"]["version"])
' "$work/tree/backends/media/package/pyproject.toml")
name=hlse-media-$version
release=$work/$name

# The crates of the release and its workspace manifest (reusing setup.py's
# single workspace-closure & manifest-subset implementation).
python3 -I - "$work/tree" "$release" <<'PYTHON'
import importlib.util
import shutil
import sys
from pathlib import Path

tree, release = Path(sys.argv[1]), Path(sys.argv[2])
START = "backends/media"
FILES = ("Cargo.lock", "rust-toolchain.toml", ".cargo/config.toml", "LICENSE", "NOTICE")

spec = importlib.util.spec_from_file_location("hlse_setup", tree / "setup.py")
assert spec is not None and spec.loader is not None
setup_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup_mod)

crates = setup_mod.workspace_closure(tree, {START})

release.mkdir(parents=True)
for crate in crates:
    # A crate may lie inside another (`sdk/hlse/macros`), which copied it already.
    shutil.copytree(tree / crate, release / crate, symlinks=True, dirs_exist_ok=True)
for file in FILES:
    (release / file).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tree / file, release / file)

(release / "Cargo.toml").write_text(
    setup_mod.subset_manifest_text(tree, crates), encoding="utf-8"
)
print("crates:", " ".join(crates))
PYTHON

# The lockfile holds the packages of the release's crates alone (cargo drops the others, keeping
# every locked version), and every one of them is vendored.
(
    cd "$release"
    cargo metadata --format-version 1 > /dev/null
    {
        printf '\n# The crates of the lockfile, vendored (`cargo vendor`): the build reads no registry.\n'
        cargo vendor --locked --versioned-dirs vendor
    } >> .cargo/config.toml
)

# The pinned FFmpeg and libx264 source archives, beside sources.toml where the build takes them.
python3 -I - "$release/backends/media" <<'PYTHON'
import hashlib
import subprocess
import sys
import tomllib
from pathlib import Path

media = Path(sys.argv[1])
archives = media / "archives"
archives.mkdir()
with (media / "sources.toml").open("rb") as pins:
    sources = tomllib.load(pins)
for name, source in sources.items():
    archive = archives / source["file"]
    subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error", "--output", archive, source["url"]],
        check=True,
    )
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise SystemExit(f"{source['url']} has SHA-256 {digest}, not the pinned {source['sha256']}")
    print(f"archive: {name} {source['file']} {digest}")
PYTHON

# One archive whose entries carry the revision's commit time and no owner, sorted by name,
# written to a sibling temporary file and moved atomically into place.
stamp=$(git -C "$root" log -1 --format=%ct "$revision")
final_archive="$out/$name-source.tar.gz"
tmp_archive="$out/.$name-source.tar.gz.tmp.$$"
trap 'rm -rf "$work" "$tmp_archive"' EXIT
tar --sort=name --mtime="@$stamp" --owner=0 --group=0 --numeric-owner \
    -czf "$tmp_archive" -C "$work" "$name"
mv -f "$tmp_archive" "$final_archive"
echo "$final_archive"
