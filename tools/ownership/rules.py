"""Checks the three layer rules of the base against the workspace.

Usage: rules.py [--write] [WORKSPACE_ROOT]

The rules hold of every crate of the served system other than a backend, the
native code that performs outputs:

  unsafe      the crate forbids `unsafe`: its `unsafe_code` lint is `forbid`,
              the workspace's, which a backend's own `[lints]` table omits;
  wrappers    the crate depends on neither `platform` (the device boundary)
              nor `wasmtime` (the module runtime) directly, by a normal or a
              build dependency of any feature or target;
  disallowed  the crate has a `clippy.toml` of its own, in its directory,
              that disallows every path listed in `disallowed-methods` and
              `disallowed-types` of `[workspace.metadata.rules]`: the clock,
              files, sockets, processes, threads, `TypeId::of` and
              `type_name`. Clippy reads the nearest `clippy.toml` from the
              crate's directory upward, so the crate's own file is the one it
              reads wherever the crate's directory is built from.

Every `plugin` crate's `clippy.toml` is generated from the workspace's lists:
it states each entry as `[workspace.metadata.rules]` does, so no package's file
varies from another's. `--write` writes it into every plugin crate's directory;
the check fails for a plugin crate whose file is not the generated one.

`[workspace.metadata.rules.classes]` of the root `Cargo.toml` places every
workspace member in one class. A `backend` is exempt from the rules; `tool`
and `test` crates lie outside the served system, which the check confirms: no
crate of the served system depends on one but as a dev-dependency.
`[[workspace.metadata.rules.pending.<rule>]]` names the crates that break a
rule today, each group with what keeps it from the rule.

The check prints, for each rule, the crates that break it with their class,
and fails when a crate breaks a rule it is not listed for (the list grew) or
is listed for a rule it holds (it left the list, which the change that makes
it hold the rule also states by removing it). It fails as well when a member
has no class, and when the `wrappers` of `deny.toml`, which cargo-deny
enforces, differ from the crates that depend on `platform` or `wasmtime`: a
crate that drops the dependency drops its grant in the same change.
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

RULES = {
    "unsafe": "forbids `unsafe`",
    "wrappers": "depends on neither `platform` nor `wasmtime` directly",
    "disallowed": (
        "disallows the clock, files, sockets, processes, threads"
        " and type inspection"
    ),
}

# The classes of the served system, and the two classes outside it.
SERVED = ["ledger", "interface", "numerics", "wiring", "plugin", "backend"]
OUTSIDE = ["tool", "test"]

# The crates only a backend may depend on directly.
BOUNDARIES = ["platform", "wasmtime"]

# The names Clippy looks for in a directory, in its order.
CLIPPY_FILES = [".clippy.toml", "clippy.toml"]

# The head of every plugin crate's generated `clippy.toml`.
PLUGIN_CLIPPY_HEAD = """\
# A package runs in its module's instance and reaches the world only
# through the base: it reads the clock as `evoserve::time::Instant`, opens
# no file or socket, and starts no process or thread; and its generic code
# does not tell its type parameters apart, so it answers a decision lent to
# it from the candidates' views alone. Clippy reads only the nearest
# `clippy.toml`, so every package carries this one in its own directory.
# It states the workspace's `[workspace.metadata.rules]` and is generated
# from them (`python3 -I tools/ownership/rules.py --write`; `just rules`
# checks).
"""

# The tail of every plugin crate's generated `clippy.toml`: the workspace's
# test settings.
PLUGIN_CLIPPY_TAIL = """\

# A failed unwrap in a test is the test's failure report (the workspace's
# `clippy.toml`).
allow-unwrap-in-tests = true
allow-expect-in-tests = true
"""


def metadata(root: Path) -> dict:
    """The workspace's packages and graph, with every feature, as cargo-deny."""
    command = [
        "cargo",
        "metadata",
        "--format-version=1",
        "--all-features",
        "--locked",
    ]
    output = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if output.returncode != 0:
        sys.exit(f"FAIL {' '.join(command)}:\n{output.stderr}")
    return json.loads(output.stdout)


def shipped_edges(graph: dict, packages: dict, members: dict) -> dict:
    """Each member's direct dependencies but its dev-dependencies, by name."""
    shipped = {}
    for node in graph["resolve"]["nodes"]:
        if node["id"] not in members:
            continue
        edges = set()
        for dependency in node["deps"]:
            kinds = [kind["kind"] for kind in dependency["dep_kinds"]]
            if any(kind != "dev" for kind in kinds):
                edges.add(packages[dependency["pkg"]]["name"])
        shipped[members[node["id"]]["name"]] = edges
    return shipped


def forbids_unsafe(manifest: dict, workspace_lints: dict) -> bool:
    """Whether a crate's lints forbid `unsafe`; a `deny` yields to `allow`."""
    lints = manifest.get("lints", {})
    if lints.get("workspace") is True:
        lints = workspace_lints
    level = lints.get("rust", {}).get("unsafe_code", "allow")
    if isinstance(level, dict):
        level = level.get("level", "allow")
    return level == "forbid"


def own_clippy_config(directory: Path) -> Path | None:
    """The crate's own `clippy.toml`, in its directory, which Clippy reads."""
    for name in CLIPPY_FILES:
        path = directory / name
        if path.is_file():
            return path
    return None


def entry_path(entry: str | dict) -> str:
    """A disallowed entry's path: a bare path or a `{ path, reason }` table."""
    return entry if isinstance(entry, str) else entry["path"]


def disallowed_paths(config: Path | None) -> set[str]:
    """The methods and types a Clippy configuration disallows, by path."""
    if config is None:
        return set()
    with config.open("rb") as file:
        settings = tomllib.load(file)
    paths = set()
    for key in ("disallowed-methods", "disallowed-types"):
        for entry in settings.get(key, []):
            paths.add(entry_path(entry))
    return paths


def toml_entry(entry: str | dict) -> str:
    """A disallowed entry as Clippy's inline table.

    A JSON string of these characters is a TOML basic string, so `json.dumps`
    quotes each value.
    """
    if isinstance(entry, str):
        return f"{{ path = {json.dumps(entry)} }}"
    fields = ", ".join(
        f"{key} = {json.dumps(value)}" for key, value in entry.items()
    )
    return f"{{ {fields} }}"


def plugin_clippy(rules: dict) -> str:
    """Every plugin crate's `clippy.toml`: the workspace's entries in order."""
    text = PLUGIN_CLIPPY_HEAD
    for key in ("disallowed-methods", "disallowed-types"):
        text += f"{key} = [\n"
        for entry in rules.get(key, []):
            text += f"  {toml_entry(entry)},\n"
        text += "]\n"
    return text + PLUGIN_CLIPPY_TAIL


def deny_wrappers(root: Path) -> dict[str, set[str]]:
    """The crates `deny.toml` lets depend directly on each boundary crate."""
    with (root / "deny.toml").open("rb") as file:
        bans = tomllib.load(file).get("bans", {})
    wrappers = {boundary: set() for boundary in BOUNDARIES}
    for entry in bans.get("deny", []):
        if isinstance(entry, dict) and entry.get("crate") in wrappers:
            wrappers[entry["crate"]] = set(entry.get("wrappers", []))
    return wrappers


def classify(rules: dict, names: dict, errors: list[str]) -> dict[str, str]:
    """Each member's class; a member in no class or in two is an error."""
    classes = {}
    for class_name, crates in rules.get("classes", {}).items():
        if class_name not in SERVED + OUTSIDE:
            errors.append(f"unknown class `{class_name}`")
        for crate in crates:
            if crate not in names:
                errors.append(f"class `{class_name}` names no member `{crate}`")
            elif crate in classes:
                errors.append(f"`{crate}` is in two classes")
            classes[crate] = class_name
    for crate in sorted(set(names) - set(classes)):
        errors.append(f"`{crate}` is in no class")
    return classes


def breaks(crate: str, package: dict, context: dict) -> dict[str, str]:
    """The rules a served crate breaks, each with what breaks it."""
    manifest_path = Path(package["manifest_path"])
    with manifest_path.open("rb") as file:
        manifest = tomllib.load(file)
    found = {}

    if not forbids_unsafe(manifest, context["lints"]):
        found["unsafe"] = "its lints allow `unsafe`"

    reached = sorted(context["shipped"].get(crate, set()) & set(BOUNDARIES))
    if reached:
        found["wrappers"] = "depends on " + ", ".join(reached)

    config = own_clippy_config(manifest_path.parent)
    if config is None:
        found["disallowed"] = "has no `clippy.toml` of its own"
    else:
        missing = context["required"] - disallowed_paths(config)
        if missing:
            where = config.relative_to(context["root"])
            found["disallowed"] = f"{where} omits {len(missing)} paths"
    return found


def plugin_configs(names: dict, classes: dict) -> dict[str, Path]:
    """Each plugin crate's `clippy.toml`, in the crate's directory."""
    return {
        crate: Path(package["manifest_path"]).parent / "clippy.toml"
        for crate, package in sorted(names.items())
        if classes.get(crate) == "plugin"
    }


def check_plugin_configs(
    paths: dict, expected: str, root: Path, errors: list
) -> None:
    """Each plugin crate's configuration is the generated one, its only one.

    A missing one is the `disallowed` rule's finding, not reported here.
    """
    for crate, path in paths.items():
        stray = path.parent / CLIPPY_FILES[0]
        if stray.is_file():
            where = stray.relative_to(root)
            errors.append(f"`{crate}` has {where}, which Clippy reads first")
        if not path.is_file():
            continue
        if path.read_text() != expected:
            errors.append(
                f"{path.relative_to(root)} is not the generated one"
                " (`python3 -I tools/ownership/rules.py --write`)"
            )


def pending_reasons(groups: list[dict], rule: str, errors: list[str]) -> dict:
    """The reason each crate listed for `rule` breaks it."""
    reasons = {}
    for group in groups:
        for crate in group.get("crates", []):
            if crate in reasons:
                errors.append(f"`{crate}` is listed twice for `{rule}`")
            reasons[crate] = group.get("reason", "")
    return reasons


def report(broken: dict, pending: dict, classes: dict, errors: list) -> bool:
    """Prints each rule's crates; whether a list differs from its crates."""
    differs = False
    for rule in sorted(set(pending) - set(RULES)):
        errors.append(f"pending crates of no rule `{rule}`")
    for rule, statement in RULES.items():
        listed = pending_reasons(pending.get(rule, []), rule, errors)
        print(f"rule `{rule}`: every crate but a backend {statement}")
        print(f"  {len(broken[rule])} crates break it")
        for crate, finding in broken[rule].items():
            reason = listed.get(crate) or finding
            print(f"  {crate} ({classes[crate]}): {reason}")

        joined = sorted(set(broken[rule]) - set(listed))
        left = sorted(set(listed) - set(broken[rule]))
        if joined:
            print(f"  FAIL breaks it, not listed: {', '.join(joined)}")
        if left:
            print(f"  FAIL holds it, still listed: {', '.join(left)}")
        differs |= bool(joined or left)
    return differs


def main() -> int:
    """Runs the check on the workspace; returns the process's exit status.

    With `--write` it writes every plugin crate's `clippy.toml` instead.
    """
    arguments = sys.argv[1:]
    write = "--write" in arguments
    arguments = [argument for argument in arguments if argument != "--write"]
    root = Path(arguments[0] if arguments else ".").resolve()
    with (root / "Cargo.toml").open("rb") as file:
        workspace = tomllib.load(file)["workspace"]
    rules = workspace.get("metadata", {}).get("rules", {})
    graph = metadata(root)
    errors = []

    packages = {package["id"]: package for package in graph["packages"]}
    members = {key: packages[key] for key in graph["workspace_members"]}
    names = {package["name"]: package for package in members.values()}
    classes = classify(rules, names, errors)
    shipped = shipped_edges(graph, packages, members)

    configs = plugin_configs(names, classes)
    expected = plugin_clippy(rules)
    if write:
        for path in configs.values():
            path.write_text(expected)
        print(f"wrote the clippy.toml of {len(configs)} plugin crates")
        return 0
    check_plugin_configs(configs, expected, root, errors)

    # A crate outside the served system reaches none of it: no served crate
    # ships one.
    outside = {crate for crate, kind in classes.items() if kind in OUTSIDE}
    for crate, kind in sorted(classes.items()):
        reached = shipped.get(crate, set()) & outside
        if kind in SERVED and reached:
            errors.append(f"`{crate}` ships {', '.join(sorted(reached))}")

    # The grants of `deny.toml` are exactly the crates that depend on each
    # boundary crate.
    granted = deny_wrappers(root)
    for boundary in BOUNDARIES:
        dependents = {
            name for name, edges in shipped.items() if boundary in edges
        }
        for crate in sorted(dependents - granted[boundary]):
            errors.append(f"deny.toml does not let `{crate}` use `{boundary}`")
        for crate in sorted(granted[boundary] - dependents):
            errors.append(f"deny.toml lets `{crate}` use unused `{boundary}`")

    required = {
        entry_path(entry)
        for key in ("disallowed-methods", "disallowed-types")
        for entry in rules.get(key, [])
    }
    if not required:
        errors.append("[workspace.metadata.rules] disallows no path")

    context = {
        "root": root,
        "lints": workspace.get("lints", {}),
        "shipped": shipped,
        "required": required,
    }
    broken = {rule: {} for rule in RULES}
    for crate, package in sorted(names.items()):
        if classes.get(crate) in SERVED and classes[crate] != "backend":
            for rule, finding in breaks(crate, package, context).items():
                broken[rule][crate] = finding

    differs = report(broken, rules.get("pending", {}), classes, errors)
    for error in errors:
        print(f"FAIL {error}")
    if differs or errors:
        return 1
    print("ok    rules: each rule's listed crates are the crates that break it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
