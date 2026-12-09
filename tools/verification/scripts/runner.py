#!/usr/bin/env python3
"""Generic parameterized verification driver for all models under `tools/verification/`.

Reads declarative per-model configuration from `tools/verification/<model>/model.toml`
and executes TLC, TLAPS, Verus, Apalache, and full verification suites without
per-model boilerplate shell wrappers.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
VERIF_DIR = SCRIPTS_DIR.parent
REPO_ROOT = VERIF_DIR.parents[1]

sys.path.insert(0, str(VERIF_DIR))
import tool_paths  # noqa: E402


def list_models() -> list[str]:
    return sorted(
        p.name
        for p in VERIF_DIR.iterdir()
        if p.is_dir() and (p / "model.toml").is_file()
    )


def load_model(model: str) -> tuple[Path, dict[str, Any]]:
    model_dir = VERIF_DIR / model
    manifest = model_dir / "model.toml"
    if not manifest.is_file():
        known = ", ".join(list_models())
        raise SystemExit(f"FAIL: unknown verification model {model!r} (known: {known})")
    with manifest.open("rb") as fh:
        return model_dir, tomllib.load(fh)


def default_python() -> str:
    if env_py := os.environ.get("PYTHON"):
        return env_py
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return sys.executable or shutil.which("python3") or "python3"


def parse_tlc_violation(output: str) -> str:
    m = re.search(
        r"^Error: (?:Invariant|Temporal property|Action property) (.*) (?:is|was) violated",
        output,
        re.M,
    )
    if m:
        return m.group(1).strip()
    if re.search(r"^Error: Temporal properties were violated", output, re.M):
        return "Temporal"
    return ""


def format_tlc_verdict(label: str, expected: str, output: str) -> str:
    violated = parse_tlc_violation(output)
    if expected == "none":
        if "Model checking completed. No error has been found." in output:
            distinct = [
                line.strip()
                for line in output.splitlines()
                if "distinct states found" in line
            ]
            tail = distinct[-1] if distinct else "complete"
            return f"ok    {label}: {tail}"
        last_line = output.strip().splitlines()[-1] if output.strip() else "no output"
        return f"FAIL  {label}: expected a complete search, got: {violated or last_line}"

    if violated and re.fullmatch(expected, violated):
        states = sum(1 for line in output.splitlines() if re.match(r"^State \d+:", line))
        return f"ok    {label}: {violated} in {states} states"
    return f"FAIL  {label}: expected {expected}, got: {violated or 'no violation'}"


def run_tlc_check(
    model: str,
    check: dict[str, Any],
    base_env: dict[str, str],
) -> str:
    module = check["module"]
    config = check.get("config", module)
    label = check.get("label", config)
    expected = check.get("expected", "none")

    env = dict(base_env)
    if workers := check.get("workers"):
        env["TLC_WORKERS"] = str(workers)
    if heap := check.get("heap"):
        env["TLC_HEAP"] = str(heap)
    if hazards := check.get("hazards"):
        env["HAZARDS"] = ",".join(hazards) if isinstance(hazards, list) else str(hazards)
    if rules := check.get("rules"):
        env["RULES"] = str(rules)
    if only := check.get("only"):
        env["ONLY"] = " ".join(only) if isinstance(only, list) else str(only)
    if check.get("live"):
        env["LIVE"] = "1"
    if live_props := check.get("live_properties"):
        env["TLC_LIVE_PROPERTIES"] = (
            " ".join(live_props) if isinstance(live_props, list) else str(live_props)
        )
    if live_spec := check.get("live_spec"):
        env["TLC_LIVE_SPEC"] = str(live_spec)
    if live_mod := check.get("live_module"):
        env["TLC_LIVE_MODULE"] = str(live_mod)

    cmd = [str(SCRIPTS_DIR / "tlc.sh"), model, module]
    if config != module:
        cmd.append(config)
    extra_args = check.get("args", [])
    if extra_args:
        cmd.append("--")
        cmd.extend(str(arg) for arg in extra_args)

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    return format_tlc_verdict(label, expected, output)


def run_z3_unsat_check(model_dir: Path, check: dict[str, Any]) -> str:
    label = check.get("label", "addresses")
    smt_file = model_dir / check["file"]
    expected_count = int(check["expected_count"])
    z3 = tool_paths.find_tla_tools(REPO_ROOT) / "tlaps/lib/tlapm/backends/bin/z3"
    proc = subprocess.run([str(z3), str(smt_file)], capture_output=True, text=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode == 0 and len(lines) == expected_count and all(line == "unsat" for line in lines):
        return f"ok    {label}: {expected_count} goals unsat"
    summary = ";".join(lines[:10]) or proc.stderr.strip()
    return f"FAIL  {label}: expected {expected_count} unsat, got: {summary}"


def run_verus_check(model: str, check: dict[str, Any], base_env: dict[str, str]) -> str:
    label = check.get("label", f"Verus {model}")
    proc = subprocess.run(
        [str(SCRIPTS_DIR / "verus.sh"), model],
        env=base_env,
        capture_output=True,
        text=True,
    )
    output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    lines = [line for line in output.splitlines() if line.strip()]
    if proc.returncode == 0:
        tail = lines[-1] if lines else "verified"
        return f"ok    {label}: {tail}"
    tail = " ".join(lines[-3:]) if lines else f"exit {proc.returncode}"
    return f"FAIL  {label}: {tail}"


def run_command_check(
    model_dir: Path,
    check: dict[str, Any],
    base_env: dict[str, str],
) -> list[str]:
    label = check["label"]
    py = default_python()
    subs = {
        "{PYTHON}": py,
        "{ROOT}": str(REPO_ROOT),
        "{MODEL_DIR}": str(model_dir),
        "{VERIF_DIR}": str(VERIF_DIR),
        "{TLC_LOGS}": base_env["TLC_LOGS"],
    }
    argv = []
    for token in check["argv"]:
        expanded = str(token)
        for key, value in subs.items():
            expanded = expanded.replace(key, value)
        argv.append(expanded)

    if check.get("pass_deps_dir") and base_env.get("CARGO_TARGET_DIR"):
        argv.extend(["--deps-dir", str(Path(base_env["CARGO_TARGET_DIR"]) / "debug" / "deps")])

    cwd = model_dir / check.get("cwd", "scripts")
    env = dict(base_env)

    # Optional preparatory cargo command (e.g. convergence enumeration JSONL export).
    if prep := check.get("prepare_glob_missing"):
        prep_dir = Path(
            str(os.environ.get(prep["env_var"], ""))
            or str(prep["default_dir"]).replace("{TLC_LOGS}", base_env["TLC_LOGS"])
        )
        prep_dir.mkdir(parents=True, exist_ok=True)
        env[prep["env_var"]] = str(prep_dir)
        argv = [arg.replace("{PREP_DIR}", str(prep_dir)) for arg in argv]
        if not list(prep_dir.glob(prep["glob"])):
            prep_cmd = [
                str(tok).replace("{ROOT}", str(REPO_ROOT)) for tok in prep["command"]
            ]
            prep_proc = subprocess.run(prep_cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
            if prep_proc.returncode != 0:
                return [f"FAIL  {label}: preparation command failed (exit {prep_proc.returncode})"]

    proc = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True)
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    lines = [line for line in combined.splitlines() if line.strip()]
    if check.get("passthrough"):
        out = list(lines)
        if proc.returncode != 0:
            out.append(f"FAIL  {label}: exit {proc.returncode}")
        return out
    if proc.returncode == 0:
        tail = lines[-1] if lines else "ok"
        return [f"ok    {label}: {tail}"]
    tail = " ".join(lines[-3:]) if lines else f"exit {proc.returncode}"
    return [f"FAIL  {label}: {tail}"]


def expand_tlc_part(part_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Expands concise declarative tables (`configs`, `hazards`, `mutations`, `witnesses`, `checks`)."""
    checks: list[dict[str, Any]] = []
    defaults = {
        k: v
        for k, v in part_spec.items()
        if k in ("workers", "heap", "only", "live", "live_module", "live_properties", "live_spec", "args")
    }

    for item in part_spec.get("configs", []):
        if isinstance(item, str):
            entry = {**defaults, "module": item, "config": item, "expected": "none"}
        else:
            entry = {**defaults, **item}
            entry.setdefault("config", entry["module"])
            entry.setdefault("expected", "none")
        if entry.get("live") and "label" not in entry:
            entry["label"] = f"{entry['config']} FairSpec"
        checks.append({"kind": "tlc", **entry})

    for item in part_spec.get("mutations", []):
        entry = {**defaults, **item}
        entry.setdefault("config", entry["module"])
        entry.setdefault("label", f"{entry['config']} {entry['rules']}")
        checks.append({"kind": "tlc", **entry})

    for item in part_spec.get("hazards", []):
        entry = {**defaults, **item}
        entry.setdefault("config", entry["module"])
        haz_name = (
            ",".join(entry["hazards"])
            if isinstance(entry["hazards"], list)
            else str(entry["hazards"])
        )
        entry.setdefault("label", f"{entry['config']} {haz_name}")
        if part_spec.get("only_expected") and "only" not in entry and entry.get("expected") != "none":
            entry["only"] = str(entry["expected"]).replace("|", " ")
        checks.append({"kind": "tlc", **entry})

    for item in part_spec.get("witnesses", []):
        module = item["module"]
        config = item.get("config", module)
        for name in item["names"]:
            entry = {
                **defaults,
                **{k: v for k, v in item.items() if k not in ("module", "config", "names")},
                "module": module,
                "config": config,
                "only": name,
                "expected": name,
                "label": f"{config} {name}",
            }
            checks.append({"kind": "tlc", **entry})

    for item in part_spec.get("checks", []):
        kind = item.get("kind", "tlc")
        if kind == "tlc":
            entry = {**defaults, **item}
            entry.setdefault("config", entry["module"])
            entry.setdefault("expected", "none")
            checks.append({"kind": "tlc", **entry})
        else:
            checks.append(dict(item))

    return checks


def cmd_tlc_env(model: str, config: str | None) -> int:
    _, data = load_model(model)
    tlc = data.get("tlc", {})
    if workers := tlc.get("workers"):
        print(f"TLC_WORKERS=${{TLC_WORKERS:-{workers}}}")
    if heap := tlc.get("heap"):
        print(f"TLC_HEAP=${{TLC_HEAP:-{shlex.quote(str(heap))}}}")
    if live_mod := tlc.get("live_module"):
        print(f"TLC_LIVE_MODULE=${{TLC_LIVE_MODULE:-{shlex.quote(str(live_mod))}}}")
    live_props = None
    if config and config in tlc.get("live_properties_by_config", {}):
        live_props = tlc["live_properties_by_config"][config]
    elif "live_properties" in tlc:
        live_props = tlc["live_properties"]
    if live_props:
        joined = " ".join(live_props) if isinstance(live_props, list) else str(live_props)
        print(f"TLC_LIVE_PROPERTIES=${{TLC_LIVE_PROPERTIES:-{shlex.quote(joined)}}}")
    if live_spec := tlc.get("live_spec"):
        print(f"TLC_LIVE_SPEC=${{TLC_LIVE_SPEC:-{shlex.quote(str(live_spec))}}}")
    return 0


def cmd_proof_env(model: str) -> int:
    model_dir, data = load_model(model)
    proof = data.get("proof", {})
    modules = proof.get("modules")
    if not modules:
        proof_dir = model_dir / "proof"
        modules = sorted(p.stem for p in proof_dir.glob("*.tla")) if proof_dir.is_dir() else []
    if not modules:
        raise SystemExit(f"FAIL: model {model!r} declares no TLAPS proof modules")
    quoted = " ".join(shlex.quote(str(m)) for m in modules)
    print(f"PROOF_MODULES=({quoted})")
    if threads := proof.get("threads"):
        print(f"export TLAPS_THREADS=${{TLAPS_THREADS:-{threads}}}")
    if stretch := proof.get("stretch"):
        print(f"export TLAPS_STRETCH=${{TLAPS_STRETCH:-{stretch}}}")
    if z3_mem := proof.get("z3_memory_mb"):
        print(f"export Z3_MEMORY_MB=${{Z3_MEMORY_MB:-{z3_mem}}}")
    if z3_sec := proof.get("z3_seconds"):
        print(f"export Z3_SECONDS=${{Z3_SECONDS:-{z3_sec}}}")
    opts = []
    if logic := proof.get("smt_logic"):
        opts.extend(["--smt-logic", str(logic)])
    print(f"PROOF_OPTIONS=({' '.join(shlex.quote(o) for o in opts)})")
    return 0


def cmd_verus_env(model: str) -> int:
    _, data = load_model(model)
    verus = data.get("verus")
    if not verus:
        raise SystemExit(f"FAIL: model {model!r} declares no Verus proof")
    log_name = verus.get("log_name", f"verus-{model}.log")
    print(f"VERUS_LOG_NAME={shlex.quote(str(log_name))}")
    if standalone := verus.get("standalone"):
        print(f"VERUS_STANDALONE={shlex.quote(str(standalone))}")
        if z3_mem := verus.get("z3_memory_mb"):
            print(f"VERUS_Z3_MEMORY_MB=${{Z3_MEMORY_MB:-{z3_mem}}}")
        print("VERUS_FLAGS=()")
    else:
        flags: list[str] = []
        for mod in verus.get("only_modules", []):
            flags.extend(["--verify-only-module", str(mod)])
        for mod in verus.get("modules", []):
            flags.extend(["--verify-module", str(mod)])
        print("VERUS_STANDALONE=")
        print(f"VERUS_FLAGS=({' '.join(shlex.quote(f) for f in flags)})")
    return 0


def cmd_apalache_env(model: str) -> int:
    _, data = load_model(model)
    apalache = data.get("apalache")
    if not apalache:
        raise SystemExit(f"FAIL: model {model!r} declares no Apalache inductive step checks")
    groups = [str(n) for n in range(1, int(apalache["groups"]) + 1)]
    print(f"APALACHE_DEFAULT_GROUPS=({' '.join(groups)})")
    extra = ["--no-deadlock"] if apalache.get("no_deadlock") else []
    print(f"APALACHE_EXTRA_ARGS=({' '.join(shlex.quote(a) for a in extra)})")
    return 0


def cmd_suite(model: str, parts: list[str]) -> int:
    model_dir, data = load_model(model)
    suite = data.get("suite")
    if not suite:
        raise SystemExit(f"FAIL: model {model!r} declares no verification suite")

    selected = parts or list(suite.get("default_parts", []))
    part_tables: dict[str, Any] = suite.get("parts", {})
    unknown = [part for part in selected if part not in part_tables]
    if unknown:
        known = ", ".join(sorted(part_tables))
        raise SystemExit(
            f"FAIL: unknown suite part(s) for {model}: {', '.join(unknown)} (known: {known})"
        )

    logs_dir = Path(
        os.environ.get("TLC_LOGS") or (REPO_ROOT / "artifacts" / "verification" / model / "suite")
    )
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_file = logs_dir / "suite.txt"
    base_env = dict(os.environ)
    base_env["TLC_LOGS"] = str(logs_dir)
    base_env.setdefault("TLC_STATES", str(logs_dir))

    jobs = int(os.environ.get("SUITE_JOBS", str(suite.get("jobs", 4))))
    verdict_lines: list[str] = []

    for part_name in selected:
        part_spec = part_tables[part_name]
        checks = expand_tlc_part(part_spec)
        part_parallel = bool(part_spec.get("parallel", True))

        def run_one(item: dict[str, Any]) -> list[str]:
            kind = item["kind"]
            if kind == "tlc":
                return [run_tlc_check(model, item, base_env)]
            if kind == "verus":
                return [run_verus_check(model, item, base_env)]
            if kind == "z3_unsat":
                return [run_z3_unsat_check(model_dir, item)]
            if kind == "cmd":
                return run_command_check(model_dir, item, base_env)
            raise ValueError(f"unsupported check kind {kind!r}")

        if part_parallel and len(checks) > 1 and jobs > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                for lines in pool.map(run_one, checks):
                    verdict_lines.extend(lines)
        else:
            for item in checks:
                verdict_lines.extend(run_one(item))

    verdict_lines.sort()
    results_file.write_text("\n".join(verdict_lines) + ("\n" if verdict_lines else ""))
    for line in verdict_lines:
        print(line)
    return 1 if any(line.startswith("FAIL") for line in verdict_lines) else 0


def cmd_validate() -> int:
    """Validates every `<model>/model.toml` manifest structurally (no TLA+/Verus binaries needed)."""
    models = list_models()
    if not models:
        raise SystemExit("FAIL: no model.toml manifests found")
    errors: list[str] = []
    for model in models:
        model_dir, data = load_model(model)
        if proof := data.get("proof"):
            for mod in proof.get("modules", []):
                if not (model_dir / "proof" / f"{mod}.tla").is_file():
                    errors.append(f"{model}: missing proof/{mod}.tla")
        if verus := data.get("verus"):
            if standalone := verus.get("standalone"):
                if not (model_dir / standalone).is_file():
                    errors.append(f"{model}: missing {standalone}")
        if suite := data.get("suite"):
            part_tables = suite.get("parts", {})
            for part in suite.get("default_parts", []):
                if part not in part_tables:
                    errors.append(f"{model}: default_parts names unknown part {part!r}")
            for part_name, part_spec in part_tables.items():
                for check in expand_tlc_part(part_spec):
                    if check["kind"] == "tlc":
                        cfg = check["config"]
                        if not (model_dir / "configs" / f"{cfg}.cfg").is_file():
                            errors.append(f"{model}.{part_name}: missing configs/{cfg}.cfg")
                        mod = check["module"]
                        if not (
                            (model_dir / "configs" / f"{mod}.tla").is_file()
                            or (model_dir / "model" / f"{mod}.tla").is_file()
                        ):
                            errors.append(f"{model}.{part_name}: missing {mod}.tla")
                    elif check["kind"] == "z3_unsat":
                        if not (model_dir / check["file"]).is_file():
                            errors.append(f"{model}.{part_name}: missing {check['file']}")
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"ok    verification manifests: {len(models)} models valid")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generic formal verification model runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tlc = sub.add_parser("tlc-env")
    p_tlc.add_argument("model")
    p_tlc.add_argument("config", nargs="?")

    p_proof = sub.add_parser("proof-env")
    p_proof.add_argument("model")

    p_verus = sub.add_parser("verus-env")
    p_verus.add_argument("model")

    p_apa = sub.add_parser("apalache-env")
    p_apa.add_argument("model")

    p_suite = sub.add_parser("suite")
    p_suite.add_argument("model")
    p_suite.add_argument("parts", nargs="*")

    sub.add_parser("list")
    sub.add_parser("validate")

    args = parser.parse_args()
    if args.command == "tlc-env":
        return cmd_tlc_env(args.model, args.config)
    if args.command == "proof-env":
        return cmd_proof_env(args.model)
    if args.command == "verus-env":
        return cmd_verus_env(args.model)
    if args.command == "apalache-env":
        return cmd_apalache_env(args.model)
    if args.command == "suite":
        return cmd_suite(args.model, args.parts)
    if args.command == "list":
        for model in list_models():
            print(model)
        return 0
    if args.command == "validate":
        return cmd_validate()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
