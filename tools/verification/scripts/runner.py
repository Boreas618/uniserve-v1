#!/usr/bin/env python3
"""Generic parameterized verification driver for `tools/verification/`.

Reads declarative per-model configuration from
`tools/verification/<model>/model.toml` and executes TLC, TLAPS, Verus,
Apalache, and full verification suites without per-model boilerplate wrappers.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
VERIF_DIR = SCRIPTS_DIR.parent
REPO_ROOT = VERIF_DIR.parents[1]

sys.path.insert(0, str(VERIF_DIR))
import tool_paths  # noqa: E402

HOST_RESOURCE_KEYS = frozenset(
    {"workers", "heap", "threads", "z3_memory_mb", "jobs", "pass_deps_dir"}
)


def host_cpus() -> int:
    return max(1, os.cpu_count() or 1)


def host_mem_avail_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                if kb >= 1048576:
                    return kb // 1024
                break
    except OSError:
        pass
    return 1024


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
        raise SystemExit(
            f"FAIL: unknown verification model {model!r} (known: {known})"
        )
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
        r"^Error: (?:Invariant|Temporal property|Action property)"
        r" (.*) (?:is|was) violated",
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
        last_line = (
            output.strip().splitlines()[-1] if output.strip() else "no output"
        )
        detail = violated or last_line
        return f"FAIL  {label}: expected a complete search, got: {detail}"

    if violated and re.fullmatch(expected, violated):
        states = sum(
            1 for line in output.splitlines() if re.match(r"^State \d+:", line)
        )
        return f"ok    {label}: {violated} in {states} states"
    return (
        f"FAIL  {label}: expected {expected}, got: {violated or 'no violation'}"
    )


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
    if hazards := check.get("hazards"):
        env["HAZARDS"] = (
            ",".join(hazards) if isinstance(hazards, list) else str(hazards)
        )
    if rules := check.get("rules"):
        env["RULES"] = str(rules)
    if only := check.get("only"):
        env["ONLY"] = " ".join(only) if isinstance(only, list) else str(only)
    if check.get("live"):
        env["LIVE"] = "1"
    if live_props := check.get("live_properties"):
        env["TLC_LIVE_PROPERTIES"] = (
            " ".join(live_props)
            if isinstance(live_props, list)
            else str(live_props)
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
    z3 = (
        tool_paths.find_tla_tools(REPO_ROOT) / "tlaps/lib/tlapm/backends/bin/z3"
    )
    proc = subprocess.run(
        [str(z3), str(smt_file)], capture_output=True, text=True
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if (
        proc.returncode == 0
        and len(lines) == expected_count
        and all(line == "unsat" for line in lines)
    ):
        return f"ok    {label}: {expected_count} goals unsat"
    summary = ";".join(lines[:10]) or proc.stderr.strip()
    return f"FAIL  {label}: expected {expected_count} unsat, got: {summary}"


def run_verus_check(
    model: str, check: dict[str, Any], base_env: dict[str, str]
) -> str:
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


def expand_command_argv(
    model_dir: Path,
    raw_argv: list[Any],
    tlc_logs: str,
) -> list[str]:
    subs = {
        "{PYTHON}": default_python(),
        "{ROOT}": str(REPO_ROOT),
        "{MODEL_DIR}": str(model_dir),
        "{VERIF_DIR}": str(VERIF_DIR),
        "{TLC_LOGS}": tlc_logs,
    }
    argv: list[str] = []
    for token in raw_argv:
        expanded = str(token)
        for key, value in subs.items():
            expanded = expanded.replace(key, value)
        argv.append(expanded)
    return argv


def run_command_check(
    model_dir: Path,
    check: dict[str, Any],
    base_env: dict[str, str],
) -> list[str]:
    label = check["label"]
    argv = expand_command_argv(model_dir, check["argv"], base_env["TLC_LOGS"])

    cwd = model_dir / check.get("cwd", "scripts")
    env = dict(base_env)

    # Optional preparatory cargo command (e.g. convergence JSONL export).
    if prep := check.get("prepare_glob_missing"):
        prep_dir = Path(
            str(os.environ.get(prep["env_var"], ""))
            or str(prep["default_dir"]).replace(
                "{TLC_LOGS}", base_env["TLC_LOGS"]
            )
        )
        prep_dir.mkdir(parents=True, exist_ok=True)
        env[prep["env_var"]] = str(prep_dir)
        argv = [arg.replace("{PREP_DIR}", str(prep_dir)) for arg in argv]
        if not list(prep_dir.glob(prep["glob"])):
            prep_cmd = [
                str(tok).replace("{ROOT}", str(REPO_ROOT))
                for tok in prep["command"]
            ]
            prep_proc = subprocess.run(
                prep_cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True
            )
            if prep_proc.returncode != 0:
                rc = prep_proc.returncode
                return [
                    f"FAIL  {label}: preparation command failed (exit {rc})"
                ]

    proc = subprocess.run(
        argv, cwd=cwd, env=env, capture_output=True, text=True
    )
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
    """Expand declarative `configs`, `hazards`, `mutations`, `witnesses`."""
    checks: list[dict[str, Any]] = []
    defaults = {
        k: v
        for k, v in part_spec.items()
        if k
        in (
            "only",
            "live",
            "live_module",
            "live_properties",
            "live_spec",
            "args",
        )
    }

    for item in part_spec.get("configs", []):
        if isinstance(item, str):
            entry = {
                **defaults,
                "module": item,
                "config": item,
                "expected": "none",
            }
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
        if (
            part_spec.get("only_expected")
            and "only" not in entry
            and entry.get("expected") != "none"
        ):
            entry["only"] = str(entry["expected"]).replace("|", " ")
        checks.append({"kind": "tlc", **entry})

    for item in part_spec.get("witnesses", []):
        module = item["module"]
        config = item.get("config", module)
        for name in item["names"]:
            entry = {
                **defaults,
                **{
                    k: v
                    for k, v in item.items()
                    if k not in ("module", "config", "names")
                },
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
    if live_mod := tlc.get("live_module"):
        print(
            f"TLC_LIVE_MODULE=${{TLC_LIVE_MODULE:-{shlex.quote(str(live_mod))}}}"
        )
    live_props = None
    if config and config in tlc.get("live_properties_by_config", {}):
        live_props = tlc["live_properties_by_config"][config]
    elif "live_properties" in tlc:
        live_props = tlc["live_properties"]
    if live_props:
        joined = (
            " ".join(live_props)
            if isinstance(live_props, list)
            else str(live_props)
        )
        print(
            f"TLC_LIVE_PROPERTIES=${{TLC_LIVE_PROPERTIES:-{shlex.quote(joined)}}}"
        )
    if live_spec := tlc.get("live_spec"):
        print(
            f"TLC_LIVE_SPEC=${{TLC_LIVE_SPEC:-{shlex.quote(str(live_spec))}}}"
        )
    return 0


def cmd_proof_env(model: str) -> int:
    model_dir, data = load_model(model)
    proof = data.get("proof", {})
    modules = proof.get("modules")
    if not modules:
        proof_dir = model_dir / "proof"
        modules = (
            sorted(p.stem for p in proof_dir.glob("*.tla"))
            if proof_dir.is_dir()
            else []
        )
    if not modules:
        raise SystemExit(
            f"FAIL: model {model!r} declares no TLAPS proof modules"
        )
    quoted = " ".join(shlex.quote(str(m)) for m in modules)
    print(f"PROOF_MODULES=({quoted})")
    if stretch := proof.get("stretch"):
        print(f"export TLAPS_STRETCH=${{TLAPS_STRETCH:-{stretch}}}")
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
    flags: list[str] = []
    for mod in verus.get("only_modules", []):
        flags.extend(["--verify-only-module", str(mod)])
    for mod in verus.get("modules", []):
        flags.extend(["--verify-module", str(mod)])
    print(f"VERUS_FLAGS=({' '.join(shlex.quote(f) for f in flags)})")
    return 0


def cmd_apalache_env(model: str) -> int:
    _, data = load_model(model)
    apalache = data.get("apalache")
    if not apalache:
        raise SystemExit(
            f"FAIL: model {model!r} declares no Apalache inductive step checks"
        )
    groups = [str(n) for n in range(1, int(apalache["groups"]) + 1)]
    print(f"APALACHE_DEFAULT_GROUPS=({' '.join(groups)})")
    extra = ["--no-deadlock"] if apalache.get("no_deadlock") else []
    print(f"APALACHE_EXTRA_ARGS=({' '.join(shlex.quote(a) for a in extra)})")
    return 0


def cmd_suite(model: str, parts: list[str]) -> int:
    model_dir, data = load_model(model)
    suite = data.get("suite")
    if not suite:
        raise SystemExit(
            f"FAIL: model {model!r} declares no verification suite"
        )

    selected = parts or list(suite.get("default_parts", []))
    part_tables: dict[str, Any] = suite.get("parts", {})
    unknown = [part for part in selected if part not in part_tables]
    if unknown:
        known = ", ".join(sorted(part_tables))
        bad = ", ".join(unknown)
        raise SystemExit(
            f"FAIL: unknown suite part(s) for {model}: {bad} (known: {known})"
        )

    logs_dir = Path(
        os.environ.get("TLC_LOGS")
        or (REPO_ROOT / "artifacts" / "verification" / model / "suite")
    )
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_file = logs_dir / "suite.txt"
    base_env = dict(os.environ)
    base_env["TLC_LOGS"] = str(logs_dir)
    base_env.setdefault("TLC_STATES", str(logs_dir))

    default_jobs = max(1, host_cpus() // 4)
    jobs = max(1, int(os.environ.get("SUITE_JOBS", str(default_jobs))))
    verdict_lines: list[str] = []

    for part_name in selected:
        part_spec = part_tables[part_name]
        checks = expand_tlc_part(part_spec)
        part_parallel = bool(part_spec.get("parallel", True))
        concurrency = (
            min(jobs, len(checks))
            if part_parallel and len(checks) > 1 and jobs > 1
            else 1
        )

        part_env = dict(base_env)
        if "TLC_WORKERS" not in os.environ:
            part_env["TLC_WORKERS"] = str(
                max(1, host_cpus() // (2 * concurrency))
            )
        if "TLC_HEAP" not in os.environ:
            part_env["TLC_HEAP"] = (
                f"{max(512, host_mem_avail_mb() // (2 * concurrency))}m"
            )

        def run_one(
            item: dict[str, Any], env: dict[str, str] = part_env
        ) -> list[str]:
            kind = item["kind"]
            if kind == "tlc":
                return [run_tlc_check(model, item, env)]
            if kind == "verus":
                return [run_verus_check(model, item, env)]
            if kind == "z3_unsat":
                return [run_z3_unsat_check(model_dir, item)]
            if kind == "cmd":
                return run_command_check(model_dir, item, env)
            raise ValueError(f"unsupported check kind {kind!r}")

        if concurrency > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency
            ) as pool:
                for lines in pool.map(run_one, checks):
                    verdict_lines.extend(lines)
        else:
            for item in checks:
                verdict_lines.extend(run_one(item))

    verdict_lines.sort()
    results_file.write_text(
        "\n".join(verdict_lines) + ("\n" if verdict_lines else "")
    )
    for line in verdict_lines:
        print(line)
    return 1 if any(line.startswith("FAIL") for line in verdict_lines) else 0


def _check_no_host_resource_keys(
    table: dict[str, Any], context: str, errors: list[str]
) -> None:
    forbidden = sorted(HOST_RESOURCE_KEYS.intersection(table))
    if forbidden:
        keys = ", ".join(forbidden)
        errors.append(
            f"{context}: host resource keys belong in env/OS defaults, "
            f"not model.toml: {keys}"
        )


def _validate_cmd_check(
    model: str,
    model_dir: Path,
    part_name: str,
    check: dict[str, Any],
    errors: list[str],
) -> None:
    _check_no_host_resource_keys(
        check, f"{model}.{part_name}.{check.get('label', 'cmd')}", errors
    )
    cwd = model_dir / check.get("cwd", "scripts")
    if not cwd.is_dir():
        errors.append(
            f"{model}.{part_name}: missing cmd cwd {cwd.relative_to(REPO_ROOT)}"
        )
        return
    raw_argv = check.get("argv", [])
    if not raw_argv:
        errors.append(f"{model}.{part_name}: cmd check has empty argv")
        return
    dummy_logs = str(REPO_ROOT / "artifacts" / "verification" / model / "suite")
    expanded = expand_command_argv(model_dir, raw_argv, dummy_logs)
    for raw_tok, exp_tok in zip(raw_argv, expanded):
        raw_s = str(raw_tok)
        if (
            "{PREP_DIR}" in raw_s
            or "{TLC_LOGS}" in raw_s
            or "{PYTHON}" in raw_s
        ):
            continue
        is_path_token = (
            raw_s.startswith(("./", "../"))
            or any(
                var in raw_s for var in ("{ROOT}", "{MODEL_DIR}", "{VERIF_DIR}")
            )
            or raw_s.endswith(
                (".py", ".sh", ".rs", ".tla", ".cfg", ".smt2", ".toml")
            )
        )
        if not is_path_token:
            continue
        resolved = (
            Path(exp_tok)
            if Path(exp_tok).is_absolute()
            else (cwd / exp_tok).resolve()
        )
        if not resolved.exists():
            label = check.get("label", "")
            errors.append(
                f"{model}.{part_name}: cmd {label!r} references missing "
                f"path {raw_s!r}"
            )


def cmd_validate() -> int:
    """Validate every `<model>/model.toml` manifest structurally."""
    models = list_models()
    if not models:
        raise SystemExit("FAIL: no model.toml manifests found")
    errors: list[str] = []
    for model in models:
        model_dir, data = load_model(model)
        if tlc := data.get("tlc"):
            _check_no_host_resource_keys(tlc, f"{model}.tlc", errors)
        if proof := data.get("proof"):
            _check_no_host_resource_keys(proof, f"{model}.proof", errors)
            for mod in proof.get("modules", []):
                if not (model_dir / "proof" / f"{mod}.tla").is_file():
                    errors.append(f"{model}: missing proof/{mod}.tla")
        if verus := data.get("verus"):
            _check_no_host_resource_keys(verus, f"{model}.verus", errors)
            if "standalone" in verus:
                errors.append(
                    f"{model}.verus: standalone proofs are unsupported"
                )
            if not verus.get("modules") and not verus.get("only_modules"):
                errors.append(
                    f"{model}.verus: must declare modules or only_modules"
                )
        if suite := data.get("suite"):
            _check_no_host_resource_keys(suite, f"{model}.suite", errors)
            part_tables = suite.get("parts", {})
            for part in suite.get("default_parts", []):
                if part not in part_tables:
                    errors.append(
                        f"{model}: default_parts names unknown part {part!r}"
                    )
            for part_name, part_spec in part_tables.items():
                _check_no_host_resource_keys(
                    part_spec, f"{model}.suite.parts.{part_name}", errors
                )
                for check in expand_tlc_part(part_spec):
                    check_id = check.get(
                        "label", check.get("module", check["kind"])
                    )
                    _check_no_host_resource_keys(
                        check, f"{model}.{part_name}.{check_id}", errors
                    )
                    if check["kind"] == "tlc":
                        cfg = check["config"]
                        if not (model_dir / "configs" / f"{cfg}.cfg").is_file():
                            errors.append(
                                f"{model}.{part_name}: "
                                f"missing configs/{cfg}.cfg"
                            )
                        mod = check["module"]
                        if not (
                            (model_dir / "configs" / f"{mod}.tla").is_file()
                            or (model_dir / "model" / f"{mod}.tla").is_file()
                        ):
                            errors.append(
                                f"{model}.{part_name}: missing {mod}.tla"
                            )
                    elif check["kind"] == "z3_unsat":
                        if not (model_dir / check["file"]).is_file():
                            errors.append(
                                f"{model}.{part_name}: missing {check['file']}"
                            )
                    elif check["kind"] == "cmd":
                        _validate_cmd_check(
                            model, model_dir, part_name, check, errors
                        )
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"ok    verification manifests: {len(models)} models valid")
    return 0


def cmd_list(proofs: bool, suites: bool, verus: bool, as_json: bool) -> int:
    models = list_models()
    selected: list[str] = []
    for model in models:
        model_dir, data = load_model(model)
        if proofs:
            proof = data.get("proof", {})
            mods = proof.get("modules")
            if not mods:
                proof_dir = model_dir / "proof"
                mods = (
                    sorted(p.stem for p in proof_dir.glob("*.tla"))
                    if proof_dir.is_dir()
                    else []
                )
            if not mods:
                continue
        if suites and not data.get("suite"):
            continue
        if verus and not data.get("verus"):
            continue
        selected.append(model)
    if as_json:
        print(json.dumps(selected))
    else:
        for model in selected:
            print(model)
    return 0


def _has_proof_modules(model: str) -> bool:
    model_dir, data = load_model(model)
    if data.get("proof", {}).get("modules"):
        return True
    proof_dir = model_dir / "proof"
    return proof_dir.is_dir() and any(proof_dir.glob("*.tla"))


def cmd_prove_all(models: list[str]) -> int:
    targets = models or [m for m in list_models() if _has_proof_modules(m)]
    failed: list[str] = []
    for model in targets:
        proc = subprocess.run([str(SCRIPTS_DIR / "prove.sh"), model])
        if proc.returncode != 0:
            failed.append(model)
    if failed:
        print(
            f"FAIL: TLAPS proofs failed for: {', '.join(failed)}",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_suite_all(models: list[str], exclude_parts: list[str]) -> int:
    excluded = set(exclude_parts)
    targets = models or [
        m for m in list_models() if load_model(m)[1].get("suite")
    ]
    failed: list[str] = []
    orig_logs = os.environ.get("TLC_LOGS")
    for model in targets:
        _, data = load_model(model)
        suite = data.get("suite")
        if not suite:
            continue
        parts = [p for p in suite.get("default_parts", []) if p not in excluded]
        if not parts:
            continue
        # Preserve per-model log isolation when running multiple models with
        # a shared TLC_LOGS root.
        if orig_logs and len(targets) > 1:
            os.environ["TLC_LOGS"] = str(Path(orig_logs) / model / "suite")
        try:
            rc = cmd_suite(model, parts)
        finally:
            if orig_logs is None:
                os.environ.pop("TLC_LOGS", None)
            else:
                os.environ["TLC_LOGS"] = orig_logs
        if rc != 0:
            failed.append(model)
    if failed:
        print(
            f"FAIL: verification suites failed for: {', '.join(failed)}",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generic formal verification model runner."
    )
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

    p_list = sub.add_parser("list")
    p_list.add_argument("--proofs", action="store_true")
    p_list.add_argument("--suites", action="store_true")
    p_list.add_argument("--verus", action="store_true")
    p_list.add_argument("--json", action="store_true")

    p_prove_all = sub.add_parser("prove-all")
    p_prove_all.add_argument("models", nargs="*")

    p_suite_all = sub.add_parser("suite-all")
    p_suite_all.add_argument(
        "--exclude-part", action="append", default=[], dest="exclude_parts"
    )
    p_suite_all.add_argument("models", nargs="*")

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
        return cmd_list(args.proofs, args.suites, args.verus, args.json)
    if args.command == "prove-all":
        return cmd_prove_all(args.models)
    if args.command == "suite-all":
        return cmd_suite_all(args.models, args.exclude_parts)
    if args.command == "validate":
        return cmd_validate()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
