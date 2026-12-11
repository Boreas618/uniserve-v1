#!/usr/bin/env python3
"""Generate and validate formal verification summaries from real tool logs.

Reads declarative model manifests (`tools/verification/*/model.toml`), the
pinned Verus `vstd` dependency in `core/Cargo.toml`, and real execution logs
(Verus, SANY, TLAPS, TLC suites) to render deterministic JSON and Markdown
summaries and update the generated status block in
`tools/verification/README.md`.

Never fabricates or copies unverified counts: layers whose logs are not present
in the input set are reported explicitly as not collected in this run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
VERIF_DIR = SCRIPTS_DIR.parent
REPO_ROOT = VERIF_DIR.parents[1]
README_PATH = VERIF_DIR / "README.md"
VERSIONS_PATH = SCRIPTS_DIR / "versions.env"

BEGIN_MARKER = "<!-- BEGIN GENERATED: verification-summary -->"
END_MARKER = "<!-- END GENERATED: verification-summary -->"


def list_models() -> list[str]:
    return sorted(
        p.name
        for p in VERIF_DIR.iterdir()
        if p.is_dir() and (p / "model.toml").is_file()
    )


def load_manifest(model: str) -> dict[str, Any]:
    with (VERIF_DIR / model / "model.toml").open("rb") as fh:
        return tomllib.load(fh)


def read_versions_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if not VERSIONS_PATH.is_file():
        return values
    for raw in VERSIONS_PATH.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def read_core_vstd_pin() -> str:
    cargo_toml = REPO_ROOT / "core" / "Cargo.toml"
    with cargo_toml.open("rb") as fh:
        data = tomllib.load(fh)
    dep = data.get("dependencies", {}).get("vstd", "")
    if isinstance(dep, str):
        return dep
    if isinstance(dep, dict):
        return str(dep.get("version", ""))
    return ""


def git_short_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_verus_log(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {
            "status": "not_run",
            "verified": None,
            "errors": None,
            "log": None,
        }
    text = path.read_text(errors="replace")
    matches = re.findall(
        r"^verification results::\s+(\d+)\s+verified,\s+(\d+)\s+errors",
        text,
        re.M,
    )
    if not matches:
        return {
            "status": "fail",
            "verified": 0,
            "errors": None,
            "detail": "missing Verus results line",
            "log": str(path),
        }
    verified_s, errors_s = matches[-1]
    verified = int(verified_s)
    errors = int(errors_s)
    status = "pass" if verified > 0 and errors == 0 else "fail"
    return {
        "status": status,
        "verified": verified,
        "errors": errors,
        "log": str(path),
    }


def parse_sany_log(
    path: Path | None, models: list[str] | None = None
) -> dict[str, Any]:
    expected_models = models if models is not None else list_models()
    if path is None or not path.is_file():
        return {
            "status": "not_run",
            "parsed": 0,
            "errors": 0,
            "by_model": {},
            "missing_models": list(expected_models),
            "log": None,
        }
    by_model: dict[str, dict[str, int]] = {}
    parsed_total = 0
    errors_total = 0
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        m = re.match(
            r"^([A-Za-z0-9_-]+)/([A-Za-z0-9_]+):\s+(parsed|errors)$", line
        )
        if not m:
            continue
        model, _module, verdict = m.groups()
        bucket = by_model.setdefault(model, {"parsed": 0, "errors": 0})
        if verdict == "parsed":
            bucket["parsed"] += 1
            parsed_total += 1
        else:
            bucket["errors"] += 1
            errors_total += 1
    missing_models = [
        m
        for m in expected_models
        if m not in by_model
        or (by_model[m]["parsed"] == 0 and by_model[m]["errors"] == 0)
    ]
    if parsed_total == 0 and errors_total == 0:
        status = "fail"
    elif errors_total > 0:
        status = "fail"
    elif missing_models:
        status = "partial"
    else:
        status = "pass"
    return {
        "status": status,
        "parsed": parsed_total,
        "errors": errors_total,
        "by_model": by_model,
        "missing_models": missing_models,
        "log": str(path),
    }


def _find_tlaps_log(
    tlaps_dir: Path | None, model: str, module: str
) -> Path | None:
    if tlaps_dir is None:
        return None
    candidates = [
        tlaps_dir / model / f"{module}.log",
        tlaps_dir / model / "proof" / f"{module}.log",
        tlaps_dir / f"tlaps-{model}" / f"{module}.log",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def parse_tlaps_module_log(path: Path) -> tuple[str, int, int]:
    """Return `(status, proved_or_total, failed)` from a TLAPS module log."""
    text = path.read_text(errors="replace")
    proved = re.findall(r"All\s+(\d+)\s+obligations?\s+proved\.", text)
    failed = re.findall(r"(\d+)/(\d+)\s+obligations?\s+failed\.", text)
    if failed:
        fail_n, total_n = int(failed[-1][0]), int(failed[-1][1])
        return ("fail", total_n, fail_n)
    if proved:
        return ("pass", int(proved[-1]), 0)
    return ("fail", 0, 1)


def collect_tlaps(models: list[str], tlaps_dir: Path | None) -> dict[str, Any]:
    by_model: dict[str, Any] = {}
    any_run = False
    any_fail = False
    all_declared_proved = True
    total_obligations = 0
    total_failed = 0
    total_modules = 0
    proved_modules = 0

    for model in models:
        manifest = load_manifest(model)
        proof = manifest.get("proof", {})
        modules = list(proof.get("modules", []))
        if not modules:
            proof_dir = VERIF_DIR / model / "proof"
            if proof_dir.is_dir():
                modules = sorted(p.stem for p in proof_dir.glob("*.tla"))
        if not modules:
            by_model[model] = {
                "status": "na",
                "declared_modules": 0,
                "proved_modules": 0,
                "failed_modules": 0,
                "obligations": 0,
                "failed_obligations": 0,
            }
            continue

        total_modules += len(modules)
        m_proved = 0
        m_failed = 0
        m_unrun = 0
        m_obs = 0
        m_fail_obs = 0
        for mod in modules:
            log_path = _find_tlaps_log(tlaps_dir, model, mod)
            if log_path is None:
                m_unrun += 1
                all_declared_proved = False
                continue
            any_run = True
            st, obs, fail_n = parse_tlaps_module_log(log_path)
            m_obs += obs
            m_fail_obs += fail_n
            if st == "pass":
                m_proved += 1
            else:
                m_failed += 1
                any_fail = True
                all_declared_proved = False

        proved_modules += m_proved
        total_obligations += m_obs
        total_failed += m_fail_obs
        if m_failed > 0:
            m_status = "fail"
        elif m_unrun == len(modules):
            m_status = "not_run"
        elif m_unrun > 0:
            m_status = "partial"
        else:
            m_status = "pass"
        by_model[model] = {
            "status": m_status,
            "declared_modules": len(modules),
            "proved_modules": m_proved,
            "failed_modules": m_failed,
            "obligations": m_obs,
            "failed_obligations": m_fail_obs,
        }

    if any_fail:
        overall = "fail"
    elif not any_run:
        overall = "not_run"
    elif all_declared_proved:
        overall = "pass"
    else:
        overall = "partial"

    return {
        "status": overall,
        "declared_modules": total_modules,
        "proved_modules": proved_modules,
        "obligations": total_obligations,
        "failed_obligations": total_failed,
        "by_model": by_model,
    }


def _find_suite_log(suites_dir: Path | None, model: str) -> Path | None:
    if suites_dir is None:
        return None
    candidates = [
        suites_dir / model / "suite.txt",
        suites_dir / model / "suite" / "suite.txt",
        suites_dir / f"tlc-suite-{model}" / "suite.txt",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def collect_suites(
    models: list[str], suites_dir: Path | None
) -> dict[str, Any]:
    by_model: dict[str, Any] = {}
    any_run = False
    any_fail = False
    all_declared_ok = True
    total_ok = 0
    total_fail = 0

    for model in models:
        manifest = load_manifest(model)
        suite = manifest.get("suite")
        if not suite:
            by_model[model] = {
                "status": "na",
                "ok": 0,
                "fail": 0,
                "parts": [],
            }
            continue
        parts = list(suite.get("default_parts", []))
        log_path = _find_suite_log(suites_dir, model)
        if log_path is None:
            all_declared_ok = False
            by_model[model] = {
                "status": "not_run",
                "ok": 0,
                "fail": 0,
                "parts": parts,
            }
            continue
        any_run = True
        ok_n = 0
        fail_n = 0
        for line in log_path.read_text(errors="replace").splitlines():
            if line.startswith("ok "):
                ok_n += 1
            elif line.startswith("FAIL "):
                fail_n += 1
        total_ok += ok_n
        total_fail += fail_n
        if fail_n > 0 or ok_n == 0:
            any_fail = True
            all_declared_ok = False
            m_status = "fail"
        else:
            m_status = "pass"
        by_model[model] = {
            "status": m_status,
            "ok": ok_n,
            "fail": fail_n,
            "parts": parts,
        }

    if any_fail:
        overall = "fail"
    elif not any_run:
        overall = "not_run"
    elif all_declared_ok:
        overall = "pass"
    else:
        overall = "partial"

    return {
        "status": overall,
        "ok": total_ok,
        "fail": total_fail,
        "by_model": by_model,
    }


def build_summary(
    verus_log: Path | None,
    sany_log: Path | None,
    tlaps_dir: Path | None,
    suites_dir: Path | None,
    revision: str | None = None,
) -> dict[str, Any]:
    models = list_models()
    versions = read_versions_env()
    verus = parse_verus_log(verus_log)
    sany = parse_sany_log(sany_log, models)
    tlaps = collect_tlaps(models, tlaps_dir)
    suites = collect_suites(models, suites_dir)
    verus_models = {m: bool(load_manifest(m).get("verus")) for m in models}
    return {
        "revision": revision or git_short_rev(),
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verus_version": versions.get("VERUS_VERSION", "unknown"),
        "vstd_pin": read_core_vstd_pin(),
        "models": models,
        "verus_models": verus_models,
        "verus": verus,
        "sany": sany,
        "tlaps": tlaps,
        "suites": suites,
    }


def _fmt_verus_line(summary: dict[str, Any]) -> str:
    v = summary["verus"]
    if v["status"] == "pass":
        return f"**{v['verified']:,} verified, 0 errors**"
    if v["status"] == "fail":
        return f"FAILED (`verified={v['verified']}`, `errors={v['errors']}`)"
    return "not collected in this run"


def _fmt_sany_cell(sany: dict[str, Any], model: str) -> str:
    if sany["status"] == "not_run":
        return "not collected"
    entry = sany["by_model"].get(model)
    if not entry:
        return "not collected"
    if entry["errors"] == 0:
        return f"{entry['parsed']} parsed, 0 errors"
    return f"FAIL ({entry['parsed']} parsed, {entry['errors']} errors)"


def _fmt_tlaps_cell(entry: dict[str, Any]) -> str:
    st = entry["status"]
    mods = entry["declared_modules"]
    if st == "na":
        return "N/A (TLC only)"
    if st == "not_run":
        return (
            f"{mods} proof modules declared (run nightly via `just prove-tla`)"
        )
    if st == "pass":
        return (
            f"{entry['proved_modules']}/{mods} modules, "
            f"{entry['obligations']:,} obligations proved, 0 failed"
        )
    if st == "partial":
        return (
            f"{entry['proved_modules']}/{mods} modules proved "
            f"({entry['obligations']:,} obligations), remaining not collected"
        )
    return (
        f"FAIL ({entry['proved_modules']}/{mods} proved, "
        f"{entry['failed_modules']} failed, "
        f"{entry['failed_obligations']} obligations failed)"
    )


def _fmt_suite_cell(entry: dict[str, Any]) -> str:
    st = entry["status"]
    if st == "na":
        return "N/A"
    if st == "not_run":
        return (
            f"{len(entry['parts'])} parts declared "
            "(run nightly via `just verify-suites`)"
        )
    if st == "pass":
        return f"{entry['ok']} ok, 0 FAIL"
    return f"FAIL ({entry['ok']} ok, {entry['fail']} FAIL)"


def render_markdown(summary: dict[str, Any]) -> str:
    sany = summary["sany"]
    tlaps = summary["tlaps"]
    suites = summary["suites"]
    if sany["status"] == "pass":
        sany_text = f"**{sany['parsed']} modules parsed, 0 errors**"
    elif sany["status"] == "not_run":
        sany_text = "not collected in this run"
    elif sany["status"] == "partial":
        missing_n = len(sany.get("missing_models", []))
        total_m = len(summary["models"])
        sany_text = (
            f"partial ({sany['parsed']} modules parsed, "
            f"{missing_n}/{total_m} models missing)"
        )
    else:
        sany_text = (
            f"FAIL ({sany['parsed']} modules parsed, {sany['errors']} errors)"
        )
    if tlaps["status"] == "pass":
        tlaps_text = (
            f"**{tlaps['proved_modules']}/{tlaps['declared_modules']} modules, "
            f"{tlaps['obligations']:,} obligations proved, 0 failed**"
        )
    elif tlaps["status"] == "not_run":
        tlaps_text = (
            f"{tlaps['declared_modules']} proof modules declared "
            "(collected by daily CI `tlaps` matrix / `just prove-tla`)"
        )
    else:
        tlaps_text = (
            f"{tlaps['status']} "
            f"({tlaps['proved_modules']}/{tlaps['declared_modules']} modules, "
            f"{tlaps['obligations']:,} obligations, "
            f"{tlaps['failed_obligations']} failed)"
        )

    if suites["status"] == "pass":
        suites_text = f"**{suites['ok']} ok, 0 FAIL**"
    elif suites["status"] == "not_run":
        suites_text = (
            "collected by daily CI `tlc-suites` matrix / `just verify-suites`"
        )
    else:
        suites_text = (
            f"{suites['status']} ({suites['ok']} ok, {suites['fail']} FAIL)"
        )

    verus_line = _fmt_verus_line(summary)
    lines = [
        f"Generated by `tools/verification/scripts/report.py` at revision "
        f"`{summary['revision']}` ({summary['generated_utc']}), Verus "
        f"`{summary['verus_version']}` "
        f'(`vstd = "{summary["vstd_pin"]}"` in `core/Cargo.toml`).',
        "",
        "- **Verus (`just verus-core`, full `hlse-core` in place, 0 escapes)**:"
        f" {verus_line}",
        f"- **SANY (`just verify-tla`)**: {sany_text}",
        f"- **TLAPS (`just prove-tla`)**: {tlaps_text}",
        f"- **TLC & trace suites (`just verify-suites`)**: {suites_text}",
        "",
        "| Model | In-place Verus | SANY | TLAPS | TLC & trace suites |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model in summary["models"]:
        verus_cell = (
            "included in `verus_core.sh`"
            if summary["verus_models"][model]
            else "N/A"
        )
        lines.append(
            f"| [`{model}/`]({model}/README.md) "
            f"| {verus_cell} "
            f"| {_fmt_sany_cell(sany, model)} "
            f"| {_fmt_tlaps_cell(tlaps['by_model'][model])} "
            f"| {_fmt_suite_cell(suites['by_model'][model])} |"
        )
    return "\n".join(lines) + "\n"


def update_readme(markdown: str) -> None:
    text = README_PATH.read_text()
    if BEGIN_MARKER not in text or END_MARKER not in text:
        rel_readme = README_PATH.relative_to(REPO_ROOT)
        raise SystemExit(
            f"FAIL: {rel_readme} is missing generated summary markers"
        )
    before, rest = text.split(BEGIN_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    updated = f"{before}{BEGIN_MARKER}\n{markdown}{END_MARKER}{after}"
    README_PATH.write_text(updated)


def cmd_check_readme() -> int:
    errors: list[str] = []
    if not README_PATH.is_file():
        print(
            "FAIL: tools/verification/README.md does not exist", file=sys.stderr
        )
        return 1
    text = README_PATH.read_text()
    if BEGIN_MARKER not in text or END_MARKER not in text:
        errors.append(
            "tools/verification/README.md must contain generated markers "
            f"`{BEGIN_MARKER}` and `{END_MARKER}`"
        )
        outside = text
        inside = ""
    else:
        before, rest = text.split(BEGIN_MARKER, 1)
        inside, after = rest.split(END_MARKER, 1)
        outside = before + "\n" + after

    # Every model manifest must appear in both sections of the README.
    models = list_models()
    for model in models:
        link = f"({model}/README.md)"
        if link not in outside:
            errors.append(
                "tools/verification/README.md descriptive section "
                f"is missing model `{model}`"
            )
        if inside and link not in inside:
            errors.append(
                "tools/verification/README.md generated summary block "
                f"is missing model `{model}`"
            )

    # Reject hand-maintained counts outside the generated block.
    stale_count_patterns = [
        re.compile(r"\b\d[\d,]*\s+obligations?\b", re.I),
        re.compile(r"\b\d[\d,]*\s+verified,\s+\d+\s+errors?\b", re.I),
        re.compile(r"\bAt revision\s+`[0-9a-f]{7,}`", re.I),
    ]
    for lineno, line in enumerate(outside.splitlines(), 1):
        for pat in stale_count_patterns:
            if pat.search(line):
                errors.append(
                    "tools/verification/README.md outside generated block "
                    f"contains hand-maintained count/revision "
                    f"({pat.pattern}): {line.strip()!r}"
                )

    # Verify versions.env matches core/Cargo.toml's vstd pin.
    versions = read_versions_env()
    core_pin = read_core_vstd_pin()
    env_pin = versions.get("VERUS_VSTD_PIN", "")
    if not core_pin or core_pin != env_pin:
        errors.append(
            "tools/verification/scripts/versions.env VERUS_VSTD_PIN "
            f"({env_pin!r}) does not match core/Cargo.toml vstd pin "
            f"({core_pin!r})"
        )

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(
        f"ok    verification README & tool pins: {len(models)} models "
        f"synchronized (vstd {core_pin})"
    )
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    summary = build_summary(
        verus_log=Path(args.verus_log) if args.verus_log else None,
        sany_log=Path(args.sany_log) if args.sany_log else None,
        tlaps_dir=Path(args.tlaps_dir) if args.tlaps_dir else None,
        suites_dir=Path(args.suites_dir) if args.suites_dir else None,
        revision=args.revision,
    )
    markdown = render_markdown(summary)
    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
    if args.markdown:
        out_md = Path(args.markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(markdown)
    if args.readme_update:
        update_readme(markdown)
    if not args.markdown and not args.readme_update:
        sys.stdout.write(markdown)

    if args.require_pass or args.require_complete:
        bad = [
            name
            for name in ("verus", "sany", "tlaps", "suites")
            if summary[name]["status"] == "fail"
            or (
                args.require_complete
                and summary[name]["status"] in ("not_run", "partial")
            )
        ]
        if bad:
            joined = ", ".join(bad)
            print(
                f"FAIL: verification layers incomplete or failed: {joined}",
                file=sys.stderr,
            )
            return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Render and validate formal verification summaries from real logs."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render")
    p_render.add_argument("--verus-log", help="Path to verus-core.log")
    p_render.add_argument("--sany-log", help="Path to sany.sh stdout log")
    p_render.add_argument(
        "--tlaps-dir",
        help=(
            "Directory holding <model>/<Module>.log or "
            "<model>/proof/<Module>.log"
        ),
    )
    p_render.add_argument(
        "--suites-dir",
        help="Directory holding <model>/suite.txt or <model>/suite/suite.txt",
    )
    p_render.add_argument("--revision", help="Override git revision label")
    p_render.add_argument("--json", help="Write machine-readable JSON summary")
    p_render.add_argument("--markdown", help="Write Markdown summary")
    p_render.add_argument(
        "--readme-update",
        action="store_true",
        help=(
            "Update the generated summary block in tools/verification/README.md"
        ),
    )
    p_render.add_argument(
        "--require-pass",
        action="store_true",
        help="Exit non-zero if any collected verification layer failed",
    )
    p_render.add_argument(
        "--require-complete",
        action="store_true",
        help=(
            "Exit non-zero if any verification layer failed, was partial, "
            "or was not collected"
        ),
    )

    sub.add_parser("check-readme")

    args = parser.parse_args()
    if args.command == "render":
        return cmd_render(args)
    if args.command == "check-readme":
        return cmd_check_readme()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
