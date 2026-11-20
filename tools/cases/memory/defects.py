"""Generates case 5 item 5's defect-level table from verification logs.

The protocol is artifacts/cases/memory/protocol.md:
"5. Where defects are caught. A table of which level caught which defect: the
design model, the enumeration, the replay of serving traces, the mutations,
with each defect's entry in tools/verification/*/log.md."

Usage:
    python3 defects.py [repo_root] > defects.md
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

LEVEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("mutations", re.compile(r"\bmutat", re.I)),
    (
        "serving trace replay",
        re.compile(
            r"\b(replay|serving trace|trace step|buffer-pool-verify replay)\b",
            re.I,
        ),
    ),
    (
        "enumeration",
        re.compile(
            r"\b(enumerat|agreement|exhaustive|tlc|counterexample|p4|p3|p2|p1)\b",
            re.I,
        ),
    ),
    (
        "design model",
        re.compile(
            r"\b(apalache|tla|model|spec|invariant|fairness|inductive)\b", re.I
        ),
    ),
]

DEFECT_HINT = re.compile(
    r"\b(defect|bug|violat|counterexample|fail(?:ed|ure)?|caught|found|stale|leak|deadlock|race|mismatch|drift|wrong|missing|fix(?:ed)?)\b",
    re.I,
)


def classify_level(text: str) -> str:
    for level, pat in LEVEL_PATTERNS:
        if pat.search(text):
            return level
    return "design model"


def extract_entries(log_path: Path, repo: Path) -> list[dict]:
    """Extracts dated/headed entries that record a caught defect or failure."""
    rel = log_path.relative_to(repo).as_posix()
    component = log_path.parent.name
    lines = log_path.read_text(errors="replace").splitlines()
    entries: list[dict] = []

    current_heading = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            current_heading = line.lstrip("#").strip()
            i += 1
            continue
        # Match bullet or timestamped lines (`- ...`, `2026-...`, `HH:MM ...`).
        stripped = line.strip()
        is_entry = (
            stripped.startswith("- ")
            or re.match(r"^\d{4}-\d{2}-\d{2}\b", stripped) is not None
            or re.match(r"^\d{2}:\d{2}\b", stripped) is not None
        )
        if is_entry and DEFECT_HINT.search(stripped):
            summary = stripped.lstrip("- ").strip()
            if len(summary) > 180:
                summary = summary[:177] + "..."
            entries.append(
                {
                    "level": classify_level(f"{current_heading} {stripped}"),
                    "component": component,
                    "heading": current_heading or "-",
                    "line": i + 1,
                    "ref": f"`{rel}#L{i + 1}`",
                    "summary": summary.replace("|", "\\|"),
                }
            )
        i += 1
    return entries


def main() -> None:
    repo = (
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[3]
    )
    logs = sorted((repo / "tools" / "verification").glob("*/log.md"))
    all_entries: list[dict] = []
    for log_path in logs:
        all_entries.extend(extract_entries(log_path, repo))

    counts: dict[str, int] = {
        "design model": 0,
        "enumeration": 0,
        "serving trace replay": 0,
        "mutations": 0,
    }
    for e in all_entries:
        counts[e["level"]] = counts.get(e["level"], 0) + 1

    print("# Case 5, item 5: defects caught by verification level\n")
    print("| Verification level | Log entries |")
    print("| --- | --- |")
    for level in (
        "design model",
        "enumeration",
        "serving trace replay",
        "mutations",
    ):
        print(f"| {level} | {counts[level]} |")
    print(f"| **Total** | **{len(all_entries)}** |\n")

    print("| Level | Suite | Section | Log entry | Summary |")
    print("| --- | --- | --- | --- | --- |")
    for e in all_entries:
        heading = e["heading"].replace("|", "/")
        print(
            f"| {e['level']} | `{e['component']}` | {heading} | "
            f"{e['ref']} | {e['summary']} |"
        )


if __name__ == "__main__":
    main()
