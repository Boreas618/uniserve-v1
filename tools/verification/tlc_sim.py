#!/usr/bin/env python3
"""TLC `-simulate` traces and TLA+ values for the TLA+ -> Rust cross-checks.

Invokes TLC with `-simulate num=N,file=... -depth D -seed S` to generate genuine
model behaviours with exact action names, arguments, and full post-states, and
serializes them as structured JSON for the Rust replay drivers that
`tlc_drive.py` and the models' `scripts/tlc_drive.py` compile against
`core/src/`.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import tool_paths as _tool_paths
from tool_paths import find_java

REPO = Path(__file__).resolve().parents[2]
TLA_TOOLS = _tool_paths.find_tla_tools()


# ---------------------------------------------------------------------------
# Recursive-descent parser for TLC value expressions
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<LDBR><<)
      | (?P<RDBR>>>)
      | (?P<MAPSTO>\|->)
      | (?P<COLONGT>:>)
      | (?P<ATAT>@@)
      | (?P<STRING>"(?:\\.|[^"\\])*")
      | (?P<INT>-?\d+)
      | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<PUNCT>[{}\[\](),=])
    )
    """,
    re.VERBOSE,
)


class ParseError(ValueError):
    pass


def tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(text, pos)
        if not m:
            raise ParseError(f"unexpected character at {pos}: {text[pos:pos+40]!r}")
        kind = m.lastgroup
        assert kind is not None
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


class Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.i = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self) -> tuple[str, str]:
        if self.i >= len(self.tokens):
            raise ParseError("unexpected EOF")
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def expect(self, kind: str, val: str | None = None) -> str:
        k, v = self.next()
        if k != kind or (val is not None and v != val):
            raise ParseError(f"expected ({kind}, {val}), got ({k}, {v})")
        return v

    def parse_value(self) -> Any:
        tok = self.peek()
        if tok is None:
            raise ParseError("unexpected EOF parsing value")
        k, v = tok
        if k == "STRING":
            self.next()
            return json.loads(v)
        if k == "INT":
            self.next()
            return int(v)
        if k == "IDENT":
            self.next()
            if v == "TRUE":
                return True
            if v == "FALSE":
                return False
            return v
        if k == "LDBR":
            return self.parse_seq()
        if k == "PUNCT" and v == "{":
            return self.parse_set()
        if k == "PUNCT" and v == "[":
            return self.parse_record()
        if k == "PUNCT" and v == "(":
            return self.parse_fn()
        raise ParseError(f"unexpected token {tok} at index {self.i}")

    def parse_seq(self) -> list[Any]:
        self.expect("LDBR")
        items: list[Any] = []
        if self.peek() and self.peek()[0] == "RDBR":
            self.next()
            return items
        while True:
            items.append(self.parse_value())
            if self.peek() and self.peek() == ("PUNCT", ","):
                self.next()
                continue
            self.expect("RDBR")
            return items

    def parse_set(self) -> dict[str, Any]:
        self.expect("PUNCT", "{")
        items: list[Any] = []
        if self.peek() == ("PUNCT", "}"):
            self.next()
            return {"$set": items}
        while True:
            items.append(self.parse_value())
            if self.peek() == ("PUNCT", ","):
                self.next()
                continue
            self.expect("PUNCT", "}")
            return {"$set": items}

    def parse_record(self) -> dict[str, Any]:
        self.expect("PUNCT", "[")
        rec: dict[str, Any] = {}
        if self.peek() == ("PUNCT", "]"):
            self.next()
            return rec
        while True:
            field = self.expect("IDENT")
            self.expect("MAPSTO")
            rec[field] = self.parse_value()
            if self.peek() == ("PUNCT", ","):
                self.next()
                continue
            self.expect("PUNCT", "]")
            return rec

    def parse_fn(self) -> Any:
        self.expect("PUNCT", "(")
        if self.peek() == ("PUNCT", ")"):
            self.next()
            return {"$fn": []}
        first = self.parse_value()
        if self.peek() and self.peek()[0] == "COLONGT":
            self.next()
            val = self.parse_value()
            pairs = [[first, val]]
            while self.peek() and self.peek()[0] == "ATAT":
                self.next()
                k = self.parse_value()
                self.expect("COLONGT")
                v = self.parse_value()
                pairs.append([k, v])
            self.expect("PUNCT", ")")
            return {"$fn": pairs}
        self.expect("PUNCT", ")")
        return first


def parse_tla_value(text: str) -> Any:
    p = Parser(tokenize(text))
    val = p.parse_value()
    return val


def parse_action_header(header: str) -> tuple[str, list[Any]]:
    """Parse e.g. `Admit(q1,<<t1, t2>>,s1)` or `LoseEngine` into `(name, args)`."""
    header = header.strip()
    if "(" not in header:
        return header, []
    idx = header.index("(")
    name = header[:idx].strip()
    # Find matching closing paren at the end.
    args_str = header[idx + 1 : header.rindex(")")].strip()
    if not args_str:
        return name, []
    p = Parser(tokenize(args_str))
    args: list[Any] = []
    while p.peek() is not None:
        args.append(p.parse_value())
        if p.peek() == ("PUNCT", ","):
            p.next()
    return name, args


# `\* <Name line L, col C to line L2, col C2 of module M>`: TLC names a step by the definition
# that holds it, so a step under a quantifier of `Next` is named `Next`; its line names the
# disjunct.
ACTION_RE = re.compile(r"^\\\* <(.+?)\s+line\s+(\d+),\s+col\s+\d+.*?\s+of module\s+([^>]+)>\s*$")
STATE_RE = re.compile(r"^STATE_(\d+)\s*==\s*$")
VAR_RE = re.compile(r"^/\\\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def parse_trace_file(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text().splitlines()
    steps: list[dict[str, Any]] = []
    cur_action: tuple[str, list[Any]] | None = None
    cur_location: tuple[str, int] | None = None
    cur_state_num: int | None = None
    cur_vars: dict[str, list[str]] = {}
    cur_var: str | None = None

    def flush():
        nonlocal cur_action, cur_location, cur_state_num, cur_vars, cur_var
        if cur_state_num is None:
            return
        parsed_state = {}
        for k, chunks in cur_vars.items():
            raw = "\n".join(chunks).strip()
            parsed_state[k] = parse_tla_value(raw)
        name, args = cur_action if cur_action is not None else ("Init", [])
        module, line = cur_location if cur_location is not None else (None, None)
        steps.append(
            {
                "index": cur_state_num,
                "action": name,
                "args": args,
                "module": module,
                "line": line,
                "state": parsed_state,
            }
        )
        cur_action = None
        cur_location = None
        cur_state_num = None
        cur_vars = {}
        cur_var = None

    for line in lines:
        if line.startswith("----") or line.startswith("===="):
            continue
        m_act = ACTION_RE.match(line)
        if m_act:
            flush()
            cur_action = parse_action_header(m_act.group(1))
            cur_location = (m_act.group(3).strip(), int(m_act.group(2)))
            continue
        m_st = STATE_RE.match(line)
        if m_st:
            cur_state_num = int(m_st.group(1))
            cur_vars = {}
            cur_var = None
            continue
        if cur_state_num is not None:
            m_var = VAR_RE.match(line)
            if m_var:
                cur_var = m_var.group(1)
                cur_vars[cur_var] = [m_var.group(2)]
            elif cur_var is not None and line.strip():
                cur_vars[cur_var].append(line)

    flush()
    return steps


def simulate(
    model_dir: Path,
    config: str,
    num: int = 20,
    depth: int = 30,
    seed: int = 12345,
    module: str | None = None,
) -> list[list[dict[str, Any]]]:
    """Run TLC `-simulate` on `model_dir/configs/<config>` and return parsed traces."""
    java = find_java()
    jar = TLA_TOOLS / "tla2tools.jar"
    configs_dir = model_dir / "configs"
    lib_dirs = [
        str(d)
        for d in (model_dir / "model", model_dir / "properties", model_dir / "proof")
        if d.is_dir()
    ]
    tla_mod = module or config
    if not (configs_dir / f"{tla_mod}.tla").is_file():
        # Fall back to model dir if config references a model-level module.
        tla_file = f"{tla_mod}.tla"
    else:
        tla_file = f"{tla_mod}.tla"

    with tempfile.TemporaryDirectory(prefix="tlc-sim-") as tmp:
        tmp_path = Path(tmp)
        trace_prefix = tmp_path / "trace"
        meta_dir = tmp_path / "meta"
        cmd = [
            java,
            "-XX:+UseParallelGC",
            "-Xmx4g",
            f"-DTLA-Library={':'.join(lib_dirs)}",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-config",
            f"{config}.cfg",
            "-simulate",
            f"num={num},file={trace_prefix}",
            "-depth",
            str(depth),
            "-seed",
            str(seed),
            "-workers",
            "1",
            "-metadir",
            str(meta_dir),
            tla_file,
        ]
        res = subprocess.run(cmd, cwd=configs_dir, capture_output=True, text=True)
        files = sorted(Path(p) for p in glob.glob(f"{trace_prefix}*"))
        if not files:
            raise RuntimeError(
                f"TLC simulation produced no traces (rc={res.returncode}):\n"
                f"{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
            )
        return [parse_trace_file(f) for f in files]


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulate TLA+ behaviours and export JSON.")
    ap.add_argument("model_dir", type=Path, help="Path to tools/verification/<model>")
    ap.add_argument("config", help="Config base name under configs/ (e.g. MC_Loss)")
    ap.add_argument("--module", default=None, help="TLA module base name if different from config")
    ap.add_argument("--num", type=int, default=20, help="Number of traces to generate")
    ap.add_argument("--depth", type=int, default=30, help="Max steps per trace")
    ap.add_argument("--seed", type=int, default=12345, help="Deterministic TLC seed")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON file (default: stdout summary)")
    args = ap.parse_args()

    traces = simulate(
        args.model_dir.resolve(),
        args.config,
        num=args.num,
        depth=args.depth,
        seed=args.seed,
        module=args.module,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": args.config, "traces": traces}))
    actions = sorted({step["action"] for tr in traces for step in tr if step["action"] != "Init"})
    total_steps = sum(len(tr) for tr in traces)
    print(
        f"simulated {args.config}: {len(traces)} traces, {total_steps} states, "
        f"{len(actions)} distinct actions: {', '.join(actions)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
