"""Writes the fixed-length trace of the serving-cost comparison (protocol.md).

`python3 make_trace.py <path>` writes `ROWS` JSON Lines rows, each
`{"arrival": 0.0, "prompt": PROMPT, "output": OUTPUT}` in tokens: the row form
`../memory-shifting/make_prompts.py` turns into chat rows whose rendered prompt
is exactly `prompt` tokens and whose `output_len` is `output`. Arrivals are
unused: every point of the comparison is a closed loop.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: The rows the comparison's points draw from, in order: the largest point
#: measures 1024 requests.
ROWS = 1024

#: Prompt and output tokens of every request.
PROMPT = 1024
OUTPUT = 1024


def main() -> None:
    """Write the trace to the path the command names."""
    path = Path(sys.argv[1])
    row = json.dumps({"arrival": 0.0, "prompt": PROMPT, "output": OUTPUT})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((row + "\n") * ROWS)


if __name__ == "__main__":
    main()
