"""Writes the prompts of the microbatch throughput measurement (measure.sh).

`python3 prompts.py <path>` writes 1024 JSON Lines rows, `{"id", "prompt"}`:
short distinct requests for a long answer, so the measured steps are decodes.
The rows follow from this file alone; a run that finds the file already
written with the same rows leaves it as it is.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

#: The rows the measurement's points draw from.
COUNT = 1024

SUBJECTS = (
    "the history of the printing press",
    "how a lighthouse keeper spends a winter",
    "the life cycle of a star",
    "the engineering of suspension bridges",
    "a journey along an old trade route",
    "the chemistry of bread baking",
    "how ocean currents shape the climate",
    "the invention of the mechanical clock",
)

FORMS = (
    "Write a long, detailed essay about {subject}.",
    "Tell a long story about {subject}, chapter by chapter.",
    "Explain {subject} step by step, at length, for a curious student.",
    "Write a detailed report on {subject} with many examples.",
)


def rows() -> list[dict[str, str]]:
    """The measurement's rows, in order."""
    out = []
    for index in range(COUNT):
        subject = SUBJECTS[index % len(SUBJECTS)]
        form = FORMS[(index // len(SUBJECTS)) % len(FORMS)]
        prompt = f"{form.format(subject=subject)} (Request {index}.)"
        out.append({"id": f"decode-{index:04d}", "prompt": prompt})
    return out


def main() -> None:
    """Write the rows to the path the command names."""
    path = Path(sys.argv[1])
    text = "".join(json.dumps(row) + "\n" for row in rows())
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


if __name__ == "__main__":
    main()
