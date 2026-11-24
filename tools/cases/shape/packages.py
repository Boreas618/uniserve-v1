"""Writes the hosts and host-local paths of case 2's packages in place.

The tracked packages under packages/ name their two hosts and the host-local
state directory by the placeholders `{primary_host}`, `{secondary_host}` and
`{cases_state}`; this script replaces them with `EVOSERVE_HOSTS` and
`EVOSERVE_CASES_STATE` (../scripts/env.py) in the copy it runs in, the export
of the tree under test (`scripts/tree.sh` runs it there). Running it again on
a rendered copy changes nothing.

Run from anywhere: `python3 packages.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import env  # noqa: E402

PACKAGES = Path(__file__).resolve().parent / "packages"


def main() -> None:
    primary, secondary = env.hosts()
    values = {
        "{primary_host}": primary,
        "{secondary_host}": secondary,
        "{cases_state}": str(env.cases_state()),
    }
    for manifest in sorted(PACKAGES.glob("*/Cargo.toml")):
        text = manifest.read_text()
        rendered = text
        for placeholder, value in values.items():
            rendered = rendered.replace(placeholder, value)
        if rendered != text:
            manifest.write_text(rendered)
        print(manifest.parent)


if __name__ == "__main__":
    main()
