"""Writes the two-tenant rows of the composition experiment (protocol.md).

`python3 make_rows.py --model MODEL_DIR --out-dir DIR` writes, in `DIR`:

- `tenants-trace.jsonl`: `ROWS` trace rows in arrival order, each a tenant
  drawn by `random.Random(SEED)` with the shares of `TENANTS`, and that
  tenant's prompt and output tokens;
- `tenants.jsonl`: the chat rows of `../memory-shifting/make_prompts.py` for
  that trace (each rendered prompt exactly its row's tokens, every message
  unique), each with `cache_salt` set to its tenant's name, which the request
  carries and which names the tenant to the deployment's schedule, and
  `metadata.tenant`;
- `alone.jsonl`: the first `ALONE` rows of each tenant, the tenants in turn,
  which the unloaded point measures one at a time;
- `manifest.json`: every file's SHA-256 and the generator's constants.

The rows are a pure function of the checkpoint's tokenizer and chat template
and the constants below. Run it with an interpreter that has `transformers`
(the SGLang reference environment of the case studies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "memory-shifting")
)
import make_prompts  # noqa: E402

#: The seed of the tenants' order, fixed before any run.
SEED = 20261130

#: The rows a point draws from, each sent once.
ROWS = 2400

#: Each tenant: its share of the requests, prompt tokens and output tokens.
#: `interactive` is short chat turns; `batch` is long documents summarized at
#: length, which hold most of the prefill work.
TENANTS = {
    "interactive": (0.75, 512, 128),
    "batch": (0.25, 3072, 512),
}

#: The rows of each tenant the unloaded point measures.
ALONE = 8


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace() -> list[dict]:
    """The trace rows: a tenant per row, drawn by its share."""
    rng = random.Random(SEED)
    names = list(TENANTS)
    shares = [TENANTS[name][0] for name in names]
    rows = []
    for _ in range(ROWS):
        tenant = rng.choices(names, weights=shares)[0]
        _, prompt, output = TENANTS[tenant]
        rows.append(
            {
                "arrival": 0.0,
                "prompt": prompt,
                "output": output,
                "tenant": tenant,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = trace()
    traced = args.out_dir / "tenants-trace.jsonl"
    traced.write_text("".join(json.dumps(row) + "\n" for row in rows))

    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    chat = AutoTokenizer.from_pretrained(args.model)
    vocabulary = make_prompts.words(tokenizer)
    out = args.out_dir / "tenants.jsonl"
    converted = make_prompts.convert(traced, out, tokenizer, chat, vocabulary)

    # The tenant of each chat row, from the trace row it was made from.
    chat_rows = [json.loads(line) for line in out.read_text().splitlines()]
    for row, traced_row in zip(chat_rows, rows, strict=True):
        row["cache_salt"] = traced_row["tenant"]
        row["metadata"]["tenant"] = traced_row["tenant"]
    out.write_text("".join(json.dumps(row) + "\n" for row in chat_rows))

    alone = []
    for index in range(ALONE):
        for tenant in TENANTS:
            mine = [
                row for row in chat_rows if row["metadata"]["tenant"] == tenant
            ]
            alone.append(mine[index])
    alone_path = args.out_dir / "alone.jsonl"
    alone_path.write_text("".join(json.dumps(row) + "\n" for row in alone))

    manifest = {
        "model": str(args.model),
        "seed": SEED,
        "rows": ROWS,
        "tenants": {
            name: {"share": share, "prompt": prompt, "output": output}
            for name, (share, prompt, output) in TENANTS.items()
        },
        "counts": {
            name: sum(row["metadata"]["tenant"] == name for row in chat_rows)
            for name in TENANTS
        },
        "template_tokens": converted["template_tokens"],
        "files": {
            path.name: sha256(path) for path in (traced, out, alone_path)
        },
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
