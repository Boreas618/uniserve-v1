"""Writes the chat rows of the memory-shifting comparison from its traces.

Each trace row (`artifacts/memory-design/make_trace.py`: `arrival`, `prompt`,
`output`, both in tokens) becomes one `evoserve-eval` JSON Lines row whose
single user message renders, through the checkpoint's chat template with its
generation prompt and no template arguments, to exactly `prompt` tokens, and
whose `output_len` is `output` (the request's `max_completion_tokens`).

The message is a sequence of words, each one token of the checkpoint's
tokenizer whether or not a space precedes it, so a message of `n` words is `n`
tokens and the pre-tokenizer splits it at every space. A row's message has
`prompt - T` words, `T` being the template's own tokens (measured here as the
rendered length less the message length, and required to be the same for
every row). The first two words spell the row's index in base `len(WORDS)`, so
every message differs from every other; the rest are drawn from one
`random.Random(SEED)` stream in row order. Every row's rendered length is
checked against `prompt` before the file is written.

The rows are a pure function of the trace, the checkpoint's tokenizer and chat
template, and `SEED`. The output keeps the trace's order; a row's `metadata`
holds its trace fields and `T`. A manifest beside the outputs records the
SHA-256 of every trace and output file.

Usage (an interpreter with `transformers`, such as the SGLang reference
environment):

    python make_prompts.py --model "$EVOSERVE_MODELS_DIR/Qwen3.6-35B-A3B" \
        --out-dir artifacts/memory-design/e2e/prompts \
        artifacts/memory-design/shifting.jsonl ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

# The filler stream's seed, fixed before any run.
SEED = 20261130

# How many words the filler draws from: the first this many qualifying
# vocabulary entries by token id.
VOCABULARY = 4096

# Index words lead each message; a row index must fit in them.
INDEX_WORDS = 2


def words(tokenizer: Tokenizer) -> list[str]:
    """The filler vocabulary, in token-id order.

    A word qualifies when it is four to eight lowercase ASCII letters and
    encodes to one token both bare and after a space, the latter being its own
    vocabulary entry; a sequence of them joined by spaces is then one token per
    word.
    """
    entries = sorted(
        (index, token[1:])
        for token, index in tokenizer.get_vocab().items()
        # `Ġ` is the byte-level encoding of a leading space.
        if re.fullmatch("Ġ[a-z]{4,8}", token)
    )
    chosen = []
    for index, word in entries:
        bare = tokenizer.encode(word, add_special_tokens=False).ids
        spaced = tokenizer.encode(" " + word, add_special_tokens=False).ids
        if len(bare) == 1 and spaced == [index]:
            chosen.append(word)
        if len(chosen) == VOCABULARY:
            return chosen
    raise SystemExit(f"only {len(chosen)} qualifying words, need {VOCABULARY}")


def message(index: int, count: int, vocabulary: list[str], rng) -> str:
    """A message of `count` words led by the row index's words."""
    base = len(vocabulary)
    if index >= base**INDEX_WORDS:
        raise SystemExit(f"row {index} does not fit {INDEX_WORDS} index words")
    lead = [
        vocabulary[(index // base**place) % base]
        for place in reversed(range(INDEX_WORDS))
    ]
    rest = [vocabulary[rng.randrange(base)] for _ in range(count - INDEX_WORDS)]
    return " ".join(lead + rest)


def rendered_length(chat, content: str) -> int:
    """The token count of `content` as one user turn and a generation prompt."""
    ids = chat.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
    )
    # Newer releases return a BatchEncoding; older ones the id list.
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return len(ids)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(trace: Path, out: Path, tokenizer, chat, vocabulary) -> dict:
    """Writes `out` from `trace`; returns the trace's manifest entry."""
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    rng = random.Random(SEED)

    # The template's own tokens, from a message of known length.
    probe = message(0, 64, vocabulary, random.Random(SEED))
    template = rendered_length(chat, probe) - 64

    seen = set()
    lines = []
    for index, row in enumerate(rows):
        prompt, output = row["prompt"], row["output"]
        count = prompt - template
        if count < INDEX_WORDS:
            raise SystemExit(f"{trace}:{index + 1}: prompt {prompt} too short")
        content = message(index, count, vocabulary, rng)

        # The two properties the comparison's validity rests on: the message
        # is `count` tokens, and the rendered prompt is exactly `prompt`.
        tokens = len(tokenizer.encode(content, add_special_tokens=False).ids)
        rendered = rendered_length(chat, content)
        if tokens != count or rendered != prompt:
            raise SystemExit(
                f"{trace}:{index + 1}: message {tokens} tokens (want {count}),"
                f" rendered {rendered} (want {prompt})"
            )
        if content in seen:
            raise SystemExit(f"{trace}:{index + 1}: message repeats")
        seen.add(content)

        lines.append(
            json.dumps(
                {
                    "id": f"{trace.stem}-{index:04d}",
                    "prompt": content,
                    "prompt_len": prompt,
                    "output_len": output,
                    "metadata": {
                        "arrival": row["arrival"],
                        "prompt": prompt,
                        "output": output,
                        "template_tokens": template,
                    },
                }
            )
        )
    out.write_text("\n".join(lines) + "\n")
    return {
        "trace": str(trace),
        "trace_sha256": sha256(trace),
        "rows": len(rows),
        "template_tokens": template,
        "prompts": str(out),
        "prompts_sha256": sha256(out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    chat = AutoTokenizer.from_pretrained(args.model)
    vocabulary = words(tokenizer)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "model": str(args.model),
        "seed": SEED,
        "vocabulary": VOCABULARY,
        "files": [
            convert(
                trace,
                args.out_dir / trace.name,
                tokenizer,
                chat,
                vocabulary,
            )
            for trace in args.traces
        ],
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
