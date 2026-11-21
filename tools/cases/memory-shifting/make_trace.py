"""Writes the shifting-mix workload, as JSON lines of requests.

Fixed before any run: six phases of 300 requests each, alternating a
long-heavy mix (80% long, 20% short) and a short-heavy mix (20% long, 80%
short). A long request has a prompt of 8192 to 16384 tokens and an output of
512 to 2048; a short one a prompt of 128 to 1024 and an output of 64 to 512,
each uniform and rounded down to whole 64-token pages, at least one page.
Eight requests arrive per step, so phases overlap and requests end at
scattered times. Seed 20261129, or the seed given after the path.
"""

import json
import random
import sys

PAGE = 64


def pages(rng, low, high):
    return max(PAGE, rng.randint(low, high) // PAGE * PAGE)


def main(path, seed=20261129):
    rng = random.Random(seed)
    requests = []
    for phase in range(6):
        long_share = 0.8 if phase % 2 == 0 else 0.2
        for _ in range(300):
            if rng.random() < long_share:
                prompt = pages(rng, 8192, 16384)
                output = pages(rng, 512, 2048)
            else:
                prompt = pages(rng, 128, 1024)
                output = pages(rng, 64, 512)
            requests.append(
                {
                    "arrival": len(requests) // 8,
                    "prompt": prompt,
                    "output": output,
                }
            )
    with open(path, "w") as file:
        for request in requests:
            file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:3]))
