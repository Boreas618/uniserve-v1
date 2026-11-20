"""Writes Qwen3.6-35B-A3B saved again with one tensor scaled by 1.0.

Every file of the checkpoint linked, except the first shard, which is loaded,
its first tensor multiplied by 1.0 and saved as a new file (the same values,
another file). Case 3's change of the weights in place.
"""

import os
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

source, target = Path(sys.argv[1]), Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
shard = "model-00001-of-00026.safetensors"
for entry in source.iterdir():
    if entry.name != shard and not (target / entry.name).exists():
        os.symlink(entry, target / entry.name)
tensors = load_file(source / shard)
first = sorted(tensors)[0]
tensors[first] = (tensors[first] * 1.0).contiguous()
save_file(tensors, target / shard, metadata={"format": "pt"})
print(first, tensors[first].dtype, tuple(tensors[first].shape))
