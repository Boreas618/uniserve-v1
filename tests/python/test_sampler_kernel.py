"""The penalty history of a strided step in the sampler's kernels on a GPU.

A step whose rows take several tokens each (a verification of proposals)
samples after every token; each such choice is penalized by its slot's
committed counts and by the proposed tokens on the token's path to its row's
root (``Batch::ids`` along ``Batch::parents``), which its slot counts only
once they stand. The built-in package's two shaping programs compute it: the
Triton ``logits_shape`` program, which a sampled step's draw reads, and the
CUDA ``greedy_sample`` program, which shapes and takes the largest logit in
one pass. Both are held to the shaping computed by torch here, and the
history to the extra tokens a chain's rows count.
"""

from __future__ import annotations

import ctypes
import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The sampler's programs, as the package compiles them.
SAMPLER = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "linear"
    / "sampler"
)

#: The tokens each row of the step holds.
STRIDE = 4

#: A vocabulary that is no whole number of ban words.
VOCABULARY = 37

#: The parameter columns of a row: temperature, top-k, top-p, min-p,
#: repetition, frequency and presence penalties, log-probabilities.
PARAMETERS = [0.7, 0.0, 1.0, 0.0, 1.3, 0.4, 0.2, 0.0]

#: Two requests' rows: a chain whose drafts repeat a token, and a tree with
#: a column that holds no proposal (parent -1) after its root.
IDS = [[5, 6, 7, 6], [9, 3, 0, 3]]
PARENTS = [[-1, 0, 1, 2], [-1, 0, -1, 1]]


@pytest.fixture(scope="module")
def shape() -> ModuleType:
    """The ``logits_shape`` program's module."""
    path = SAMPLER / "logits_shape.py"
    spec = importlib.util.spec_from_file_location("logits_shape", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def history(ids: list[list[int]], parents: list[list[int]]) -> list[list[int]]:
    """Each token's proposed tokens on its path to its row's root."""
    held = []
    for row_ids, row_parents in zip(ids, parents):
        for t in range(len(row_ids)):
            path, at = [], t
            while at > 0 and row_parents[at] >= 0:
                path.append(row_ids[at])
                at = row_parents[at]
            held.append(path)
    return held


def shaped(logits: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """The rows' logits under the penalties of ``counts`` and divided by the
    temperature, each FP32 operation rounded once, in the sampler's order.
    """  # noqa: D205
    temperature, _, _, _, repetition, frequency, presence, _ = PARAMETERS
    repetition = torch.tensor(repetition, dtype=torch.float32)
    repeated = torch.where(logits > 0, logits / repetition, logits * repetition)
    frequency = torch.tensor(frequency, dtype=torch.float32)
    presence = torch.tensor(presence, dtype=torch.float32)
    adjusted = (repeated - frequency * counts) - presence
    penalized = torch.where(counts > 0, adjusted, logits)
    return penalized / torch.tensor(temperature, dtype=torch.float32)


def inputs() -> dict[str, torch.Tensor]:
    """The step's rows: logits, each row's slot (its request's), the slots'
    counts, parameters, adjustments and ban masks, and the history.
    """  # noqa: D205
    generator = torch.Generator().manual_seed(3)
    rows = len(IDS) * STRIDE
    counts = torch.randint(0, 2, (len(IDS), VOCABULARY), generator=generator)
    logits = torch.randn((rows, VOCABULARY), generator=generator)
    # Each row whose path holds a proposal prefers its own token by a little,
    # which its slot has not counted: only its history penalizes it.
    for row, path in enumerate(history(IDS, PARENTS)):
        if path:
            counts[row // STRIDE, path] = 0
            logits[row, path[0]] = logits[row].max() + 0.05
    return {
        "logits": logits,
        "slots": torch.arange(rows, dtype=torch.int32) // STRIDE,
        "counts": counts.to(torch.int32),
        "parameters": torch.tensor([PARAMETERS] * rows, dtype=torch.float32),
        "adjustments": torch.tensor([[0, -1]] * rows, dtype=torch.int32),
        "bans": torch.zeros((1, (VOCABULARY + 31) // 32), dtype=torch.int32),
        "bias": torch.zeros((len(IDS), VOCABULARY), dtype=torch.float32),
        "ids": torch.tensor(IDS, dtype=torch.int32).reshape(-1),
        "parents": torch.tensor(PARENTS, dtype=torch.int32).reshape(-1),
    }


def expected_counts(step: dict[str, torch.Tensor]) -> torch.Tensor:
    """Each row's counts: its slot's and its path's proposed tokens."""
    counts = step["counts"][step["slots"].long()].to(torch.float32)
    for row, path in enumerate(history(IDS, PARENTS)):
        for token in path:
            counts[row, token] += 1
    return counts


def launch_shape(
    shape: ModuleType,
    step: dict[str, torch.Tensor],
    extras: torch.Tensor | None = None,
    stride: int = 0,
) -> torch.Tensor:
    """``logits_shape`` over the step's rows, counting ``extras`` or the
    history of rows of ``stride`` tokens.
    """  # noqa: D205
    device = {name: tensor.cuda() for name, tensor in step.items()}
    rows = device["logits"].shape[0]
    out = torch.empty((rows, VOCABULARY), dtype=torch.float32).cuda()
    extra_tokens = extras.cuda() if extras is not None else device["slots"]
    shape._logits_shape_kernel[(rows, 1, 1)](
        device["logits"],
        device["counts"],
        device["slots"],
        device["parameters"],
        extra_tokens,
        device["ids"],
        device["parents"],
        device["bias"],
        device["adjustments"],
        device["bans"],
        out,
        rows,
        VOCABULARY,
        1,
        BLOCK=64,
        STEP=64,
        EXTRAS=0 if extras is None else extras.shape[1],
        HISTORY=stride,
        DIVIDE=True,
        PDL=False,
    )
    return out.cpu()


def test_a_strided_rows_choice_counts_its_paths_proposals(
    shape: ModuleType,
) -> None:
    step = inputs()
    out = launch_shape(shape, step, stride=STRIDE)

    assert torch.equal(out, shaped(step["logits"], expected_counts(step)))


def test_a_chains_history_is_the_drafts_before_each_token(
    shape: ModuleType,
) -> None:
    # The chain's rows counted as extra tokens, the drafts before each
    # token (none for the root), as the history counts them.
    step = inputs()
    chain = history(IDS[:1], PARENTS[:1])
    extras = torch.tensor(
        [path + [-1] * (STRIDE - 1 - len(path)) for path in chain],
        dtype=torch.int32,
    )
    rows = dict(step)
    for name in ("logits", "slots", "parameters", "adjustments"):
        rows[name] = step[name][:STRIDE]

    assert torch.equal(
        launch_shape(shape, rows, extras=extras),
        launch_shape(shape, rows, stride=STRIDE),
    )


def test_a_step_of_one_token_a_row_counts_its_slots_alone(
    shape: ModuleType,
) -> None:
    step = inputs()
    out = launch_shape(shape, step, stride=0)
    counts = step["counts"][step["slots"].long()].to(torch.float32)

    assert torch.equal(out, shaped(step["logits"], counts))


def greedy(
    step: dict[str, torch.Tensor], stride: int, directory: Path
) -> list[int]:
    """``greedy_sample``'s token of every row, compiled by nvcc from the
    package's source as its build states it (FP32 logits, four warps).
    """  # noqa: D205
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    def checked(result: tuple) -> object:
        error, *values = result
        assert int(error) == 0, error
        return values[0] if values else None

    assert CUDA_HOME is not None, "the CUDA toolkit compiles the program"
    major, minor = torch.cuda.get_device_capability()
    cubin = directory / f"greedy_sample_{stride}.cubin"
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            "-cubin",
            f"-arch=sm_{major}{minor}",
            "-std=c++20",
            "-DEVOSERVE_LOGITS_DTYPE=0",
            "-DEVOSERVE_EXTRAS=0",
            f"-DEVOSERVE_HISTORY={stride}",
            "-DEVOSERVE_WARPS=4",
            str(SAMPLER / "greedy_sample" / "greedy_sample.cu"),
            "-o",
            str(cubin),
        ],
        check=True,
    )

    torch.cuda.init()
    module = checked(driver.cuModuleLoadData(cubin.read_bytes()))
    function = checked(
        driver.cuModuleGetFunction(module, b"evoserve_greedy_sample")
    )
    device = {name: tensor.cuda() for name, tensor in step.items()}
    rows = device["logits"].shape[0]
    out = torch.full((rows,), -1, dtype=torch.int32).cuda()
    pointers = [
        device[name].data_ptr()
        for name in ("logits", "counts", "slots", "parameters", "slots")
    ] + [
        device[name].data_ptr()
        for name in ("ids", "parents", "bias", "adjustments", "bans")
    ]
    arguments = (
        (*pointers, out.data_ptr(), rows, VOCABULARY),
        (*[ctypes.c_void_p] * 11, ctypes.c_int64, ctypes.c_int32),
    )
    stream = torch.cuda.current_stream().cuda_stream
    checked(
        driver.cuLaunchKernel(
            function, rows, 1, 1, 128, 1, 1, 0, stream, arguments, 0
        )
    )
    torch.cuda.synchronize()
    checked(driver.cuModuleUnload(module))
    return out.cpu().tolist()


def test_greedy_sampling_counts_a_strided_rows_history(tmp_path: Path) -> None:
    step = inputs()
    expected = shaped(step["logits"], expected_counts(step)).argmax(dim=1)

    assert greedy(step, STRIDE, tmp_path) == expected.tolist()
    # Without the history the rows choose by their slots' counts alone.
    counts = step["counts"][step["slots"].long()].to(torch.float32)
    alone = shaped(step["logits"], counts).argmax(dim=1)
    assert greedy(step, 0, tmp_path) == alone.tolist()
    assert alone.tolist() != expected.tolist()
