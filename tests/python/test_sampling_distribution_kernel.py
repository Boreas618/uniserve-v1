"""The distribution the sampler draws each row's token from, on a GPU.

The ``distribution`` operator overwrites a step's logits with the distribution
the ``sample`` operator draws each row's token from
(``packages/kernels/builtin-kernels/src/sampling.rs``). Both read one kept set
of a row's shaped logits, which ``sampling_from_logits.cu`` selects: in the
row's descending order, equal logits in ascending token id, the top-k width
keeps the first ``top_k`` positions, the nucleus keeps a position while the
mass before it is at most ``top_p`` of the top-k set's mass, and min-p keeps
the logits of at least ``max + ln(min_p)``. The row keeps the shortest of the
three prefixes, and each kept token's probability is its mass
``exp(x - max)`` over the kept total; every other token's is zero.

The cases hold the distribution entry to a reference computed here from that
specification, over kept sets the kernel selects among candidates it lists in
shared memory (at most 2048) and over the whole row (more), with ties cut at
the boundary; and they hold the draw entry to the distribution: every drawn
token has positive probability, and many draws of one row follow it
(Pearson's chi-square test). A row the draw reports unusable has an all-zero
distribution, and a greedy choice's distribution is one-hot at it.
"""

from __future__ import annotations

import ctypes
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The sampler's draw and distribution source, as the package compiles it.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "linear"
    / "sampler"
    / "sampling_from_logits"
    / "sampling_from_logits.cu"
)

#: The warps of a block, as the package launches its entries
#: (``SAMPLING_WARPS``).
WARPS = 32

#: The parameter columns of a row and the filters' offsets
#: (``evoserve::sampling::parameters``).
COLUMNS = 8
TOP_K = 1
TOP_P = 2
MIN_P = 3

#: A vocabulary of a common language model's size.
VOCABULARY = 32000

#: The draws of one row the goodness-of-fit test counts.
DRAWS = 40000

#: The goodness-of-fit test's significance level.
SIGNIFICANCE = 1e-3

#: The relative error of a probability: a mass is ``exp`` of an FP32
#: difference, which rounds by at most half an ulp of a difference below 32
#: (2e-6 relative after ``exp``), and FP32 ``expf`` and the final rounding add
#: a few ulps of 6e-8.
RELATIVE = 5e-6

#: The absolute error of a probability: a mass is an integer in units of
#: 2^-40 of the largest logit's, so a probability is rounded by at most one
#: unit over the kept total, itself at least one largest mass.
ABSOLUTE = 2.0**-40

ENTRIES = (
    "evoserve_sampling_from_logits",
    "evoserve_sampling_distribution",
    "evoserve_sampling_one_hot",
)


def checked(result: tuple) -> object:
    """The values of a driver call, which must succeed."""
    error, *values = result
    assert int(error) == 0, error
    return values[0] if values else None


class Sampler:
    """The entries of the sampler's cubin, compiled by nvcc from the package's
    source as its build module states it, launched one block per row.
    """  # noqa: D205

    def __init__(self, directory: Path) -> None:
        from cuda.bindings import driver
        from torch.utils.cpp_extension import CUDA_HOME

        assert CUDA_HOME is not None, "the CUDA toolkit compiles the source"
        major, minor = torch.cuda.get_device_capability()
        cubin = directory / "sampling_from_logits.cubin"
        subprocess.run(
            [
                str(Path(CUDA_HOME) / "bin" / "nvcc"),
                "-cubin",
                f"-arch=sm_{major}{minor}",
                "-std=c++20",
                f"-DEVOSERVE_WARPS={WARPS}",
                str(SOURCE),
                "-o",
                str(cubin),
            ],
            check=True,
        )
        # The module loads into the context torch makes current on its first
        # allocation.
        torch.zeros(1, device="cuda")
        self.driver = driver
        self.module = checked(driver.cuModuleLoadData(cubin.read_bytes()))
        self.functions = {
            name: checked(
                driver.cuModuleGetFunction(self.module, name.encode())
            )
            for name in ENTRIES
        }

    def launch(self, name: str, rows: int, arguments: tuple) -> None:
        """Launches entry ``name`` over ``rows`` blocks; ``arguments`` pairs
        each value with its ctypes type, in the entry's parameter order.
        """  # noqa: D205
        values = tuple(value for value, _ in arguments)
        types = tuple(kind for _, kind in arguments)
        stream = torch.cuda.current_stream().cuda_stream
        checked(
            self.driver.cuLaunchKernel(
                self.functions[name],
                rows,
                1,
                1,
                WARPS * 32,
                1,
                1,
                0,
                stream,
                (values, types),
                0,
            )
        )
        torch.cuda.synchronize()

    def distribution(
        self, logits: torch.Tensor, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's distribution and validity: ``logits`` are
        ``[rows, vocabulary]`` FP32 and ``parameters`` ``[rows, COLUMNS]``.
        The output starts as NaN, so an element the entry leaves unwritten
        shows.
        """  # noqa: D205
        logits = logits.cuda().contiguous()
        parameters = parameters.cuda().contiguous()
        rows, vocabulary = logits.shape
        out = torch.full_like(logits, float("nan"))
        valid = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        self.launch(
            "evoserve_sampling_distribution",
            rows,
            (
                (logits.data_ptr(), ctypes.c_void_p),
                (logits.stride(0), ctypes.c_int64),
                (rows, ctypes.c_int32),
                (vocabulary, ctypes.c_int32),
                (parameters.data_ptr(), ctypes.c_void_p),
                (out.data_ptr(), ctypes.c_void_p),
                (out.stride(0), ctypes.c_int64),
                (valid.data_ptr(), ctypes.c_void_p),
            ),
        )
        return out.cpu(), valid.cpu()

    def draw(
        self, row: torch.Tensor, parameters: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``count`` tokens drawn from the one row ``row`` (``[vocabulary]``
        FP32) under ``parameters`` (``[COLUMNS]``), each by its own uniform
        draw: ``count`` rows of row stride zero.
        """  # noqa: D205
        row = row.cuda().contiguous()
        repeated = parameters.cuda().expand(count, COLUMNS).contiguous()
        generator = torch.Generator(device="cuda").manual_seed(11)
        draws = torch.rand(count, generator=generator, device="cuda")
        tokens = torch.full((count,), -1, dtype=torch.int32, device="cuda")
        valid = torch.full((count,), -1, dtype=torch.int32, device="cuda")
        self.launch(
            "evoserve_sampling_from_logits",
            count,
            (
                (row.data_ptr(), ctypes.c_void_p),
                (0, ctypes.c_int64),
                (count, ctypes.c_int32),
                (row.shape[0], ctypes.c_int32),
                (repeated.data_ptr(), ctypes.c_void_p),
                (draws.data_ptr(), ctypes.c_void_p),
                (tokens.data_ptr(), ctypes.c_void_p),
                (valid.data_ptr(), ctypes.c_void_p),
            ),
        )
        return tokens.cpu(), valid.cpu()

    def one_hot(self, tokens: list[int], vocabulary: int) -> torch.Tensor:
        """The distributions of the greedy choices ``tokens``."""
        chosen = torch.tensor(tokens, dtype=torch.int64)
        chosen = chosen.to(torch.int32).cuda()
        rows = len(tokens)
        out = torch.full(
            (rows, vocabulary), float("nan"), dtype=torch.float32
        ).cuda()
        self.launch(
            "evoserve_sampling_one_hot",
            rows,
            (
                (chosen.data_ptr(), ctypes.c_void_p),
                (rows, ctypes.c_int32),
                (vocabulary, ctypes.c_int32),
                (out.data_ptr(), ctypes.c_void_p),
                (out.stride(0), ctypes.c_int64),
            ),
        )
        return out.cpu()

    def close(self) -> None:
        """Unloads the module."""
        checked(self.driver.cuModuleUnload(self.module))


@pytest.fixture(scope="module")
def sampler(tmp_path_factory: pytest.TempPathFactory):
    """The sampler's entries, compiled once for the module."""
    compiled = Sampler(tmp_path_factory.mktemp("sampler"))
    yield compiled
    compiled.close()


def parameters(top_k: float, top_p: float, min_p: float) -> torch.Tensor:
    """One row's parameters: the filters, a neutral temperature and no
    penalties, as the shaping before the draw leaves them.
    """  # noqa: D205
    row = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    row[TOP_K], row[TOP_P], row[MIN_P] = top_k, top_p, min_p
    return torch.tensor(row, dtype=torch.float32)


def reference(
    logits: torch.Tensor, top_k: float, top_p: float, min_p: float
) -> torch.Tensor | None:
    """The row's distribution by the specification, in FP64: ``None`` for a
    row that keeps nothing usable (a largest logit that is +inf or NaN, no
    finite logit, or a min-p threshold above the largest logit).
    """  # noqa: D205
    values = logits.to(torch.float64)
    maximum = values.max()
    if not torch.isfinite(maximum):
        return None
    if min_p > 0.0:
        # The threshold as an FP32 sum, as the logits it compares are FP32.
        threshold = float(
            logits.max() + torch.log(torch.tensor(min_p, dtype=torch.float32))
        )
        if threshold > float(maximum):
            return None

    # The row's descending order, equal logits in ascending token id.
    order = torch.sort(-values, stable=True).indices
    ordered = values[order]
    masses = torch.exp(ordered - maximum)

    vocabulary = values.shape[0]
    limit = min(math.floor(top_k), vocabulary) if top_k > 0.0 else vocabulary
    kept = limit
    if top_p < 1.0:
        before = torch.cumsum(masses[:limit], 0) - masses[:limit]
        share = top_p * masses[:limit].sum()
        kept = min(kept, int((before <= share).sum()))
    if min_p > 0.0:
        kept = min(kept, int((ordered >= threshold).sum()))

    probabilities = torch.zeros(vocabulary, dtype=torch.float64)
    probabilities[order[:kept]] = masses[:kept] / masses[:kept].sum()
    return probabilities


def logits_of(scale: float, seed: int) -> torch.Tensor:
    """A row of normal logits of standard deviation ``scale`` on a grid of
    eighths: every value is held by many tokens, so every boundary cuts a
    tie.
    """  # noqa: D205
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(VOCABULARY, generator=generator) * scale
    return (torch.round(values * 8.0) / 8.0).to(torch.float32)


@dataclass(frozen=True)
class Case:
    """One row's logits and filters."""

    scale: float
    top_k: float
    top_p: float
    min_p: float
    seed: int

    def logits(self) -> torch.Tensor:
        return logits_of(self.scale, self.seed)

    def parameters(self) -> torch.Tensor:
        return parameters(self.top_k, self.top_p, self.min_p)

    def reference(self) -> torch.Tensor:
        expected = reference(self.logits(), self.top_k, self.top_p, self.min_p)
        assert expected is not None
        return expected


#: Kept sets of at most 2048 candidates, which the kernel lists in shared
#: memory, and larger ones, which it selects over the row.
CASES = {
    "top-k within the list": Case(2.0, 50.0, 1.0, 0.0, 1),
    "top-k, nucleus and min-p within the list": Case(2.0, 200.0, 0.8, 0.05, 2),
    "nucleus within the list": Case(4.0, 0.0, 0.9, 0.0, 3),
    "top-k beyond the list": Case(2.0, 5000.0, 1.0, 0.0, 4),
    "top-k and nucleus beyond the list": Case(0.5, 6000.0, 0.7, 0.0, 5),
    "nucleus beyond the list": Case(0.5, 0.0, 0.95, 0.0, 6),
    "min-p over the row": Case(1.0, 0.0, 1.0, 0.1, 7),
    "the whole row": Case(1.0, 0.0, 1.0, 0.0, 8),
    "a greedy row": Case(2.0, 1.0, 1.0, 0.0, 9),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_the_distribution_is_the_softmax_over_the_kept_set(
    sampler: Sampler, case: Case
) -> None:
    expected = case.reference()
    out, valid = sampler.distribution(
        case.logits()[None], case.parameters()[None]
    )
    probabilities = out[0].to(torch.float64)

    assert valid.tolist() == [1]
    assert not torch.isnan(probabilities).any()
    # The kept set: a token the specification drops has probability zero,
    # and every kept token of more than a unit's probability is positive.
    assert torch.all(probabilities[expected == 0.0] == 0.0)
    assert torch.all(probabilities[expected > ABSOLUTE] > 0.0)
    assert torch.allclose(probabilities, expected, rtol=RELATIVE, atol=ABSOLUTE)


def test_a_tie_at_the_boundary_keeps_the_lowest_ids(sampler: Sampler) -> None:
    # Five tokens share the largest logit; a width of three keeps the three
    # lowest ids among them, in equal parts, wherever the ids lie.
    logits = logits_of(1.0, 10)
    tied = [31999, 7, 20000, 4096, 15]
    logits[tied] = float(logits.max()) + 1.0
    out, valid = sampler.distribution(
        logits[None], parameters(3.0, 1.0, 0.0)[None]
    )

    kept = out[0].nonzero().flatten().tolist()
    assert valid.tolist() == [1]
    assert kept == [7, 15, 4096]
    assert torch.allclose(out[0, kept], torch.full((3,), 1.0 / 3.0))


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_draws_follow_the_distribution(sampler: Sampler, case: Case) -> None:
    logits = case.logits()
    out, _ = sampler.distribution(logits[None], case.parameters()[None])
    probabilities = out[0].to(torch.float64)
    tokens, valid = sampler.draw(logits, case.parameters(), DRAWS)

    assert torch.all(valid == 1)
    # Every draw lands on a token the distribution gives positive mass.
    assert torch.all(probabilities[tokens.long()] > 0.0)

    counts = torch.bincount(tokens.long(), minlength=VOCABULARY)
    assert goodness_of_fit(counts, probabilities, DRAWS) > SIGNIFICANCE


def goodness_of_fit(
    counts: torch.Tensor, probabilities: torch.Tensor, draws: int
) -> float:
    """The p-value of Pearson's chi-square test of ``counts`` against
    ``draws`` draws from ``probabilities``: tokens expected fewer than five
    times are pooled into one bin, itself pooled into the least expected
    other bin while it too is expected fewer than five times.
    """  # noqa: D205
    expected = probabilities * draws
    large = expected >= 5.0
    observed_bins = counts[large].to(torch.float64)
    expected_bins = expected[large].clone()
    pooled_expected = expected[~large].sum()
    pooled_observed = counts[~large].sum().to(torch.float64)
    if pooled_expected >= 5.0:
        observed_bins = torch.cat([observed_bins, pooled_observed[None]])
        expected_bins = torch.cat([expected_bins, pooled_expected[None]])
    elif pooled_expected > 0.0:
        least = int(expected_bins.argmin())
        observed_bins[least] += pooled_observed
        expected_bins[least] += pooled_expected
    freedom = observed_bins.shape[0] - 1
    if freedom == 0:
        return 1.0
    statistic = ((observed_bins - expected_bins) ** 2 / expected_bins).sum()
    return float(
        torch.special.gammaincc(
            torch.tensor(freedom / 2.0, dtype=torch.float64), statistic / 2.0
        )
    )


def test_an_unusable_row_has_no_distribution(sampler: Sampler) -> None:
    # A row whose largest logit is +inf, a row of no finite logit, and a row
    # whose min-p threshold lies above its largest logit; then a usable row.
    positive = logits_of(1.0, 12)
    positive[123] = float("inf")
    nothing = torch.full((VOCABULARY,), float("-inf"))
    usable = logits_of(1.0, 13)
    logits = torch.stack([positive, nothing, usable, usable])
    rows = torch.stack(
        [
            parameters(0.0, 1.0, 0.0),
            parameters(0.0, 1.0, 0.0),
            parameters(0.0, 1.0, 2.0),
            parameters(0.0, 1.0, 0.0),
        ]
    )
    out, valid = sampler.distribution(logits, rows)

    assert valid.tolist() == [0, 0, 0, 1]
    assert torch.all(out[:3] == 0.0)
    # The draw reports the same rows unusable, with token 0.
    for row in range(3):
        tokens, drawn = sampler.draw(logits[row], rows[row], 1)
        assert (tokens.tolist(), drawn.tolist()) == ([0], [0])


def test_a_greedy_choice_has_a_one_hot_distribution(sampler: Sampler) -> None:
    # The last choice is the vocabulary itself: a row of no numeric logit,
    # which the greedy pass chooses no token for.
    vocabulary = 1000
    out = sampler.one_hot([5, 0, vocabulary - 1, vocabulary], vocabulary)

    expected = torch.zeros((4, vocabulary))
    expected[0, 5] = 1.0
    expected[1, 0] = 1.0
    expected[2, vocabulary - 1] = 1.0
    assert torch.equal(out, expected)
