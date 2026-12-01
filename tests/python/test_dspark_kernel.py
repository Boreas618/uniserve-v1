"""A DSpark drafter's kernels on a GPU (``layers::nn::dspark``).

A DSpark drafter drafts one block a row of a step after the row's last
standing token, and a Markov head chains the block's drafts depth by depth:
each depth's base logits plus the bias of the token drafted at the depth
before, ``head · embed[prev]``, rounded to the chain's step type. Its kernels
are the package's own sources (``packages/kernels/builtin-kernels/kernels/
speculative``), each launched as the package's operators launch it:

- the greedy chain (``markov_argmax``): fused on Blackwell for up to 64 rows
  (``markov_argmax_sm100.cu``, a ``cuda.native`` module), and over a
  materialized correction otherwise (``markov_argmax.cu``): each rank's
  largest corrected logit and its token, the lowest among equals, which must
  be the argmax of the corrected logits;
- the corrected logits of one depth (``markov_correct``), in FP32 or rounded
  to BF16 as SGLang's vanilla Markov head adds a BF16 base and a BF16 bias;
- the sampled chain's draw (``markov_sample``): each draft drawn from the
  softmax of its row's corrected logits at the row's temperature by the row's
  uniform, and the distribution written beside it, which the draws must
  follow: Pearson's chi-square test, as the acceptance kernel's tests hold
  its committed tokens to the target's distribution, with their threshold;
- the sampled chain's draw on vocabulary shards (``markov_shard_draw``): each
  rank's best Gumbel-max key over its shard, the ranks' keys reduced as the
  greedy chain's pairs, whose drafts must follow the same softmax and be one
  function of the row's uniform on every split;
- the block each row drafts (``draft_block``) and its cache slots
  (``block_slots``).
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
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

#: The drafter's kernel sources, as the built-in package compiles them.
SOURCES = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "speculative"
)

NONE = 0xFFFFFFFF

#: The Markov head's rank, the one the fused Blackwell step is built for.
RANK = 256

#: The goodness-of-fit threshold of the acceptance kernel's tests: the
#: chi-square statistic as a standard normal deviate.
THRESHOLD = 4.5


def load(path: Path) -> ModuleType:
    """The kernel module of ``path``."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dspark() -> ModuleType:
    """The drafter's Triton programs."""
    return load(SOURCES / "dspark.py")


def u32(values: list[int]) -> torch.Tensor:
    """A U32 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int64).to(torch.uint32).cuda()


def ints(tensor: torch.Tensor) -> list[int]:
    """The values of an integer device tensor."""
    return [int(value) for value in tensor.to(torch.int64).flatten().cpu()]


def chi_square_z(observed: torch.Tensor, expected: torch.Tensor) -> float:
    """The chi-square statistic of ``observed`` against ``expected`` counts.

    Over the cells that expect at least five, as a standard normal deviate by
    the Wilson-Hilferty transformation (the acceptance kernel's tests').
    """
    cells = expected >= 5
    statistic = float((((observed - expected) ** 2) / expected)[cells].sum())
    freedom = int(cells.sum()) - 1
    scaled = (statistic / freedom) ** (1 / 3)
    mean, spread = 1 - 2 / (9 * freedom), math.sqrt(2 / (9 * freedom))
    return (scaled - mean) / spread


class Chain:
    """One rank's operands of a Markov chain: the embedding, the rank's head
    shard of ``columns`` held columns in a shard ``stride`` wide starting at
    token ``first``, base logits of ``depths`` depths a row, and the tokens
    the rows follow.
    """  # noqa: D205

    def __init__(
        self,
        rows: int,
        depths: int,
        vocabulary: int,
        shard: tuple[int, int, int],
        seed: int,
    ) -> None:
        self.first, self.columns, self.stride = shard
        self.rows, self.depths, self.vocabulary = rows, depths, vocabulary
        generator = torch.Generator().manual_seed(seed)
        self.embed = (
            torch.randn(vocabulary, RANK, generator=generator) * 0.25
        ).to(torch.bfloat16)
        head = torch.randn(vocabulary, RANK, generator=generator) * 0.25
        self.head = head[self.first : self.first + self.columns].to(
            torch.bfloat16
        )
        self.base = (
            torch.randn(rows * depths, self.stride, generator=generator) * 4.0
        )
        self.prev = torch.randint(vocabulary, (rows,), generator=generator)

    def device(self) -> dict[str, torch.Tensor]:
        """The operands on the device."""
        return {
            "embed": self.embed.cuda().contiguous(),
            "head": self.head.cuda().contiguous(),
            "base": self.base.cuda().contiguous(),
            "prev": self.prev.to(torch.int64).to(torch.uint32).cuda(),
        }

    def corrected(self, depth: int) -> torch.Tensor:
        """Each row's corrected logits at ``depth`` over the held columns, in
        float64: the base plus the bias, unrounded.
        """  # noqa: D205
        latent = self.embed[self.prev].double()
        bias = latent @ self.head.double().T
        base = self.base[torch.arange(self.rows) * self.depths + depth]
        return base[:, : self.columns].double() + bias

    def assert_argmax(self, best: torch.Tensor, depth: int) -> None:
        """``best``, ``[rows, 2]`` I32 pairs of a value's bits and a global
        token id, is each row's largest corrected logit: its token the
        argmax, the lowest among equals, unless a token within the product's
        FP32 rounding of the largest ties it.
        """  # noqa: D205
        reference = self.corrected(depth)
        best = best.cpu()
        values = best[:, 0].view(torch.float32).double()
        tokens = best[:, 1].to(torch.int64) - self.first
        # 256 FP32 products of BF16 factors summed in some order: the sum's
        # rounding stays within a few hundred ulps of its magnitude.
        tolerance = 1e-4 * (1.0 + reference.abs().amax(dim=1))
        largest, argmax = reference.max(dim=1)
        for row in range(self.rows):
            near = reference[row] >= largest[row] - tolerance[row]
            assert bool(near[tokens[row]]), (row, tokens[row], argmax[row])
            if int(near.sum()) == 1:
                assert int(tokens[row]) == int(argmax[row])
            assert abs(float(values[row]) - float(largest[row])) <= float(
                tolerance[row]
            )


def compiled(
    source: Path, directory: Path, *flags: str, libraries: tuple[str, ...] = ()
) -> Path:
    """``source`` compiled by nvcc with ``flags`` for the device's
    architecture, its ``a`` variant on Blackwell, into ``directory``, linked
    with ``libraries``.
    """  # noqa: D205
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, "the CUDA toolkit compiles the source"
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    out = directory / (
        source.stem + (".so" if "-shared" in flags else ".cubin")
    )
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            f"-arch={arch}",
            "-std=c++20",
            *flags,
            str(source),
            "-o",
            str(out),
            *(f"-l{library}" for library in libraries),
        ],
        check=True,
    )
    return out


def checked(result: tuple) -> object:
    """The values of a driver call, which must succeed."""
    error, *values = result
    assert int(error) == 0, error
    return values[0] if len(values) == 1 else values


class Cubin:
    """The entries of ``markov_argmax.cu``, compiled and loaded."""

    def __init__(self, directory: Path) -> None:
        from cuda.bindings import driver

        cubin = compiled(SOURCES / "markov_argmax.cu", directory, "-cubin")
        torch.zeros(1, device="cuda")
        self.driver = driver
        self.module = checked(driver.cuModuleLoadData(cubin.read_bytes()))

    def launch(
        self, name: str, grid: tuple[int, int], threads: int, arguments: tuple
    ) -> None:
        """Launches entry ``name`` over ``grid`` blocks of ``threads``;
        ``arguments`` pairs each value with its ctypes type.
        """  # noqa: D205
        function = checked(
            self.driver.cuModuleGetFunction(self.module, name.encode())
        )
        values = tuple(value for value, _ in arguments)
        types = tuple(kind for _, kind in arguments)
        stream = torch.cuda.current_stream().cuda_stream
        checked(
            self.driver.cuLaunchKernel(
                function,
                grid[0],
                grid[1],
                1,
                threads,
                1,
                1,
                0,
                stream,
                (values, types),
                0,
            )
        )
        torch.cuda.synchronize()


@pytest.fixture(scope="module")
def cubin(tmp_path_factory: pytest.TempPathFactory) -> Cubin:
    """The greedy step over a materialized correction."""
    return Cubin(tmp_path_factory.mktemp("markov_argmax"))


@pytest.mark.parametrize("parts", [1, 4])
def test_the_greedy_step_over_its_correction_is_the_argmax(
    cubin: Cubin, parts: int
) -> None:
    # A rank holding tokens 3000.. of a padded shard: the step adds the
    # correction to the depth's base logits and keeps each row's largest.
    # Ties are planted: equal sums at two columns, the lower must win.
    chain = Chain(
        rows=5, depths=3, vocabulary=8000, shard=(3000, 2999, 3008), seed=3
    )
    operands = chain.device()
    depth = 1
    correction = (
        operands["embed"][operands["prev"].to(torch.int64)].float()
        @ operands["head"].float().T
    )
    correction = torch.nn.functional.pad(
        correction, (0, chain.stride - chain.columns)
    ).contiguous()
    base = operands["base"]
    rows = torch.arange(chain.rows, device="cuda") * chain.depths + depth
    base[rows[0], 17] = base[rows[0], 1700] = 1e4
    correction[0, 17] = correction[0, 1700] = 0.0
    best = torch.full((chain.rows, 2), -1, dtype=torch.int32, device="cuda")
    common = (
        (base.data_ptr(), ctypes.c_void_p),
        (correction.data_ptr(), ctypes.c_void_p),
    )
    shape = (
        (chain.stride, ctypes.c_int64),
        (chain.columns, ctypes.c_int64),
        (chain.first, ctypes.c_int64),
        (depth, ctypes.c_int64),
        (chain.depths, ctypes.c_int64),
    )
    if parts == 1:
        cubin.launch(
            "evoserve_markov_local_argmax",
            (chain.rows, 1),
            256,
            (*common, (best.data_ptr(), ctypes.c_void_p), *shape),
        )
    else:
        partial = torch.empty(
            (chain.rows, parts, 2), dtype=torch.int32, device="cuda"
        )
        cubin.launch(
            "evoserve_markov_local_argmax_part",
            (chain.rows, parts),
            256,
            (
                *common,
                (partial.data_ptr(), ctypes.c_void_p),
                *shape,
                (parts, ctypes.c_int64),
            ),
        )
        cubin.launch(
            "evoserve_markov_reduce_parts",
            (chain.rows, 1),
            32,
            (
                (partial.data_ptr(), ctypes.c_void_p),
                (best.data_ptr(), ctypes.c_void_p),
                (parts, ctypes.c_int64),
            ),
        )

    # The sums are the kernel's own single FP32 additions: the argmax is
    # exact, the lowest token among equals.
    sums = (base[rows] + correction)[:, : chain.columns]
    expected = sums.argmax(dim=1) + chain.first
    assert ints(best[:, 1]) == ints(expected)
    assert int(best[0, 1]) == chain.first + 17
    assert (
        best[:, 0].view(torch.float32).tolist()
        == sums.max(dim=1).values.tolist()
    )


class Native(ctypes.Structure):
    """``evoserve_dspark_markov_call`` of ``markov_argmax_sm100.cu``."""

    _fields_ = [
        ("markov_embed_ptr", ctypes.c_void_p),
        ("prev_ids_ptr", ctypes.c_void_p),
        ("markov_weight_ptr", ctypes.c_void_p),
        ("local_base_ptr", ctypes.c_void_p),
        ("partial_ptr", ctypes.c_void_p),
        ("out_best_ptr", ctypes.c_void_p),
        ("rows", ctypes.c_int64),
        ("shard_stride", ctypes.c_int64),
        ("valid_cols", ctypes.c_int64),
        ("rank_base", ctypes.c_int64),
        ("step", ctypes.c_int64),
        ("drafts", ctypes.c_int64),
        ("vocab", ctypes.c_int64),
        ("parts", ctypes.c_int64),
        ("error", ctypes.c_char * 512),
    ]


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    """The fused Blackwell step, built as its build module builds it."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("the fused step's tcgen05 tiles run on Blackwell")
    library = compiled(
        SOURCES / "markov_argmax_sm100.cu",
        tmp_path_factory.mktemp("markov_argmax_sm100"),
        "-shared",
        "-Xcompiler",
        "-fPIC",
        libraries=("cuda",),
    )
    loaded = ctypes.CDLL(str(library))
    loaded.evoserve_launch.restype = ctypes.c_int32
    loaded.evoserve_launch.argtypes = [ctypes.POINTER(Native), ctypes.c_void_p]
    return loaded


@pytest.mark.parametrize("rows", [1, 8, 13, 64])
def test_the_fused_greedy_step_is_the_argmax_of_the_corrected_logits(
    native: ctypes.CDLL, rows: int
) -> None:
    # DeepSeek-V4.1's shard at tensor rank 1 of 4: 32320 of 129280 tokens.
    chain = Chain(
        rows=rows,
        depths=3,
        vocabulary=129280,
        shard=(32320, 32320, 32320),
        seed=rows,
    )
    operands = chain.device()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    parts = max(1, min(math.ceil(chain.columns / 128), 2 * sms, 512))
    for depth in range(chain.depths):
        partial = torch.empty(
            (rows, parts, 2), dtype=torch.int32, device="cuda"
        )
        best = torch.full((rows, 2), -1, dtype=torch.int32, device="cuda")
        call = Native(
            operands["embed"].data_ptr(),
            operands["prev"].data_ptr(),
            operands["head"].data_ptr(),
            operands["base"].data_ptr(),
            partial.data_ptr(),
            best.data_ptr(),
            rows,
            chain.stride,
            chain.columns,
            chain.first,
            depth,
            chain.depths,
            chain.vocabulary,
            parts,
        )
        status = native.evoserve_launch(
            ctypes.byref(call), torch.cuda.current_stream().cuda_stream
        )
        torch.cuda.synchronize()
        assert status == 0, call.error
        chain.assert_argmax(best, depth)


@pytest.mark.parametrize("rows", [1, 16, 64])
def test_the_fused_greedy_step_matches_bf16_rounded_step(
    tmp_path_factory: pytest.TempPathFactory,
    dspark: ModuleType,
    rows: int,
) -> None:
    """Fused sm_100a and fallback markov_argmax with EVOSERVE_MARKOV_ROUNDED=1
    match BF16 step rounding (bf16(bf16(base) + bf16(bias))) over Ergo's shard.
    """  # noqa: D205
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("the fused step's tcgen05 tiles run on Blackwell")
    chain = Chain(
        rows=rows,
        depths=8,
        vocabulary=262144,
        shard=(32768, 32768, 32768),
        seed=100 + rows,
    )
    operands = chain.device()
    depth = 3

    # Reference via markov_correct(ROUND=True, PDL=True).
    corrected = torch.empty(
        (rows, chain.stride), dtype=torch.float32, device="cuda"
    )
    dspark.markov_correct[
        (triton_cdiv(chain.stride, 128), triton_cdiv(rows, 16))
    ](
        operands["embed"],
        operands["prev"],
        operands["head"],
        operands["base"],
        corrected,
        rows,
        chain.stride,
        chain.columns,
        depth,
        chain.depths,
        RANK=RANK,
        ROUND=True,
        BLOCK_M=16,
        BLOCK_N=128,
        BLOCK_K=64,
        PDL=True,
        num_warps=4,
    )
    torch.cuda.synchronize()
    expected_vals, expected_idx = corrected[:, : chain.columns].max(dim=1)
    expected_tokens = expected_idx + chain.first

    # 1. Fused Blackwell tcgen05 kernel with -DEVOSERVE_MARKOV_ROUNDED=1.
    lib_path = compiled(
        SOURCES / "markov_argmax_sm100.cu",
        tmp_path_factory.mktemp(f"markov_argmax_sm100_bf16_{rows}"),
        "-DEVOSERVE_MARKOV_ROUNDED=1",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        libraries=("cuda",),
    )
    lib = ctypes.CDLL(str(lib_path))
    lib.evoserve_launch.restype = ctypes.c_int32
    lib.evoserve_launch.argtypes = [ctypes.POINTER(Native), ctypes.c_void_p]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    parts = max(1, min(math.ceil(chain.columns / 128), 2 * sms, 512))
    partial = torch.empty((rows, parts, 2), dtype=torch.int32, device="cuda")
    best = torch.full((rows, 2), -1, dtype=torch.int32, device="cuda")
    call = Native(
        operands["embed"].data_ptr(),
        operands["prev"].data_ptr(),
        operands["head"].data_ptr(),
        operands["base"].data_ptr(),
        partial.data_ptr(),
        best.data_ptr(),
        rows,
        chain.stride,
        chain.columns,
        chain.first,
        depth,
        chain.depths,
        chain.vocabulary,
        parts,
    )
    status = lib.evoserve_launch(
        ctypes.byref(call), torch.cuda.current_stream().cuda_stream
    )
    torch.cuda.synchronize()
    assert status == 0, call.error

    got_vals = best[:, 0].view(torch.float32)
    got_tokens = best[:, 1].to(torch.int64)
    # Every BF16-rounded value is exact modulo FP32 GEMM accumulation order.
    torch.testing.assert_close(got_vals, expected_vals, atol=1e-2, rtol=1e-2)
    assert torch.equal(got_vals, got_vals.to(torch.bfloat16).float()), (
        "output value must be BF16-rounded"
    )
    # Rows without a BF16 tie at the top must pick the exact same token id.
    top2 = corrected[:, : chain.columns].topk(2, dim=1).values
    distinct = (top2[:, 0] - top2[:, 1]) > 1e-2
    assert torch.equal(got_tokens[distinct], expected_tokens[distinct])

    # 2. Fallback cubin with -DEVOSERVE_MARKOV_ROUNDED=1 (check exact match).
    if rows == 16:
        from cuda.bindings import driver

        cubin_path = compiled(
            SOURCES / "markov_argmax.cu",
            tmp_path_factory.mktemp("markov_argmax_bf16"),
            "-DEVOSERVE_MARKOV_ROUNDED=1",
            "-cubin",
        )
        module = checked(driver.cuModuleLoadData(cubin_path.read_bytes()))
        fn = checked(
            driver.cuModuleGetFunction(module, b"evoserve_markov_local_argmax")
        )
        correction = (
            operands["embed"][operands["prev"].to(torch.int64)].float()
            @ operands["head"].float().T
        ).contiguous()
        fb_best = torch.full((rows, 2), -1, dtype=torch.int32, device="cuda")
        args = (
            (operands["base"].data_ptr(), ctypes.c_void_p),
            (correction.data_ptr(), ctypes.c_void_p),
            (fb_best.data_ptr(), ctypes.c_void_p),
            (chain.stride, ctypes.c_int64),
            (chain.columns, ctypes.c_int64),
            (chain.first, ctypes.c_int64),
            (depth, ctypes.c_int64),
            (chain.depths, ctypes.c_int64),
        )
        checked(
            driver.cuLaunchKernel(
                fn,
                rows,
                1,
                1,
                256,
                1,
                1,
                0,
                torch.cuda.current_stream().cuda_stream,
                (tuple(v for v, _ in args), tuple(t for _, t in args)),
                0,
            )
        )
        torch.cuda.synchronize()
        base_rows = operands["base"][
            torch.arange(rows, device="cuda") * chain.depths + depth
        ]
        fb_ref = (
            base_rows.to(torch.bfloat16) + correction.to(torch.bfloat16)
        ).float()
        assert ints(fb_best[:, 1]) == ints(fb_ref.argmax(dim=1) + chain.first)
        assert fb_best[:, 0].view(torch.float32).tolist() == (
            fb_ref.max(dim=1).values.tolist()
        )


@pytest.mark.parametrize("rounded", [False, True])
def test_the_corrected_logits_are_the_base_plus_the_bias_in_the_step_type(
    dspark: ModuleType, rounded: bool
) -> None:
    # A rank of Ergo's tensor split of eight holds 32768 of 262144 tokens;
    # a shard padded past its held columns reads -inf there.
    chain = Chain(
        rows=19,
        depths=8,
        vocabulary=262144,
        shard=(65536, 32700, 32768),
        seed=5,
    )
    operands = chain.device()
    depth = 6
    out = torch.full(
        (chain.rows, chain.stride),
        float("nan"),
        dtype=torch.float32,
        device="cuda",
    )
    dspark.markov_correct[
        (triton_cdiv(chain.stride, 128), triton_cdiv(chain.rows, 16))
    ](
        operands["embed"],
        operands["prev"],
        operands["head"],
        operands["base"],
        out,
        chain.rows,
        chain.stride,
        chain.columns,
        depth,
        chain.depths,
        RANK=RANK,
        ROUND=rounded,
        BLOCK_M=16,
        BLOCK_N=128,
        BLOCK_K=64,
        num_warps=4,
    )
    out = out.cpu()
    assert bool(torch.isneginf(out[:, chain.columns :]).all())
    held = out[:, : chain.columns].double()

    latent = chain.embed[chain.prev].double()
    bias = latent @ chain.head.double().T
    base = chain.base[torch.arange(chain.rows) * chain.depths + depth][
        :, : chain.columns
    ].double()
    if not rounded:
        assert torch.allclose(held, base + bias, rtol=0, atol=1e-4)
        return
    # BF16 steps: the base and the bias each rounded to BF16 and their sum
    # rounded again, SGLang's step logits. The bias's FP32 sum may round to
    # the BF16 value beside the reference's: one ulp of either rounding.
    reference = (
        (base.to(torch.bfloat16).double() + bias.to(torch.bfloat16).double())
        .to(torch.bfloat16)
        .double()
    )
    assert bool((held == held.to(torch.bfloat16).double()).all())
    ulp = 2.0 ** (torch.floor(torch.log2(reference.abs().clamp_min(1e-30))) - 7)
    assert bool(((held - reference).abs() <= 2 * ulp).all())
    assert float((held == reference).double().mean()) > 0.99


def triton_cdiv(a: int, b: int) -> int:
    """``ceil(a / b)``."""
    return -(-a // b)


def sample(
    dspark: ModuleType,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    uniforms: torch.Tensor,
    keeps: bool,
    block: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's draft and written distribution from ``logits``."""
    rows, vocabulary = logits.shape
    distributions = torch.full(
        (rows, vocabulary), float("nan"), dtype=torch.float32, device="cuda"
    )
    tokens = (
        torch.full((rows,), NONE, dtype=torch.int64).to(torch.uint32).cuda()
    )
    dspark.markov_sample[(rows,)](
        logits.cuda().contiguous(),
        temperatures.cuda().contiguous(),
        uniforms.cuda().contiguous(),
        distributions,
        tokens,
        vocabulary,
        vocabulary,
        KEEPS=keeps,
        BLOCK=block,
        num_warps=8,
    )
    return tokens.to(torch.int64).cpu(), distributions.cpu()


#: The draws of one row the goodness-of-fit test counts.
SAMPLES = 1 << 17


@pytest.mark.parametrize("keeps", [True, False])
def test_sampled_drafts_follow_the_distribution_they_were_drawn_from(
    dspark: ModuleType, keeps: bool
) -> None:
    # One row's corrected logits drawn SAMPLES times, each by its own
    # uniform, at the row's temperature, over a vocabulary of several tiles.
    vocabulary, temperature = 3000, 0.7
    generator = torch.Generator().manual_seed(41)
    row = torch.randn(vocabulary, generator=generator) * 3.0
    logits = row.expand(SAMPLES, vocabulary)
    uniforms = torch.rand(SAMPLES, generator=generator)
    tokens, written = sample(
        dspark,
        logits,
        torch.full((SAMPLES,), temperature),
        uniforms,
        keeps,
        block=1024,
    )

    # The distribution is the softmax of the logits at the temperature.
    law = torch.softmax(row.double() / temperature, dim=0)
    if keeps:
        assert torch.allclose(written[0].double(), law, rtol=1e-5, atol=1e-12)
        assert bool((written == written[0]).all())
        law = written[0].double()
    else:
        assert bool(torch.isnan(written).all())

    observed = torch.bincount(tokens, minlength=vocabulary).double()
    assert chi_square_z(observed, law * SAMPLES) < THRESHOLD


def test_each_row_draws_from_its_own_logits_at_its_own_temperature(
    dspark: ModuleType,
) -> None:
    # Rows of two different laws interleaved: a row drawn from the other's
    # logits or temperature would no longer follow its own.
    vocabulary = 300
    generator = torch.Generator().manual_seed(43)
    laws = torch.randn(2, vocabulary, generator=generator) * 2.0
    temperatures = torch.tensor([0.5, 1.6])
    which = torch.arange(SAMPLES) % 2
    tokens, written = sample(
        dspark,
        laws[which],
        temperatures[which],
        torch.rand(SAMPLES, generator=generator),
        True,
        block=128,
    )
    for law in range(2):
        mine = which == law
        q = torch.softmax(laws[law].double() / temperatures[law], dim=0)
        assert torch.allclose(
            written[mine][0].double(), q, rtol=1e-5, atol=1e-12
        )
        observed = torch.bincount(tokens[mine], minlength=vocabulary).double()
        assert chi_square_z(observed, q * int(mine.sum())) < THRESHOLD


def test_a_row_at_temperature_zero_drafts_its_argmax_one_hot(
    dspark: ModuleType,
) -> None:
    # Ties go to the lowest token; a draw does not move an argmax row.
    vocabulary = 5000
    logits = torch.randn(
        3, vocabulary, generator=torch.Generator().manual_seed(47)
    )
    logits[0, 4321] = logits[0, 4999] = 50.0
    logits[1, 7] = 50.0
    tokens, written = sample(
        dspark,
        logits,
        torch.tensor([0.0, 0.0, 0.0]),
        torch.tensor([0.99, 0.0, 0.5]),
        True,
        block=1024,
    )
    assert tokens.tolist() == [4321, 7, int(logits[2].argmax())]
    expected = torch.zeros_like(written)
    expected[torch.arange(3), tokens] = 1.0
    assert torch.equal(written, expected)


def shard_draw(
    dspark: ModuleType,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    uniforms: torch.Tensor,
    parts: int,
    block: int,
) -> torch.Tensor:
    """Each row's draft from ``logits`` split over ``parts`` ranks.

    Each rank's ``markov_shard_draw`` runs over its shard (held columns in a
    shard padded wider, as a vocabulary-parallel head pads its last one), then
    the ranks' best keys are reduced as ``reduce_argmax`` states: the largest
    key, the lowest token among equals.
    """
    rows, vocabulary = logits.shape
    share = triton_cdiv(vocabulary, parts)
    stride = share + 5
    pairs = []
    for rank in range(parts):
        first = rank * share
        columns = max(0, min(share, vocabulary - first))
        shard = torch.full((rows, stride), float("-inf"), dtype=torch.float32)
        shard[:, :columns] = logits[:, first : first + columns]
        best = torch.full((rows, 2), -1, dtype=torch.int32, device="cuda")
        dspark.markov_shard_draw[(rows,)](
            shard.cuda().contiguous(),
            temperatures.cuda().contiguous(),
            uniforms.cuda().contiguous(),
            best,
            stride,
            columns,
            first,
            BLOCK=block,
            num_warps=8,
        )
        pairs.append(best.cpu())
    keys = torch.stack([pair[:, 0].view(torch.float32) for pair in pairs], 1)
    tokens = torch.stack([pair[:, 1].to(torch.int64) for pair in pairs], 1)
    largest = keys.max(dim=1, keepdim=True).values
    return torch.where(keys == largest, tokens, vocabulary).min(dim=1).values


@pytest.mark.parametrize("parts", [1, 4])
def test_a_draw_on_vocabulary_shards_follows_the_softmax_of_the_whole_logits(
    dspark: ModuleType, parts: int
) -> None:
    # One row's corrected logits split over the ranks, drawn SAMPLES times,
    # each by its own uniform: the drafts follow the softmax of the whole
    # logits at the row's temperature, no rank holding them whole.
    vocabulary, temperature = 3000, 0.7
    generator = torch.Generator().manual_seed(53)
    row = torch.randn(vocabulary, generator=generator) * 3.0
    tokens = shard_draw(
        dspark,
        row.expand(SAMPLES, vocabulary),
        torch.full((SAMPLES,), temperature),
        torch.rand(SAMPLES, generator=generator),
        parts,
        block=512,
    )
    law = torch.softmax(row.double() / temperature, dim=0)
    observed = torch.bincount(tokens, minlength=vocabulary).double()
    assert chi_square_z(observed, law * SAMPLES) < THRESHOLD


def test_a_draw_on_vocabulary_shards_is_its_uniform_s_on_every_split(
    dspark: ModuleType,
) -> None:
    # A draft is a function of its row's uniform: the same on one rank and on
    # three, and at temperature zero the largest logit, the lowest token among
    # equals, whatever the uniform.
    vocabulary, rows = 5000, 4096
    generator = torch.Generator().manual_seed(59)
    logits = torch.randn(rows, vocabulary, generator=generator) * 2.0
    logits[0, 4321] = logits[0, 4999] = 50.0
    logits[1, 7] = 50.0
    temperatures = torch.where(torch.arange(rows) < 3, 0.0, 1.3)
    uniforms = torch.rand(rows, generator=generator)
    whole = shard_draw(dspark, logits, temperatures, uniforms, 1, block=1024)
    split = shard_draw(dspark, logits, temperatures, uniforms, 3, block=256)
    assert torch.equal(whole, split)
    assert whole[:3].tolist() == [4321, 7, int(logits[2].argmax())]


def test_a_verification_s_block_follows_its_last_standing_token(
    dspark: ModuleType,
) -> None:
    # Row 0 verifies 70 at position 9 and drafts 71..73, of which 71 and 72
    # stand: its block follows position 11, anchored at the token committed
    # after it. Row 1 holds one token that stands. Row 2 is padding.
    width, draws_held = 4, 4
    tokens = 8
    positions = torch.tensor(
        [9, 10, 11, 12, 30, 0, 0, 0], dtype=torch.int32
    ).cuda()
    offsets = u32([0, 4, 5, 5])
    committed = u32([71, 72, 900, 0, 31, 0, 0, 0])
    commit = u32([1, 1, 1, 0, 1, 0, 0, 0])
    # Every token is a logits row; each row's parameters: row 0 samples at
    # 0.8, row 1 at a temperature below the drafter's least.
    logits = u32(list(range(tokens)))
    parameters = torch.zeros(tokens, 8, dtype=torch.float32)
    parameters[:4, 0] = 0.8
    parameters[4, 0] = 1e-7
    draws = torch.arange((2 + draws_held) * tokens, dtype=torch.float32)
    draws = draws.reshape(2 + draws_held, tokens) / 100.0
    out = block(
        dspark,
        (positions, offsets, logits, committed, commit, u32([NONE] * tokens)),
        (parameters.cuda(), draws.cuda()),
        width,
        draws_held,
    )

    assert ints(out["anchors"]) == [900, 31, 0]
    assert ints(out["ids"]) == [900, 4, 4, 4, 31, 4, 4, 4, 0, 4, 4, 4]
    assert ints(out["positions"]) == [
        12,
        13,
        14,
        15,
        31,
        32,
        33,
        34,
        0,
        1,
        2,
        3,
    ]
    assert ints(out["lengths"]) == [16, 35, 0]
    assert ints(out["offsets"]) == [0, 4, 8, 12]
    assert ints(out["queries"]) == [4, 4, 0]
    assert ints(out["parents"]) == [-1, 0, 1, 2] * 3
    assert out["temperatures"].cpu().tolist() == pytest.approx([0.8, 1e-5, 0.0])
    # Each row's draft draws are its last standing token's: 2 and 4.
    expected = torch.stack(
        [draws[2:, 2], draws[2:, 4], torch.zeros(width)], dim=1
    )
    assert torch.equal(out["uniforms"].cpu(), expected)


def test_a_prompt_s_block_follows_its_chunk(dspark: ModuleType) -> None:
    # Row 0's chunk ends its prompt: its anchor is the token the step chose
    # at its logits row. Row 1's chunk is followed by prompt token 77, which
    # anchors it. Row 0 takes its largest logit (top-k width one); a step that
    # lends no parameters takes every row's.
    tokens = 5
    positions = torch.tensor([0, 1, 2, 40, 41], dtype=torch.int32).cuda()
    offsets = u32([0, 3, 5])
    logits = u32([2, 4])
    chosen = u32([555, 666])
    following = u32([NONE, NONE, NONE, 41, 77])
    parameters = torch.tensor([[0.9, 1.0], [0.9, 0.0]], dtype=torch.float32)
    draws = torch.zeros(2, tokens, dtype=torch.float32)
    out = block(
        dspark,
        (positions, offsets, logits, chosen, None, following),
        (parameters.cuda(), draws.cuda()),
        2,
        0,
    )
    assert ints(out["anchors"]) == [555, 77]
    assert ints(out["positions"]) == [3, 4, 42, 43]
    assert ints(out["lengths"]) == [5, 44]
    assert out["temperatures"].cpu().tolist() == pytest.approx([0.0, 0.9])

    unlent = block(
        dspark,
        (positions, offsets, logits, chosen, None, following),
        (torch.zeros(2, 0, dtype=torch.float32).cuda(), draws.cuda()),
        2,
        0,
    )
    assert unlent["temperatures"].cpu().tolist() == [0.0, 0.0]


def block(
    dspark: ModuleType,
    step: tuple,
    lent: tuple[torch.Tensor, torch.Tensor],
    width: int,
    draws_held: int,
) -> dict[str, torch.Tensor]:
    """One ``draft_block`` launch over ``step`` (positions, offsets, logits
    rows, chosen tokens, commit flags or ``None`` for a forward, following
    tokens) and ``lent`` (parameters, draws), its outputs by name.
    """  # noqa: D205
    positions, offsets, logits, chosen, commit, following = step
    parameters, draws = lent
    rows = offsets.shape[0] - 1
    tokens = positions.shape[0]
    out = {
        "anchors": u32([7] * rows),
        "ids": u32([7] * (rows * width)),
        "positions": torch.full((rows * width,), 7, dtype=torch.int32).cuda(),
        "lengths": u32([7] * rows),
        "offsets": u32([7] * (rows + 1)),
        "queries": u32([7] * rows),
        "temperatures": torch.full((rows,), 7.0).cuda(),
        "uniforms": torch.zeros(max(draws_held, 1), rows).cuda(),
        "parents": torch.full((rows * width,), 7, dtype=torch.int32).cuda(),
    }
    columns = parameters.shape[1]
    dspark.draft_block[(rows,)](
        positions,
        offsets,
        logits,
        chosen,
        positions if commit is None else commit,
        following,
        parameters if columns else positions,
        draws,
        *out.values(),
        rows,
        tokens,
        logits.shape[0],
        columns,
        4,
        262144,
        width,
        WIDTH=triton_next_power_of_two(width),
        DRAWS=draws_held,
        VERIFY=commit is not None,
        SCAN=4,
        num_warps=1,
    )
    return out


def triton_next_power_of_two(value: int) -> int:
    """The least power of two at least ``value``."""
    return 1 << max(value - 1, 0).bit_length()


def test_a_block_takes_the_slots_its_layer_s_table_gives_its_positions(
    dspark: ModuleType,
) -> None:
    # Pages of 4 positions. Row 0's block at positions 6..8 lies in its
    # pages 1 (index 9) and 2 (index 3, not writable); row 1's at 0..2 in
    # its page 0, which names no page; row 2 holds no queries.
    page, width = 4, 3
    tables = u32([5, 9, 3, NONE, NONE, 2, 2, 2, 1, 1, 1, 1]).reshape(3, 4)
    writable = u32([1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]).reshape(3, 4)
    positions = torch.tensor(
        [6, 7, 8, 0, 1, 2, 0, 1, 2], dtype=torch.int32
    ).cuda()
    queries = u32([3, 3, 0])
    slots = u32([7] * 9)
    dspark.block_slots[(3,)](
        tables,
        writable,
        positions,
        queries,
        slots,
        4,
        page,
        width,
        WIDTH=4,
        num_warps=1,
    )
    assert ints(slots) == [
        9 * 4 + 2,
        9 * 4 + 3,
        NONE,
        NONE,
        NONE,
        NONE,
        NONE,
        NONE,
        NONE,
    ]
