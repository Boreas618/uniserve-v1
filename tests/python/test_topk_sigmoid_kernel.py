"""The ``topk_sigmoid`` router's CUDA kernel on a GPU.

The operator (``layers::ops::TopkSigmoid``) chooses each token's experts by
sigmoid scores plus a selection bias and weights them by the scores alone:

```text
p       = sigmoid(scores)
chosen  = top-k of p + bias        descending, ties by ascending expert
weights = p[chosen] / (sum p[chosen] + 1e-20) · scale      (renormalized)
weights = f32(bf16(weights))       when rounded
ids     = slots[chosen]
```

and adds each live token's chosen experts into the block's expert load. The
kernel is built as its package's build module states it (the module's
``hlse_compile.cuda`` calls are recorded and compiled here by nvcc) and
launched with the warps the package's launch (``src/moe.rs``) chooses. The
references are evaluated in FP64; the selections are compared exactly, over
scores whose selection keys are either far apart or exactly equal, and the
weights within the kernel's FP32 arithmetic.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest
from hlse_testing.devices import check_cuda as _checked

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 10,
        reason="requires a Blackwell CUDA device",
    ),
]

#: The built-in kernel package's MoE sources and build modules.
KERNELS = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "moe"
)
INCLUDE = (
    Path(__file__).resolve().parents[2]
    / "backends"
    / "builder"
    / "python"
    / "kernels"
    / "src"
    / "hlse_kernels"
    / "include"
)

#: The ctypes of a build signature's argument types.
CTYPES = {"i64": ctypes.c_int64, "i32": ctypes.c_int32, "fp32": ctypes.c_float}

#: The storage kinds of the scores, as the launch passes them.
SCORE_KINDS = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
SCORE_POINTERS = {
    torch.float32: "*fp32",
    torch.bfloat16: "*bf16",
    torch.float16: "*fp16",
}

#: Ergo's routed block: 256 experts, top 8, weights scaled by 2√2.
EXPERTS, TOP, SCALE = 256, 8, 2.0 * math.sqrt(2.0)

#: The relative error of the kernel's FP32 weights: the exponential's two
#: ulps, the sigmoid's sum and quotient, the eight-term sum, the
#: renormalizing quotient and the scale's product stay within sixteen ulps.
WEIGHT_ERROR = 16 * 2.0**-23


class Program:
    """``topk_sigmoid_build.py``'s kernel for one set of fields, compiled."""

    def __init__(self, fields: dict, directory: Path) -> None:
        from cuda.bindings import driver
        from torch.utils.cpp_extension import CUDA_HOME

        recorded: dict = {}

        class Unit:
            def __init__(self, source, standard, definitions=None) -> None:
                self.source, self.standard = source, standard
                self.definitions = definitions or {}

        class Kernel:
            # The build states programmatic dependent launch; a launch here
            # has no predecessor to overlap, so an ordinary launch serves.
            def __init__(self, name, warps, signature, **options) -> None:
                self.name, self.warps, self.signature = name, warps, signature

        def cubin(request, unit, kernel, predecessors=()) -> None:
            recorded["unit"], recorded["kernel"] = unit, kernel

        package = types.ModuleType("hlse_compile")
        package.cuda = types.SimpleNamespace(
            Unit=Unit, Kernel=Kernel, cubin=cubin
        )
        request = types.SimpleNamespace(
            fields=fields, field=lambda name: fields[name], package=KERNELS
        )
        saved = sys.modules.get("hlse_compile")
        sys.modules["hlse_compile"] = package
        try:
            path = KERNELS / "topk_sigmoid_build.py"
            spec = importlib.util.spec_from_file_location(
                "topk_sigmoid_build", path
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.compile(request)
        finally:
            if saved is None:
                del sys.modules["hlse_compile"]
            else:
                sys.modules["hlse_compile"] = saved

        unit, kernel = recorded["unit"], recorded["kernel"]
        major, minor = torch.cuda.get_device_capability()
        output = (
            directory
            / f"topk_sigmoid_{fields['warps']}_{fields['scores'][1:]}.cubin"
        )
        subprocess.run(
            [
                str(Path(CUDA_HOME) / "bin" / "nvcc"),
                "-cubin",
                f"-arch=sm_{major}{minor}a",
                f"-std={unit.standard}",
                f"-I{INCLUDE}",
                *[f"-D{k}={int(v)}" for k, v in unit.definitions.items()],
                str(unit.source),
                "-o",
                str(output),
            ],
            check=True,
        )
        torch.zeros(1, device="cuda")
        self.module = _checked(driver.cuModuleLoadData(output.read_bytes()))
        self.function = _checked(
            driver.cuModuleGetFunction(self.module, kernel.name.encode())
        )
        self.kernel = kernel

    def __call__(self, grid: int, **arguments) -> None:
        """Launches ``grid`` blocks, the arguments by the signature's names."""
        from cuda.bindings import driver

        signature = self.kernel.signature
        assert set(arguments) == set(signature), set(arguments) ^ set(signature)
        values, kinds = [], []
        for name, kind in signature.items():
            value = arguments[name]
            if kind.startswith("*"):
                values.append(0 if value is None else value.data_ptr())
                kinds.append(ctypes.c_void_p)
            else:
                values.append(value)
                kinds.append(CTYPES[kind])
        stream = torch.cuda.current_stream().cuda_stream
        _checked(
            driver.cuLaunchKernel(
                self.function, grid, 1, 1, 32 * self.kernel.warps, 1, 1,
                0, stream, (tuple(values), tuple(kinds)), 0,
            )
        )  # fmt: skip
        torch.cuda.synchronize()


@pytest.fixture(scope="module")
def router(tmp_path_factory):
    """``topk_sigmoid`` as ``src/moe.rs`` launches it, its outputs returned."""
    directory = tmp_path_factory.mktemp("topk_sigmoid")
    built: dict = {}

    def route(
        scores, bias, renormalize, rounded, slots=None, live=None, load=None
    ):
        tokens, experts = scores.shape
        # One warp a token, four tokens a block past 128 tokens.
        warps = 1 if tokens <= 128 else 4
        fields = {
            "experts": experts,
            "top": TOP,
            "warps": warps,
            "scores": SCORE_POINTERS[scores.dtype],
        }
        key = tuple(sorted(fields.items()))
        if key not in built:
            built[key] = Program(fields, directory)
        ids = torch.full((tokens, TOP), -7, dtype=torch.int32, device="cuda")
        weights = torch.full((tokens, TOP), math.nan, device="cuda")
        built[key](
            -(-tokens // warps),
            scores=scores,
            score_kind=SCORE_KINDS[scores.dtype],
            row_stride=scores.stride(0),
            rows=tokens,
            experts=experts,
            top=TOP,
            renormalize=int(renormalize),
            scale=SCALE,
            rounded=int(rounded),
            bias=bias,
            ids=ids,
            weights=weights,
            map=slots,
            live=live,
            load=load,
        )
        return ids, weights

    return route


def reference(scores, bias, renormalize, rounded):
    """The operator's choice in FP64: each token's experts in the kernel's
    order (descending key, equal keys by ascending expert), and their
    weights before and after the rounding the operator states.
    """  # noqa: D205
    p = torch.sigmoid(scores.double())
    keys = p + bias.double()
    # A stable descending sort keeps equal keys in ascending expert order.
    chosen = torch.sort(keys, dim=1, descending=True, stable=True).indices[
        :, :TOP
    ]
    picked = p.gather(1, chosen)
    weights = picked
    if renormalize:
        weights = picked / (picked.sum(dim=1, keepdim=True) + 1e-20)
    weights = weights * SCALE
    rounded_weights = (
        weights.float().to(torch.bfloat16).double() if rounded else weights
    )
    return chosen, keys, weights, rounded_weights


def separated(tokens: int, generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores and a bias whose selection keys are far apart.

    Each token's scores are a permutation of the grid ``j / 32 - 4``, exact in
    BF16 and FP16, so its probabilities are at least 5e-4 apart, and each
    expert's bias is 0, 1 or 2, which orders the keys by bias first and moves
    experts of small probability into the top eight. The keys that decide
    each choice (each token's nine largest) are therefore at least 1e-5
    apart, far above the kernel's FP32 error, so the choice is the FP64
    reference's.
    """
    grid = torch.arange(EXPERTS, device="cuda", dtype=torch.float32) / 32 - 4
    order = torch.rand(
        tokens, EXPERTS, device="cuda", generator=generator
    ).argsort(dim=1)
    scores = grid[order]
    bias = torch.randint(
        0, 3, (EXPERTS,), device="cuda", generator=generator
    ).float()

    keys = torch.sigmoid(scores.double()) + bias.double()
    deciding = torch.sort(keys, dim=1, descending=True).values[:, : TOP + 1]
    assert (deciding[:, :-1] - deciding[:, 1:]).min().item() >= 1e-5
    return scores, bias


def assert_weights(weights, expected, rounded):
    """The kernel's weights within its FP32 arithmetic of the FP64 ones, and
    within one BF16 rounding of them when rounded (a BF16 value).
    """  # noqa: D205
    expected = expected.double()
    bound = WEIGHT_ERROR * expected.abs()
    if rounded:
        # The kernel rounds its FP32 weight once: half a BF16 ulp of it.
        bound = bound + expected.abs() * 2.0**-8
        assert torch.equal(weights, weights.to(torch.bfloat16).float())
    error = (weights.double() - expected).abs()
    assert (error <= bound).all(), (error - bound).max().item()


@pytest.mark.parametrize("tokens", [5, 300])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_router_chooses_by_the_biased_keys_and_weights_by_the_scores(
    router, tokens, dtype
):
    generator = torch.Generator(device="cuda").manual_seed(11)
    scores, bias = separated(tokens, generator)
    # The scores as a strided view of a wider projection, in their dtype;
    # the references read the same rounded values.
    wide = torch.zeros(tokens, EXPERTS + 64, dtype=dtype, device="cuda")
    wide[:, :EXPERTS] = scores.to(dtype)
    view = wide[:, :EXPERTS]

    ids, weights = router(view, bias, renormalize=True, rounded=True)
    chosen, _, exact, _ = reference(view.float(), bias, True, True)

    # The bias moved some experts of small probability into the choice: the
    # choice is the keys', not the probabilities'.
    by_probability = torch.sort(view.double(), dim=1, descending=True).indices[
        :, :TOP
    ]
    assert not torch.equal(
        chosen.sort(dim=1).values, by_probability.sort(dim=1).values
    )
    assert torch.equal(ids.long(), chosen)
    assert_weights(weights, exact, rounded=True)


def test_without_renormalization_the_weights_are_the_scaled_scores(router):
    generator = torch.Generator(device="cuda").manual_seed(12)
    scores, bias = separated(40, generator)

    ids, weights = router(scores, bias, renormalize=False, rounded=False)
    chosen, _, exact, _ = reference(scores, bias, False, False)

    assert torch.equal(ids.long(), chosen)
    assert_weights(weights, exact, rounded=False)
    expected = torch.sigmoid(scores.double()).gather(1, chosen) * SCALE
    assert_weights(weights, expected, rounded=False)


def test_equal_keys_are_chosen_in_ascending_expert_order(router):
    tokens = 6
    # Every expert of a token scores alike in groups of three, so each pick
    # breaks a tie among equal keys; the zero bias leaves them equal.
    groups = torch.arange(EXPERTS, device="cuda") // 3
    scores = (groups.float()[None, :] * 0.01).repeat(tokens, 1)
    scores = scores[:, torch.randperm(EXPERTS, device="cuda")]
    scores[1] = 0.0
    bias = torch.zeros(EXPERTS, device="cuda")

    ids, weights = router(scores, bias, renormalize=True, rounded=False)
    chosen, _, exact, _ = reference(scores, bias, True, False)

    assert torch.equal(ids.long(), chosen)
    # A token of equal scores takes the eight lowest experts, equally weighted.
    assert ids[1].tolist() == list(range(TOP))
    assert_weights(weights, exact, rounded=False)


def test_the_slot_map_names_the_routes_and_live_rows_count_the_load(router):
    tokens, live = 50, 37
    generator = torch.Generator(device="cuda").manual_seed(13)
    scores, bias = separated(tokens, generator)
    slots = torch.randperm(EXPERTS, device="cuda", generator=generator).to(
        torch.int32
    )
    count = torch.tensor([live], dtype=torch.int32, device="cuda")
    load = torch.full((EXPERTS,), 5, dtype=torch.int64, device="cuda")

    ids, _ = router(
        scores, bias, True, True, slots=slots, live=count, load=load
    )
    chosen, *_ = reference(scores, bias, True, True)

    # Every row's routes are written through the map; only the live rows'
    # logical experts are added to the load, onto what it held.
    assert torch.equal(ids.long(), slots.long()[chosen])
    expected = torch.full((EXPERTS,), 5, dtype=torch.int64, device="cuda")
    expected += torch.bincount(chosen[:live].flatten(), minlength=EXPERTS)
    assert torch.equal(load, expected)
