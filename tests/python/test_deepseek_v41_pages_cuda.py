"""DeepSeek-V4.1's CUDA programs over planes that are fields of arena pages.

The CUDA counterparts of ``test_deepseek_v41_pages_kernel.py``: each program
runs twice over the same logical rows, once over contiguous ``[pages, PAGE,
width]`` planes and once over views of an arena whose pages hold every plane
of a block at scattered indices (the page stride the alignment's, not ``PAGE
· width``), and computes the same bytes in both. A program is built as its
package's build module states it (the module's ``evoserve_compile.cuda``
calls are recorded and compiled here by nvcc) and launched with the module's
warps and shared memory.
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

torch = pytest.importorskip("torch")


def _sibling() -> types.ModuleType:
    """The Triton checks' module, whose layouts these checks share."""
    path = Path(__file__).with_name("test_deepseek_v41_pages_kernel.py")
    spec = importlib.util.spec_from_file_location("deepseek_v41_pages", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass resolves its annotations through its module's entry.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_layouts = _sibling()
PAGE, WIDTH = _layouts.PAGE, _layouts.WIDTH
Planes, finite_bytes = _layouts.Planes, _layouts.finite_bytes
same_bits, step = _layouts.same_bits, _layouts.step
slots_for, past_its_row = _layouts.slots_for, _layouts.past_its_row

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 10,
        reason="requires a Blackwell CUDA device",
    ),
]

#: The model's kernel sources and build modules.
KERNELS = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "models"
    / "deepseek-v41"
    / "kernels"
)

#: The ctypes of a build signature's argument types.
CTYPES = {"i64": ctypes.c_int64, "i32": ctypes.c_int32, "fp32": ctypes.c_float}


def _checked(result: tuple) -> object:
    from cuda.bindings import driver

    error, *values = result
    assert error == driver.CUresult.CUDA_SUCCESS, error
    return values[0] if len(values) == 1 else values


class Program:
    """One kernel of a build module, compiled and loaded."""

    def __init__(self, build: str, fields: dict, directory: Path) -> None:
        from cuda.bindings import driver
        from torch.utils.cpp_extension import CUDA_HOME

        recorded: dict = {}

        class Unit:
            def __init__(self, source, standard, definitions=None) -> None:
                self.source, self.standard = source, standard
                self.definitions = definitions or {}

        class Kernel:
            # A build module may also state launch options (programmatic
            # dependent launch, a cluster's CTAs): a cluster is compiled into
            # the kernel, and a launch here has no predecessor to overlap.
            def __init__(
                self, name, warps, signature, shared=0, **options
            ) -> None:
                self.name, self.warps = name, warps
                self.signature, self.shared = signature, shared

        def cubin(request, unit, kernel) -> None:
            recorded["unit"], recorded["kernel"] = unit, kernel

        cuda = types.SimpleNamespace(Unit=Unit, Kernel=Kernel, cubin=cubin)
        package = types.ModuleType("evoserve_compile")
        package.cuda = cuda
        request = types.SimpleNamespace(
            fields=fields,
            field=lambda name: fields[name],
            package=KERNELS,
            target=types.SimpleNamespace(tensor_memory=True, name="sm_100a"),
        )
        saved = sys.modules.get("evoserve_compile")
        sys.modules["evoserve_compile"] = package
        try:
            spec = importlib.util.spec_from_file_location(
                build, KERNELS / f"{build}.py"
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.compile(request)
        finally:
            if saved is None:
                del sys.modules["evoserve_compile"]
            else:
                sys.modules["evoserve_compile"] = saved

        unit, kernel = recorded["unit"], recorded["kernel"]
        major, minor = torch.cuda.get_device_capability()
        output = directory / f"{kernel.name}.cubin"
        subprocess.run(
            [
                str(Path(CUDA_HOME) / "bin" / "nvcc"),
                "-cubin",
                f"-arch=sm_{major}{minor}a",
                f"-std={unit.standard}",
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
        if kernel.shared > 48 * 1024:
            attributes = driver.CUfunction_attribute
            maximum = attributes.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _checked(
                driver.cuFuncSetAttribute(self.function, maximum, kernel.shared)
            )

    def __call__(self, grid: tuple[int, int, int], **arguments) -> None:
        """Launches over ``grid``, the arguments by the signature's names."""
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
                self.function, *grid, 32 * self.kernel.warps, 1, 1,
                self.kernel.shared, stream, (tuple(values), tuple(kinds)), 0,
            )
        )  # fmt: skip
        torch.cuda.synchronize()


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    directory = tmp_path_factory.mktemp("deepseek_v41_cuda")
    built: dict = {}

    def build(module: str, **fields) -> Program:
        key = (module, tuple(sorted(fields.items())))
        if key not in built:
            built[key] = Program(module, fields, directory)
        return built[key]

    return build


def selections(visible: list[int], topk: int) -> torch.Tensor:
    """Each token's ``topk`` selected groups, as the indexer states them.

    A token lists distinct groups among the ``visible`` ones its position
    completes, in a scrambled order, and ``-1`` for the rest. The groups must
    be distinct: a kernel that removes repeated groups itself (the grouped
    attention without its separate dedup pass) keeps whichever copy its
    threads claim first, so a list with repeats is attended in an order that
    varies from launch to launch.
    """
    rows = []
    for seen in visible:
        # Multiplying by a unit modulo `seen` permutes the groups 0..seen-1.
        unit = next(u for u in (7, 11, 13, 17, 19) if math.gcd(u, seen) == 1)
        groups = [(g * unit) % seen for g in range(min(seen, topk))]
        rows.append(groups + [-1] * (topk - len(groups)))
    return torch.tensor(rows, dtype=torch.int32, device="cuda")


def mirrored(planes: Planes, before: torch.Tensor) -> torch.Tensor:
    """The arena ``before`` with the contiguous planes' logical pages."""
    expected = before.clone()
    for p, view in enumerate(planes.views):
        mirror = expected.as_strided(
            view.shape, view.stride(), view.storage_offset()
        )
        for j, index in enumerate(planes.indices):
            mirror[index] = planes.contiguous[p][j]
    return expected


def test_split_commit_writes_each_row_into_its_page_of_every_plane(
    program,
) -> None:
    kernel = program(
        "hc_rope_quant_sm100_build",
        kernel="split_q_kv_norm_commit_sm100",
        yarn=False,
        ratio=2,
    )
    planes = Planes.build(count=3, pages=4, seed=41)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[2, 0, 3], [1]], pitch)
    positions, slots, offsets, _ = step([(60, 8), (5, 3)], pitch)
    tokens = len(positions)
    generator = torch.Generator(device="cuda").manual_seed(43)
    q_kv = torch.randn(
        tokens, 1280 + 512, device="cuda", generator=generator
    ).to(torch.bfloat16)
    q_norm = torch.ones(1280, device="cuda").to(torch.bfloat16)
    kv_norm = torch.ones(512, device="cuda").to(torch.bfloat16)
    freq = torch.rand(32, device="cuda", generator=generator)
    projections = torch.randn(
        tokens, 2 * 512, device="cuda", generator=generator
    )
    before = planes.arena.clone()

    def launch(views, tables) -> torch.Tensor:
        codes = torch.zeros(tokens, 1280, dtype=torch.uint8, device="cuda")
        scales = torch.zeros(tokens, 40, dtype=torch.uint8, device="cuda")
        kernel(
            (tokens, 1, 1),
            q_kv_ptr=q_kv,
            q_norm_ptr=q_norm,
            kv_norm_ptr=kv_norm,
            positions_ptr=positions,
            slots_ptr=slots_for(positions, offsets, tables),
            freq_ptr=freq,
            proj_ptr=projections,
            qr_codes_ptr=codes,
            qr_scales_ptr=scales,
            win_plane_ptr=views[0],
            pool_kv_plane_ptr=views[1],
            pool_sc_plane_ptr=views[2],
            width=WIDTH,
            page_size=PAGE,
            page_stride=views[0].stride(0),
            window_off=272,
            eps=1e-6,
            factor=1.0,
            low=0.0,
            high=1.0,
        )
        return codes

    contiguous_codes = launch(planes.contiguous, contiguous_tables)
    strided_codes = launch(planes.views, strided_tables)

    assert same_bits(contiguous_codes, strided_codes)
    assert same_bits(planes.arena, mirrored(planes, before))
    assert not same_bits(planes.arena, before), "the step wrote its rows"


def test_split_commit_writes_a_row_at_its_slot_and_none_past_its_table_row(
    program,
) -> None:
    # Request 0's token lies at a position past its one-page row, whose page
    # the tables would read from request 1's row: it writes at the slot the
    # base gave it, and request 1's page keeps every byte but the row of
    # request 1's own token.
    kernel = program(
        "hc_rope_quant_sm100_build",
        kernel="split_q_kv_norm_commit_sm100",
        yarn=False,
        ratio=2,
    )
    planes = Planes.build(count=3, pages=2, seed=61)
    positions, _, _, slots = past_its_row()
    generator = torch.Generator(device="cuda").manual_seed(63)
    q_kv = torch.randn(2, 1280 + 512, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    before = [plane.clone() for plane in planes.contiguous]

    kernel(
        (2, 1, 1),
        q_kv_ptr=q_kv,
        q_norm_ptr=torch.ones(1280, device="cuda").to(torch.bfloat16),
        kv_norm_ptr=torch.ones(512, device="cuda").to(torch.bfloat16),
        positions_ptr=positions,
        slots_ptr=slots,
        freq_ptr=torch.rand(32, device="cuda", generator=generator),
        proj_ptr=torch.randn(2, 2 * 512, device="cuda", generator=generator),
        qr_codes_ptr=torch.zeros(2, 1280, dtype=torch.uint8, device="cuda"),
        qr_scales_ptr=torch.zeros(2, 40, dtype=torch.uint8, device="cuda"),
        win_plane_ptr=planes.contiguous[0],
        pool_kv_plane_ptr=planes.contiguous[1],
        pool_sc_plane_ptr=planes.contiguous[2],
        width=WIDTH,
        page_size=PAGE,
        page_stride=planes.contiguous[0].stride(0),
        window_off=272,
        eps=1e-6,
        factor=1.0,
        low=0.0,
        high=1.0,
    )

    for plane, kept in zip(planes.contiguous, before, strict=True):
        expected = kept.clone()
        expected[0, 5] = plane[0, 5]
        expected[1, 3] = plane[1, 3]
        assert same_bits(plane, expected)
        assert not same_bits(plane[0, 5], kept[0, 5]), "its slot's row"


@pytest.mark.parametrize(
    ("name", "heads", "lengths", "parts"),
    [
        ("attend_cuda", 16, [150, 40, 77], 10),
        ("attend_h16_8w_cuda", 16, [150, 40, 77], 5),
        ("attend_h32_cuda", 32, [9] * 1, 4),
    ],
)
def test_attention_reads_keys_and_entries_through_the_page_stride(
    program, name: str, heads: int, lengths: list[int], parts: int
) -> None:
    topk, ratio, dim = 64, 4, 512
    kernel = program(
        "attend_sm100_build",
        kernel=name,
        HEADS=heads,
        DIM=dim,
        WINDOW=128,
        TOPK=topk,
        RATIO=ratio,
        PARTS=parts,
        PAGE=PAGE,
        FUSE_QUANT=False,
    )
    planes = Planes.build(count=2, pages=6, seed=51)
    pitch = 3
    if name == "attend_h32_cuda":
        # Nine decode tokens of nine requests, positions across three pages.
        requests = [(100 + 9 * r, 1) for r in range(9)]
        rows = [[r % 6, (r + 1) % 6, (r + 2) % 6] for r in range(9)]
    else:
        requests = [(length, 1) for length in lengths]
        rows = [[3, 1, 0], [2], [5, 4]]
    contiguous_tables, strided_tables = planes.tables(rows, pitch)
    positions, slots, offsets, _ = step(requests, pitch)
    tokens = len(positions)
    generator = torch.Generator(device="cuda").manual_seed(53)
    query = torch.randn(
        tokens, heads, dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    # Each token selects groups its position completes, as the indexer does:
    # a group past it would read past the request's pages.
    visible = [(p + 1) // ratio for p in positions.tolist()]
    listed = selections(visible, topk)
    sink = torch.zeros(heads, dtype=torch.float32, device="cuda")
    grid = (
        (min(tokens * parts, 2 * 148), 1, 1)
        if name == "attend_h32_cuda"
        else (tokens, heads // 16, parts)
    )

    def launch(views, tables) -> torch.Tensor:
        out = torch.zeros(tokens, heads, dim, device="cuda").to(torch.bfloat16)
        # Partials at the 16-byte aligned stride the launch glue sizes.
        partial = torch.zeros(tokens, heads, parts, dim + 4, device="cuda")
        kernel(
            grid,
            q_ptr=query,
            list_ptr=listed,
            win_plane_ptr=views[0],
            src_plane_ptr=views[1],
            tables_ptr=tables,
            slots_ptr=slots,
            sink_ptr=sink,
            positions_ptr=positions,
            offsets_ptr=offsets,
            out_ptr=out,
            partial_ptr=partial,
            requests=len(offsets) - 1,
            tokens=tokens,
            width=WIDTH,
            pitch=pitch,
            page_stride=views[0].stride(0),
            window_off=0,
            entry_off=1024,
            scale=0.04,
        )
        return partial

    contiguous = launch(planes.contiguous, contiguous_tables)
    strided = launch(planes.views, strided_tables)

    assert contiguous.abs().sum() > 0, "the runs attended"
    assert same_bits(contiguous, strided)


@pytest.mark.parametrize("ratio", [1, 2])
def test_full_indexer_reads_keys_through_a_paged_tensor_map(
    program, ratio: int
) -> None:
    heads, index, capacity = 32, 128, 512
    kernel = program(
        "index_score_sm100_build",
        kernel="index_score_full_sm100",
        RATIO=ratio,
        HEADS=heads,
        INDEX=index,
        # Fewer selections than the visible entries: the programs score
        # them all only then.
        TOPK=64,
        PAGE=PAGE,
    )
    planes = Planes.build(count=2, pages=8, seed=61 + ratio)
    pitch = 6
    # Two decode tokens whose keys span whole 128-key slabs and a tail.
    rows = [[7, 2, 5, 0, 3, 6], [1, 4, 6, 3, 0, 2]]
    contiguous_tables, strided_tables = planes.tables(rows, pitch)
    positions, slots, offsets, _ = step([(330, 1), (300, 1)], pitch)
    tokens = len(positions)
    q_codes = finite_bytes(tokens * heads * index, 63)
    q_scales = (finite_bytes(tokens * heads * 4, 64) + 100).contiguous()
    weights = torch.randn(tokens, heads, device="cuda").to(torch.bfloat16)
    splits = 4
    grid = (min(len(rows) * splits, 2 * 148), 1, 1)

    def launch(views, tables) -> torch.Tensor:
        scores = torch.zeros(tokens, capacity, dtype=torch.int32, device="cuda")
        workspace = torch.zeros(
            (grid[0] + 1) * 128, dtype=torch.uint8, device="cuda"
        )
        kernel(
            grid,
            q_codes_ptr=q_codes,
            q_scales_ptr=q_scales,
            w_ptr=weights,
            src_plane_ptr=views[0],
            tables_ptr=tables,
            slots_ptr=slots,
            positions_ptr=positions,
            offsets_ptr=offsets,
            scores_ptr=scores,
            tmap_ws_ptr=workspace,
            total_pages=views[0].shape[0],
            q_offset=0,
            q_count=tokens,
            requests=len(offsets) - 1,
            tokens=tokens,
            width=WIDTH,
            pitch=pitch,
            page_stride=views[0].stride(0),
            key_off=1168,
            capacity=capacity,
            scale=0.1,
            splits=splits,
        )
        return scores

    contiguous = launch(planes.contiguous, contiguous_tables)
    strided = launch(planes.views, strided_tables)

    assert torch.count_nonzero(contiguous) > 0, "the keys scored"
    assert same_bits(contiguous, strided)


def test_candidate_indexer_reads_keys_through_the_page_stride(program) -> None:
    heads, index, blocks = 32, 128, 64
    kernel = program(
        "index_score_sm100_build",
        kernel="index_score_cand_sm100",
        RATIO=1,
        HEADS=heads,
        INDEX=index,
        # Fewer selections than the visible entries: the programs score
        # them all only then.
        TOPK=64,
        PAGE=PAGE,
        CBLOCK=8,
        TOPK_BLOCKS=blocks,
    )
    planes = Planes.build(count=2, pages=8, seed=71)
    pitch = 6
    rows = [[7, 2, 5, 0, 3, 6], [1, 4, 6, 3, 0, 2]]
    contiguous_tables, strided_tables = planes.tables(rows, pitch)
    positions, slots, offsets, _ = step([(330, 1), (300, 1)], pitch)
    tokens = len(positions)
    q_codes = finite_bytes(tokens * heads * index, 73)
    q_scales = (finite_bytes(tokens * heads * 4, 74) + 100).contiguous()
    weights = torch.randn(tokens, heads, device="cuda").to(torch.bfloat16)
    # Candidate blocks of eight entries, some past a token's visible ones.
    candidates = torch.tensor(
        [[(b * 5) % 45 for b in range(blocks)] for _ in range(tokens)],
        dtype=torch.int32,
        device="cuda",
    )
    splits = 2
    grid = (tokens * splits, 1, 1)

    def launch(views, tables) -> torch.Tensor:
        scores = torch.zeros(
            tokens, blocks * 8, dtype=torch.int32, device="cuda"
        )
        kernel(
            grid,
            q_codes_ptr=q_codes,
            q_scales_ptr=q_scales,
            w_ptr=weights,
            candidates_ptr=candidates,
            src_plane_ptr=views[0],
            tables_ptr=tables,
            slots_ptr=slots,
            positions_ptr=positions,
            offsets_ptr=offsets,
            scores_ptr=scores,
            q_offset=0,
            q_count=tokens,
            requests=len(offsets) - 1,
            tokens=tokens,
            width=WIDTH,
            pitch=pitch,
            page_stride=views[0].stride(0),
            key_off=1168,
            capacity=512,
            scale=0.1,
            splits=splits,
        )
        return scores

    contiguous = launch(planes.contiguous, contiguous_tables)
    strided = launch(planes.views, strided_tables)

    assert torch.count_nonzero(contiguous) > 0, "the candidates scored"
    assert same_bits(contiguous, strided)


def test_draft_attention_reads_context_keys_through_the_page_stride(
    program,
) -> None:
    heads, dim, drafts = 16, 512, 4
    kernel = program(
        "attend_sm100_build",
        kernel="dspark_attend_inv_quant_cuda",
        HEADS=heads,
        DIM=dim,
        WINDOW=128,
        PAGE=PAGE,
    )
    planes = Planes.build(count=1, pages=4, seed=81)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[3, 0, 2], [1]], pitch)
    requests = 2
    tokens = requests * drafts
    generator = torch.Generator(device="cuda").manual_seed(83)
    query = torch.randn(
        tokens, heads, dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    block_codes = finite_bytes(tokens * dim, 84)
    block_scales = (finite_bytes(tokens * 16, 85) + 100).contiguous()
    anchors = torch.tensor([150, 50], dtype=torch.int32, device="cuda")
    block_positions = torch.arange(tokens, dtype=torch.int32, device="cuda")
    sink = torch.zeros(heads, dtype=torch.float32, device="cuda")
    freq = torch.rand(32, device="cuda", generator=generator)

    def launch(plane, tables) -> tuple[torch.Tensor, torch.Tensor]:
        codes = torch.zeros(
            tokens, heads, dim, dtype=torch.uint8, device="cuda"
        )
        scales = torch.zeros(
            tokens, heads, dim // 32, dtype=torch.uint8, device="cuda"
        )
        kernel(
            (tokens, heads // 16, 1),
            q_ptr=query,
            bk_codes_ptr=block_codes,
            bk_scales_ptr=block_scales,
            draft_plane_ptr=plane,
            tables_ptr=tables,
            anchor_pos_ptr=anchors,
            block_pos_ptr=block_positions,
            sink_ptr=sink,
            freq_ptr=freq,
            out_codes_ptr=codes,
            out_scales_ptr=scales,
            requests=requests,
            heads=heads,
            width=WIDTH,
            pitch=pitch,
            page_stride=plane.stride(0),
            stage_off=272,
            page_size=PAGE,
            window=128,
            drafts=drafts,
            scale=0.04,
        )
        return codes, scales

    contiguous = launch(planes.contiguous[0], contiguous_tables)
    strided = launch(planes.views[0], strided_tables)

    assert torch.count_nonzero(contiguous[0]) > 0, "the drafts attended"
    assert same_bits(contiguous[0], strided[0])
    assert same_bits(contiguous[1], strided[1])


@pytest.mark.parametrize(("topk", "parts"), [(512, 1), (512, 2), (0, 1)])
def test_grouped_attention_reads_keys_and_entries_through_the_page_stride(
    program, topk: int, parts: int
) -> None:
    # The verification kernel of four tokens a group: eight requests of four
    # tokens each, every request's window and selections (or its window alone)
    # read through its own row of pages.
    heads, ratio, dim = 16, 4, 512
    kernel = program(
        "attend_sm100_build",
        kernel="attend_g4_k64_cuda",
        HEADS=heads,
        DIM=dim,
        WINDOW=128,
        TOPK=topk,
        RATIO=ratio,
        PARTS=parts,
        PAGE=PAGE,
        FUSE_QUANT=False,
    )
    planes = Planes.build(count=2, pages=8, seed=91 + parts)
    # Unit UE8M0 scales (127) on every window key (bytes 512..528 of a row):
    # random scale bytes decode most window keys to zero in FP16, and a
    # window-only layer would then attend to nothing.
    for p, plane in enumerate(planes.contiguous):
        plane.view(torch.uint8).reshape(8, PAGE, 2 * WIDTH)[:, :, 512:528] = 127
        for j, index in enumerate(planes.indices):
            planes.views[p][index] = plane[j]
    pitch = 3
    requests = [(120 + 7 * r, 4) for r in range(8)]
    rows = [[(r + j * 3) % 8 for j in range(3)] for r in range(8)]
    contiguous_tables, strided_tables = planes.tables(rows, pitch)
    positions, slots, offsets, _ = step(requests, pitch)
    tokens = len(positions)
    generator = torch.Generator(device="cuda").manual_seed(93)
    query = torch.randn(
        tokens, heads, dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    if topk:
        visible = [(p + 1) // ratio for p in positions.tolist()]
        listed = selections(visible, topk)
    else:
        # A window-only layer's list is its positions (`list_arg`).
        listed = positions
    sink = torch.zeros(heads, dtype=torch.float32, device="cuda")
    grid = (tokens // 4 * parts, 1, 1)

    def launch(views, tables) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.zeros(tokens, heads, dim, device="cuda").to(torch.bfloat16)
        partial = torch.zeros(tokens, heads, parts, dim + 4, device="cuda")
        kernel(
            grid,
            q_ptr=query,
            list_ptr=listed,
            win_plane_ptr=views[0],
            src_plane_ptr=views[1],
            tables_ptr=tables,
            slots_ptr=slots,
            sink_ptr=sink,
            positions_ptr=positions,
            offsets_ptr=offsets,
            out_ptr=out,
            partial_ptr=partial,
            requests=len(offsets) - 1,
            tokens=tokens,
            width=WIDTH,
            pitch=pitch,
            page_stride=views[0].stride(0),
            window_off=0,
            entry_off=1024,
            scale=0.04,
        )
        return out, partial

    contiguous = launch(planes.contiguous, contiguous_tables)
    strided = launch(planes.views, strided_tables)

    written = contiguous[0] if parts == 1 else contiguous[1]
    assert written.float().abs().sum() > 0, "the groups attended"
    assert same_bits(contiguous[0], strided[0])
    assert same_bits(contiguous[1], strided[1])


def test_grouped_attention_attends_each_request_over_its_own_pages(
    program,
) -> None:
    # Two forked requests, one token each at consecutive positions, whose
    # tables agree on their first pages, their last two and their middle one
    # but name other pages in between: each token attends over its own
    # request's pages wherever it falls in the batch, so its output is the
    # same when it leads the batch and when it follows the other request.
    heads, ratio, dim, topk = 16, 4, 512, 512
    kernel = program(
        "attend_sm100_build",
        kernel="attend_g4_k64_cuda",
        HEADS=heads,
        DIM=dim,
        WINDOW=128,
        TOPK=topk,
        RATIO=ratio,
        PARTS=1,
        PAGE=PAGE,
        FUSE_QUANT=False,
    )
    planes = Planes.build(count=2, pages=8, seed=97)
    for p, plane in enumerate(planes.contiguous):
        plane.view(torch.uint8).reshape(8, PAGE, 2 * WIDTH)[:, :, 512:528] = 127
        for j, index in enumerate(planes.indices):
            planes.views[p][index] = plane[j]
    pitch = 6
    first = [0, 1, 2, 3, 4, 5]
    forked = [0, 6, 2, 7, 4, 5]
    generator = torch.Generator(device="cuda").manual_seed(98)
    query = torch.randn(2, heads, dim, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    sink = torch.zeros(heads, dtype=torch.float32, device="cuda")

    def launch(order: list[int]) -> torch.Tensor:
        # Request `r` of `order`: the first request (position 330) or the fork
        # (position 331), each a request of its own.
        rows = [first if r == 0 else forked for r in order]
        _, tables = planes.tables(rows, pitch)
        place = [(330 + r, 1) for r in order]
        positions, slots, offsets, _ = step(place, pitch)
        visible = [(p + 1) // ratio for p in positions.tolist()]
        out = torch.zeros(2, heads, dim, device="cuda").to(torch.bfloat16)
        kernel(
            (1, 1, 1),
            q_ptr=query[order].contiguous(),
            list_ptr=selections(visible, topk),
            win_plane_ptr=planes.views[0],
            src_plane_ptr=planes.views[1],
            tables_ptr=tables,
            slots_ptr=slots,
            sink_ptr=sink,
            positions_ptr=positions,
            offsets_ptr=offsets,
            out_ptr=out,
            partial_ptr=torch.zeros(1, device="cuda"),
            requests=2,
            tokens=2,
            width=WIDTH,
            pitch=pitch,
            page_stride=planes.views[0].stride(0),
            window_off=0,
            entry_off=1024,
            scale=0.04,
        )
        return out

    leading = launch([0, 1])
    following = launch([1, 0])

    assert leading.float().abs().sum() > 0, "the requests attended"
    assert same_bits(leading[0], following[1])
    assert same_bits(leading[1], following[0])


def test_cuda_compression_writes_its_entries_through_the_page_stride(
    program,
) -> None:
    # The CUDA counterpart of the Triton compression: ratio-2 groups ending in
    # both requests, across a page boundary, each entry at its last token's
    # cache slot and its earlier member read through the table.
    kernel = program(
        "hc_rope_quant_sm100_build",
        kernel="compress_sm100",
        ratio=2,
        proj=1024,
        yarn=False,
    )
    planes = Planes.build(count=3, pages=4, seed=101)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[1, 3, 0], [2]], pitch)
    positions, _, offsets, _ = step([(62, 4), (9, 2)], pitch)
    tokens, dim, index = len(positions), 512, 128
    generator = torch.Generator(device="cuda").manual_seed(103)

    def bf16(*shape: int) -> torch.Tensor:
        return (
            torch.randn(*shape, device="cuda", generator=generator) * 0.1
        ).to(torch.bfloat16)

    projections = torch.randn(
        tokens, 2 * dim, device="cuda", generator=generator
    ).float()
    norm, wk, k_norm = bf16(dim), bf16(index, dim), bf16(index)
    freq = torch.rand(32, device="cuda", generator=generator)
    before = planes.arena.clone()

    def launch(views, tables) -> None:
        kernel(
            (tokens, 1, 1),
            proj_ptr=projections,
            norm_ptr=norm,
            wk_ptr=wk,
            k_norm_ptr=k_norm,
            freq_ptr=freq,
            src_plane_ptr=views[0],
            pool_kv_plane_ptr=views[1],
            pool_sc_plane_ptr=views[2],
            tables_ptr=tables,
            slots_ptr=slots_for(positions, offsets, tables),
            positions_ptr=positions,
            offsets_ptr=offsets,
            requests=len(offsets) - 1,
            tokens=tokens,
            width=WIDTH,
            pitch=pitch,
            page_size=PAGE,
            page_stride=views[0].stride(0),
            entry_off=1024,
            key_off=1168,
            eps=1e-6,
            factor=1.0,
            low=0.0,
            high=1.0,
        )

    launch(planes.contiguous, contiguous_tables)
    launch(planes.views, strided_tables)

    assert same_bits(planes.arena, mirrored(planes, before))
    assert not same_bits(planes.arena, before), "the groups wrote entries"


@pytest.mark.parametrize("stages", [1, 3])
def test_cuda_draft_context_rows_land_at_their_slots_through_the_page_stride(
    program, stages: int
) -> None:
    # DSpark's context writes: each token's row of the draft plane at its
    # slot, one stage or all three stages of the row at once.
    name = (
        "dsv41_dspark_write_context_sm100"
        if stages == 1
        else "dsv41_dspark_write_context_all_sm100"
    )
    kernel = program("dspark_cuda_build", KERNEL=name, SLOT_TYPE="*i32")
    planes = Planes.build(count=1, pages=4, seed=111 + stages)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[2, 0, 3], [1]], pitch)
    positions, _, offsets, _ = step([(70, 5), (3, 2)], pitch)
    tokens, dim = len(positions), 512
    generator = torch.Generator(device="cuda").manual_seed(113)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", generator=generator).to(
            torch.bfloat16
        )

    kv = [bf16(tokens, dim) for _ in range(stages)]
    kv_norm = [bf16(dim) for _ in range(stages)]
    freq = torch.rand(32, device="cuda", generator=generator)
    before = planes.arena.clone()

    def launch(plane, tables) -> None:
        slots = slots_for(positions, offsets, tables)
        common = {
            "positions_ptr": positions,
            "freq_ptr": freq,
            "slots_ptr": slots,
            "plane_ptr": plane,
            "width": WIDTH,
            "page": PAGE,
            "page_stride": plane.stride(0),
            "eps": 1e-6,
        }
        if stages == 1:
            kernel(
                (tokens, 1, 1),
                kv_ptr=kv[0],
                kv_norm_ptr=kv_norm[0],
                stage_off=272,
                **common,
            )
        else:
            kernel(
                (tokens, 3, 1),
                kv0_ptr=kv[0],
                kv1_ptr=kv[1],
                kv2_ptr=kv[2],
                kv_norm0_ptr=kv_norm[0],
                kv_norm1_ptr=kv_norm[1],
                kv_norm2_ptr=kv_norm[2],
                stage_stride=272,
                **common,
            )

    launch(planes.contiguous[0], contiguous_tables)
    launch(planes.views[0], strided_tables)

    assert same_bits(planes.arena, mirrored(planes, before))
    assert not same_bits(planes.arena, before), "the tokens wrote rows"
