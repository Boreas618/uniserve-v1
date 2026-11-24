"""The build module of `expert_exchange`'s DeepEP kernel.

One set of constants -> one module.

DeepEP's elastic dispatch and combine, its kernels unchanged at
deepseek-ai/DeepEP commit b306af0, with the host code ``exchange.cu`` states in
place of its Python extension and its run-time compiler: the constants fix
every template argument of the kernels, so this compiles them here, and a
serving host compiles nothing.

DeepEP's kernels and the NCCL they are built against are pinned sources (the
`deepep` and `nccl` pins of `evoserve_compile.fetch`, NCCL's being the device
communicator of the `nvidia-nccl-cu13` 2.30.4 wheel). The pins state what a
compilation against them is given: their include roots, NCCL's library and how
DeepEP compiles its kernels. The one unit is compiled with them and linked
against the pinned NCCL and the CUDA runtime. The group is one NVLink domain,
whose ranks may be threads of one process.
"""

from evoserve_compile import cuda, fetch

#: The translation unit of the module: every entry, and the kernels' launches.
UNIT = "exchange.cu"


def require_shape(request):
    """Refuse a shape DeepEP's static assertions do not admit.

    DeepEP takes a hidden row of whole 256-element combine vectors, at most 32
    routes per token, and a device of at least the exchange's multiprocessors.
    """
    hidden, top = request.field("hidden"), request.field("top")
    multiprocessors = request.field("multiprocessors")
    exchange = request.field("exchange_multiprocessors")
    if hidden % 256 or top > 32 or multiprocessors < exchange:
        raise SystemExit(
            f"{request.key}: DeepEP exchanges rows of whole 256-element "
            f"vectors with at most 32 routes on a device of at least "
            f"{exchange} multiprocessors, not {hidden} elements, {top} routes "
            f"and {multiprocessors} multiprocessors"
        )


def definitions(request):
    """The compile-time values of the module, by the macro each defines.

    DeepEP's kernels take them as template arguments: the extents and the
    device's multiprocessors, the opt-in shared memory of a block of the
    target, the multiprocessors the dispatch and combine run on and the RDMA
    queue pairs the kernels address. The direction is the call's, and the
    element type is BF16 alone, so neither reaches a definition.
    """
    return {
        "EVOSERVE_HIDDEN": request.field("hidden"),
        "EVOSERVE_TOP": request.field("top"),
        "EVOSERVE_EXPERTS": request.field("experts"),
        "EVOSERVE_MAX_TOKENS": request.field("max_tokens"),
        "EVOSERVE_RANKS": request.field("ranks"),
        "EVOSERVE_ATTENTION_RANKS": request.field("attention"),
        "EVOSERVE_MULTIPROCESSORS": request.field("multiprocessors"),
        "EVOSERVE_SHARED_MEMORY": request.target.shared_memory,
        "EVOSERVE_EXCHANGE_MULTIPROCESSORS": request.field(
            "exchange_multiprocessors"
        ),
        "EVOSERVE_QUEUE_PAIRS": request.field("queue_pairs"),
    }


def compile(request):
    """Compile the exchange for the request's constants into ``module.so``.

    The pinned sources are fetched into the cache of pins when it does not
    hold them yet; a compiler failure refuses the build, with the compiler's
    output in the build log.
    """
    require_shape(request)
    cache = request.cache
    try:
        deepep = fetch.pin("deepep")
        nccl = fetch.pin("nccl")
        fetch.fetch(deepep, cache, jobs=request.jobs)
        fetch.fetch(nccl, cache, jobs=request.jobs)
        library = fetch.library(nccl, nccl.directory(cache))
    except fetch.FetchError as error:
        raise SystemExit(str(error)) from error

    # The unit is compiled as DeepEP compiles its kernels, which its headers
    # are written for.
    unit = cuda.Unit(
        source=request.package / UNIT,
        definitions=definitions(request),
        includes=[
            *fetch.includes(deepep, deepep.directory(cache)),
            *fetch.includes(nccl, nccl.directory(cache)),
        ],
        **deepep.compile,
    )

    with cuda.scratch(request) as directory:
        objects = cuda.objects(request, [unit], directory)
        # The module needs NCCL by the soname the pinned library states: the
        # serving process's loader resolves it to the NCCL `backends/platform`
        # opens.
        cuda.link(
            request,
            objects,
            request.output / cuda.MODULE_SO,
            standard=unit.standard,
            shared=[library],
        )
