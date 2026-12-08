"""The compile driver's dependency-wait check of programmatic dependent launch.

A module whose kernel waits on its predecessors (a cubin module's kernel
launched with programmatic dependent launch, a native module's kernel stating
a ``griddepcontrol.wait``) is refused when the kernel reads step data before
its wait, writes global memory before it, or reads step data through the
read-only path after it; step data is every pointer the kernel does not
declare constant with ``HLSE_PDL_CONSTANT`` (:mod:`hlse_compile.pdl`).
These tests compile the built-in kernels' fused rope/KV stage through its
build module, and small native modules through ``cuda.native``, as a compile
job runs them, with the host's CUDA toolkit; no GPU is needed.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shutil

import pytest
from hlse_compile import cuda
from hlse_compile import request as request_module
from hlse_compile import toolchain as toolchain_module

#: The toolchain description a compile job is given.
TOOLCHAIN = toolchain_module.describe()

pytestmark = pytest.mark.skipif(
    "available" not in TOOLCHAIN.cuda,
    reason="requires nvcc (the CUDA toolkit)",
)

#: The fused rope/KV stage's sources and build module.
ATTENTION = (
    pathlib.Path(__file__).resolve().parents[4]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "attention"
)

#: A stage of the same kernel and signature that reads `queries`, `slots` and
#: the RoPE factors before its wait.
EARLY_READS = pathlib.Path(__file__).with_name("rope_kv_stage_early_reads.cu")

#: The target a GB200 is built for, which launches dependent grids.
TARGET = request_module.Target.named("sm_100a")


def compile_stage(
    directory: pathlib.Path, package: pathlib.Path, kernel: str
) -> pathlib.Path:
    """Compile ``kernel`` of the stage's build module from the sources in
    ``package``, as a compile job runs the module; the module's directory.
    """  # noqa: D205
    spec = importlib.util.spec_from_file_location(
        "build", ATTENTION / "fused_attention_build.py"
    )
    assert spec is not None and spec.loader is not None
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)

    output = directory / "module"
    output.mkdir()
    build.compile(
        request_module.Request(
            kind="cuda",
            key=kernel,
            module="build",
            kernel=None,
            fields={"KERNEL": kernel},
            package=package,
            output=output,
            target=TARGET,
            jobs=2,
            cache=directory / "pins",
            misses=directory / "misses",
            toolchain=TOOLCHAIN,
        )
    )
    return output


def test_a_stage_reading_its_slots_before_the_wait_is_refused(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    shutil.copy(EARLY_READS, package / "fused_attention.cu")

    with pytest.raises(SystemExit) as refusal:
        compile_stage(tmp_path, package, "hlse_rope_kv_stage_256_bf16")

    # The refusal names the kernel, then each offending instruction with its
    # PTX line and the parameter its address points into.
    message = str(refusal.value)
    assert message.startswith("hlse_rope_kv_stage_256_bf16 ")
    for parameter in ("slots", "queries"):
        early = (
            rf"line \d+: `ld\.global[^`]*` reads step data before "
            rf"griddepcontrol\.wait \({parameter}\)"
        )
        assert re.search(early, message), message
    assert not (tmp_path / "module" / "metadata.json").exists()


@pytest.mark.parametrize(
    "kernel",
    [
        "hlse_rope_kv_stage_bf16",
        "hlse_rope_kv_stage_256_bf16",
        "hlse_rope_kv_stage_256_w4_bf16",
    ],
)
def test_the_stage_reading_only_its_gains_before_the_wait_is_built(
    tmp_path, kernel
):
    output = compile_stage(tmp_path, ATTENTION, kernel)

    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["name"] == kernel
    assert metadata["launch_pdl"] is True


#: A native kernel of a structure parameter passed by value: it scales the
#: step's `input` by the model parameter `weight` into `output`. `{declare}`,
#: `{early}` and `{late}` are its declarations, what it reads before its wait
#: and how it reads `input` after it.
NATIVE = """
#include <cstdint>

#include "hlse_pdl.h"

struct Scale {{
  const float* weight;
  const float* input;
  float* output;
}};

__device__ __noinline__ float coherent(const float* values, int index) {{
  return values[index];
}}

__device__ __noinline__ float read_only(const float* values, int index) {{
  return __ldg(values + index);
}}

extern "C" __global__ void scale(const __grid_constant__ Scale p) {{
  {declare}
  const int index = threadIdx.x;
  float gain = p.weight[index];
  {early}
  asm volatile("griddepcontrol.wait;" ::: "memory");
  p.output[index] = gain * {late};
}}
"""


def compile_native(
    directory: pathlib.Path, template: str = NATIVE, **parts: str
) -> pathlib.Path:
    """Compile the native kernels of ``template`` (:data:`NATIVE`) with
    ``parts`` into a module, as a compile job compiles a package's unit; the
    module's directory.
    """  # noqa: D205
    package = directory / "package"
    package.mkdir()
    source = package / "scale.cu"
    source.write_text(template.format(**parts))

    output = directory / "module"
    output.mkdir()
    request = request_module.Request(
        kind="cuda",
        key="scale",
        module="build",
        kernel=None,
        fields={},
        package=package,
        output=output,
        target=TARGET,
        jobs=2,
        cache=directory / "pins",
        misses=directory / "misses",
        toolchain=TOOLCHAIN,
    )
    cuda.native(request, [cuda.Unit(source=source, standard="c++17")])
    return output


@pytest.mark.parametrize(
    "late",
    ["p.input[index]", "coherent(p.input, index)"],
)
def test_a_native_kernel_declaring_its_weight_is_built(tmp_path, late):
    output = compile_native(
        tmp_path,
        declare="HLSE_PDL_CONSTANT(p, weight);",
        early="",
        late=late,
    )

    assert (output / cuda.MODULE_SO).exists()


@pytest.mark.parametrize(
    ("declare", "early", "late", "rule", "slot"),
    [
        # The weight, read before the wait, undeclared: field 0 of `p`.
        (
            "",
            "",
            "p.input[index]",
            "reads step data before griddepcontrol.wait",
            "p+0",
        ),
        # The step's input, read before the wait: field 8 of `p`.
        (
            "HLSE_PDL_CONSTANT(p, weight);",
            "gain += p.input[index];",
            "p.input[index]",
            "reads step data before griddepcontrol.wait",
            "p+8",
        ),
        # The step's input, read through the read-only path after the wait.
        (
            "HLSE_PDL_CONSTANT(p, weight);",
            "",
            "__ldg(p.input + index)",
            "reads step data through the non-coherent read-only path",
            "p+8",
        ),
        # The same, in a function the kernel calls after the wait, whose
        # first parameter (#0) receives the field.
        (
            "HLSE_PDL_CONSTANT(p, weight);",
            "",
            "read_only(p.input, index)",
            "reads step data through the non-coherent read-only path, in "
            "_Z9read_onlyPKfi",
            "#0",
        ),
        # A declaration of the structure itself, which is no pointer.
        (
            "HLSE_PDL_CONSTANT(p, weight); HLSE_PDL_CONSTANT(p);",
            "",
            "p.input[index]",
            "declares constant what is no pointer parameter",
            "",
        ),
    ],
)
def test_a_native_kernel_breaking_the_contract_is_refused(
    tmp_path, declare, early, late, rule, slot
):
    with pytest.raises(SystemExit) as refusal:
        compile_native(tmp_path, declare=declare, early=early, late=late)

    message = str(refusal.value)
    assert message.startswith("scale breaks the dependency-wait contract")
    assert rule in message, message
    assert slot in message, message
    assert not (tmp_path / "module" / cuda.MODULE_SO).exists()


#: Two native kernels launched back to back: `produce` copies the step's
#: `input` into `middle`, and `consume` adds `middle` to `record`, which a
#: launch before `produce` wrote. `consume` reads `record` before its wait
#: (and through the read-only path), naming `{predecessor}` as the kernel
#: launched directly before it; `produce` states `{trigger}`, waits as
#: `{wait}` and releases its dependents at `{before}` or `{after}` its wait.
CHAIN = """
#include "hlse_pdl.h"

extern "C" __global__ void produce(const float* input, float* middle) {{
  {trigger}
  {before}
  {wait}
  {after}
  middle[threadIdx.x] = input[threadIdx.x];
}}

extern "C" __global__ void consume(
    const float* __restrict__ record, const float* middle, float* output) {{
  HLSE_PDL_UPSTREAM({predecessor}, record);
  const float first = __ldg(record + threadIdx.x);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  output[threadIdx.x] = first + middle[threadIdx.x];
}}
"""

WAIT = 'asm volatile("griddepcontrol.wait;" ::: "memory");'
RELEASE = 'asm volatile("griddepcontrol.launch_dependents;" ::: "memory");'


def test_a_read_ordered_by_a_predecessor_releasing_after_its_wait_is_built(
    tmp_path,
):
    output = compile_native(
        tmp_path,
        CHAIN,
        trigger="HLSE_PDL_TRIGGER_AFTER_WAIT();",
        before="",
        wait=WAIT,
        after=RELEASE,
        predecessor="produce",
    )

    assert (output / cuda.MODULE_SO).exists()


@pytest.mark.parametrize(
    ("trigger", "before", "wait", "after", "predecessor", "rule"),
    [
        # The predecessor releases before its wait.
        (
            "HLSE_PDL_TRIGGER_AFTER_WAIT();",
            RELEASE,
            WAIT,
            "",
            "produce",
            "releases its dependents on a path that has not passed "
            "griddepcontrol.wait",
        ),
        # The predecessor waits on one path only, and releases after it.
        (
            "HLSE_PDL_TRIGGER_AFTER_WAIT();",
            "",
            f"if (threadIdx.x == 0) {{ {WAIT} }}",
            RELEASE,
            "produce",
            "griddepcontrol.wait",
        ),
        # The predecessor does not state that it releases after its wait.
        (
            "",
            "",
            WAIT,
            RELEASE,
            "produce",
            "consume reads before its wait what it states its predecessor "
            "produce ordered, but build defines no produce whose release "
            "after its wait the check verified",
        ),
        # The named predecessor is not a kernel of the module.
        (
            "HLSE_PDL_TRIGGER_AFTER_WAIT();",
            "",
            WAIT,
            RELEASE,
            "route",
            "build defines no route",
        ),
    ],
)
def test_a_read_the_predecessor_does_not_order_is_refused(
    tmp_path, trigger, before, wait, after, predecessor, rule
):
    with pytest.raises(SystemExit) as refusal:
        compile_native(
            tmp_path,
            CHAIN,
            trigger=trigger,
            before=before,
            wait=wait,
            after=after,
            predecessor=predecessor,
        )

    message = str(refusal.value)
    assert "dependency-wait contract" in message, message
    assert rule in message, message
    assert not (tmp_path / "module" / cuda.MODULE_SO).exists()


#: `produce` of :data:`CHAIN` alone, a kernel another module launches.
PRODUCER = """
#include "hlse_pdl.h"

extern "C" __global__ void produce(const float* input, float* middle) {{
  {trigger}
  {before}
  {wait}
  {after}
  middle[threadIdx.x] = input[threadIdx.x];
}}
"""

#: `consume` of :data:`CHAIN` alone, launched directly after another
#: module's `produce`.
CONSUMER = """
#include "hlse_pdl.h"

extern "C" __global__ void consume(
    const float* __restrict__ record, const float* middle, float* output) {
  HLSE_PDL_UPSTREAM(produce, record);
  const float first = __ldg(record + threadIdx.x);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  output[threadIdx.x] = first + middle[threadIdx.x];
}
"""


#: The file each form of module the consumer is compiled into holds.
MODULE_FILES = {"native": cuda.MODULE_SO, "cubin": cuda.MODULE_CUBIN}


def compile_consumer(
    directory: pathlib.Path, form: str, **parts: str
) -> pathlib.Path:
    """Compile :data:`CONSUMER` into a module of ``form`` (``native`` or
    ``cubin``) that states :data:`PRODUCER` with ``parts`` as its
    predecessor's unit; the module's directory.
    """  # noqa: D205
    package = directory / "package"
    package.mkdir()
    consumer = package / "consume.cu"
    consumer.write_text(CONSUMER)
    producer = package / "produce.cu"
    producer.write_text(PRODUCER.format(**parts))

    output = directory / "module"
    output.mkdir()
    request = request_module.Request(
        kind="cuda",
        key="consume",
        module="build",
        kernel=None,
        fields={},
        package=package,
        output=output,
        target=TARGET,
        jobs=2,
        cache=directory / "pins",
        misses=directory / "misses",
        toolchain=TOOLCHAIN,
    )
    unit = cuda.Unit(source=consumer, standard="c++17")
    predecessors = [cuda.Unit(source=producer, standard="c++17")]
    if form == "native":
        cuda.native(request, [unit], predecessors=predecessors)
    else:
        signature = {"record": "*fp32", "middle": "*fp32", "output": "*fp32"}
        cuda.cubin(
            request,
            unit,
            cuda.Kernel("consume", 1, signature, shared=0, pdl=True),
            predecessors,
        )
    return output


@pytest.mark.parametrize("form", sorted(MODULE_FILES))
def test_a_read_ordered_by_another_modules_predecessor_is_built(tmp_path, form):
    output = compile_consumer(
        tmp_path,
        form,
        trigger="HLSE_PDL_TRIGGER_AFTER_WAIT();",
        before="",
        wait=WAIT,
        after=RELEASE,
    )

    assert (output / MODULE_FILES[form]).exists()


@pytest.mark.parametrize(
    ("trigger", "before", "rule"),
    [
        # The other module's predecessor releases before its wait.
        (
            "HLSE_PDL_TRIGGER_AFTER_WAIT();",
            RELEASE,
            "releases its dependents on a path that has not passed "
            "griddepcontrol.wait",
        ),
        # The other module's predecessor does not state its release.
        ("", "", "build defines no produce"),
    ],
)
@pytest.mark.parametrize("form", sorted(MODULE_FILES))
def test_a_read_another_modules_predecessor_does_not_order_is_refused(
    tmp_path, trigger, before, rule, form
):
    with pytest.raises(SystemExit) as refusal:
        compile_consumer(
            tmp_path,
            form,
            trigger=trigger,
            before=before,
            wait=WAIT,
            after=RELEASE,
        )

    message = str(refusal.value)
    assert "dependency-wait contract" in message, message
    assert rule in message, message
    assert not (tmp_path / "module" / cuda.METADATA).exists()
    assert not (tmp_path / "module" / cuda.MODULE_SO).exists()


def test_pdl_clear_caches_releases_indexed_text():
    """``pdl.clear_caches`` drops cached PTX and preprocessed indices."""
    from hlse_compile import pdl

    ptx = ".visible .entry sample(.param .u64 sample_param_0) { ret; }\n"
    source = "__global__ void sample(int* x) {}\n"
    pdl.entry(ptx, "sample")
    pdl.definition(source, "sample", 1)
    assert pdl._openings.cache_info().currsize > 0
    assert pdl._declared.cache_info().currsize > 0
    pdl.clear_caches()
    assert pdl._openings.cache_info().currsize == 0
    assert pdl._declared.cache_info().currsize == 0
