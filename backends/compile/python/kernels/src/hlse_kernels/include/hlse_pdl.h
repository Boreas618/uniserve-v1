// SPDX-License-Identifier: Apache-2.0

// The declaration a kernel launched with programmatic dependent launch makes of the pointers it reads before its
// `griddepcontrol.wait`.
//
// Such a kernel may start while the kernels before it in its stream still run, so before its wait it reads only
// memory no kernel of a step writes: model parameters and constant tables. It names those pointers once each,
// first in its body or directly before its wait:
//
//   HLSE_PDL_CONSTANT(weight);       // a pointer parameter
//   HLSE_PDL_CONSTANT(p, norm);      // a pointer field of a structure parameter passed by value
//   HLSE_PDL_CONSTANT(p, z[1].w);    // a field of a member array or nested structure
//
// The compile driver checks every such kernel's PTX against that declaration (`hlse_compile.pdl`): a read
// before the wait through any other pointer, any global write before the wait, and a read of any other pointer
// through the non-coherent path refuse the build. A 64-bit integer parameter or field that a constant pointer's
// address arithmetic uses before the wait is declared the same way: PTX does not tell it from a pointer, and its
// value addresses no step data either.
//
// The declaration emits only a PTX comment stating the parameter's name and, for a field, the field's byte offset
// (`// hlse.pdl.constant p 48;`); the check finds the parameter by its name in the kernel's definition. The
// comment is an `asm volatile` statement, which takes no operand the compiler computes but keeps its place among
// the kernel's other `asm volatile` statements: placed between two of them elsewhere, for example after a
// conditional one, it can change how the compiler arranges the code around it. First in the body (or first in a
// `__device__` function the kernel inlines at its start) it follows nothing, and directly before the wait it orders
// nothing the wait does not already order, so there the compiler generates the same code as without it.
//
// A kernel may also read before its wait what a launch two or more places before it in its stream
// produced, when its immediate predecessor releases its dependents only after its own wait: the
// predecessor's wait returns only once the launches before it have completed and their writes are
// visible, so its dependents start after them. The reading kernel names such a pointer, and its
// predecessor, once each, in the same places as a constant one:
//
//   HLSE_PDL_UPSTREAM(predecessor, record);     // a pointer parameter
//   HLSE_PDL_UPSTREAM(predecessor, p, record);  // a pointer field of a structure parameter
//
// and the predecessor, launched directly before it on its stream, states that it releases its
// dependents after its wait:
//
//   HLSE_PDL_TRIGGER_AFTER_WAIT();
//
// The check verifies the predecessor's statement on its PTX: every `griddepcontrol.launch_dependents`
// of it is reached only through a `griddepcontrol.wait` on every path from its entry. A module
// whose kernel names an upstream pointer is refused unless the module defines the named predecessor,
// or its build states the predecessor's unit as another module's, with each variant's definitions
// (`cuda.native`'s or `cuda.cubin`'s `predecessors`), and that verification holds. Which kernel the module's entry launches directly before which is
// the declaration's to state; the check does not read the host's launch order. The data an
// upstream pointer reaches is complete before the kernel starts, so the kernel may read it through
// any path, the non-coherent one included; it writes it no more than any other pointer before its
// wait.
//
// The compile driver puts this header's directory on the include path of every compile.

#pragma once

#include <cstddef>
#include <type_traits>

#define HLSE_PDL_CONSTANT_PARAMETER(parameter) asm volatile("// hlse.pdl.constant " #parameter ";")
#define HLSE_PDL_CONSTANT_FIELD(parameter, field)                 \
  asm volatile("// hlse.pdl.constant " #parameter " %0;" ::"n"( \
      offsetof(::std::remove_cv_t<::std::remove_reference_t<decltype(parameter)>>, field)))
#define HLSE_PDL_CONSTANT_SELECT(first, second, chosen, ...) chosen
#define HLSE_PDL_CONSTANT(...)                                                                      \
  HLSE_PDL_CONSTANT_SELECT(__VA_ARGS__, HLSE_PDL_CONSTANT_FIELD, HLSE_PDL_CONSTANT_PARAMETER, ) \
  (__VA_ARGS__)

#define HLSE_PDL_UPSTREAM_PARAMETER(predecessor, parameter) \
  asm volatile("// hlse.pdl.upstream " #parameter " after " #predecessor ";")
#define HLSE_PDL_UPSTREAM_FIELD(predecessor, parameter, field)                         \
  asm volatile("// hlse.pdl.upstream " #parameter " %0 after " #predecessor ";" ::"n"( \
      offsetof(::std::remove_cv_t<::std::remove_reference_t<decltype(parameter)>>, field)))
#define HLSE_PDL_UPSTREAM_SELECT(first, second, third, chosen, ...) chosen
#define HLSE_PDL_UPSTREAM(...)                                                                \
  HLSE_PDL_UPSTREAM_SELECT(__VA_ARGS__, HLSE_PDL_UPSTREAM_FIELD, HLSE_PDL_UPSTREAM_PARAMETER, ) \
  (__VA_ARGS__)
#define HLSE_PDL_TRIGGER_AFTER_WAIT() asm volatile("// hlse.pdl.trigger_after_wait;")
