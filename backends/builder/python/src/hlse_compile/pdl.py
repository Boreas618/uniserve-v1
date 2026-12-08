"""The dependency-wait contract of a kernel launched with programmatic
dependent launch, checked on the kernel's PTX.

A grid launched with programmatic dependent launch (PDL) may start while the
grids before it in its stream still run; what any of them writes becomes
visible to it only after its ``griddepcontrol.wait``. Every PDL kernel keeps
one contract (:func:`check` finds the instructions of its PTX entry that break
it):

1. before the wait, it loads global memory only through the pointers it
   declares constant: model parameters and constant tables, which no kernel of
   a step writes. An L2 prefetch (``prefetch``, ``cp.async.bulk.prefetch``)
   returns no data and may touch any pointer;
2. before the wait, it writes no global memory: no ``st``, ``atom``, ``red``,
   ``multimem`` store or reduction, no bulk copy into global memory, and no
   tensor-map write into global memory (``tensormap.cp_fenceproxy``,
   ``tensormap.replace`` of a global map);
3. after the wait, it reads every other pointer, which holds data the step
   produces, with ordinary coherent loads, never through the non-coherent
   read-only path (``ld.global.nc``, ``ldu``): that path may serve a line
   fetched before the predecessor's writes, and ``ptxas`` may move such a load
   above the wait.

A pointer may also hold data that a launch two or more places before the
kernel in its stream produced, when the kernel launched directly before it
releases its dependents (``griddepcontrol.launch_dependents``) only after its
own wait: that wait returns once the launches before it completed and their
writes are visible, so the kernel starts after them, and the data is complete
when it starts. The kernel declares such a pointer upstream in its source,
naming its predecessor (``HLSE_PDL_UPSTREAM(predecessor, parameter)``,
or ``(predecessor, parameter, field)``), and reads it as it reads a constant
one, before its wait or through any path; it writes it no more than any other
pointer before its wait. The predecessor states that it releases its
dependents after its wait (``HLSE_PDL_TRIGGER_AFTER_WAIT()``), and
:func:`released` verifies that on its PTX. The compile driver refuses a
module that declares an upstream pointer unless it defines the named
predecessor, or compiles another module's unit that does to PTX for the
check (``cuda.objects``), with a verified statement (``cuda.Ordering``).
Which kernel a module's entry launches directly before which is the
declaration's to state: the check does not read the host's launch order.

A kernel declares a pointer constant in its source, in its body, with
``HLSE_PDL_CONSTANT(parameter)`` for a pointer parameter or
``HLSE_PDL_CONSTANT(parameter, field)`` for a pointer field of a structure
parameter passed by value (``hlse_pdl.h``, on the include path of every
compile), first in the body or directly before the wait. The macro emits
only a PTX comment naming the parameter and, for a field, its byte offset
(``// hlse.pdl.constant p 48;``), which the assembler discards: the
declaration takes no operand the compiler computes, and in those places it
orders nothing, so the machine code is the same with or without it. The check
finds the parameter by its name, which the caller states (:func:`definition`
reads a native kernel's from its preprocessed source).

The analysis tracks the provenance of values: for each virtual register of
the entry, the parameter slots its value may derive from. A slot is a scalar
parameter, or an 8-byte-aligned field of a structure parameter passed by value
(``.param .align 8 .b8 k_param_0[256]``), named ``<parameter>+<offset>``. A
64-bit load of the parameter space gives its destination that slot, whether it
reads the parameter's symbol (``ld.param.u64 %rd1, [k_param_0+16]``) or an
address taken of it (``mov.b64 %rd2, k_param_0``, ``cvta.param``, constant
offsets added, then ``ld.param`` or a generic ``ld``); two 32-bit halves of one
slot joined by ``mov.b64 %rd, {lo, hi}`` give the slot too, and an address of a
parameter at an offset that is not constant gives every slot of it
(``<parameter>+*``). Any other instruction gives each of its destination
registers the union of its source registers' slots (``mov``, ``cvta``, ``add``,
``mad``, ``shl``, ``selp``, ...), iterated to a fixed point over the whole
entry, so values merged around loops and branches carry every definition's
slots. An access is judged by the slots of the registers in its address operand
(``[%rd7+16]``). A global or generic memory access whose address derives from a
pointer slot is an access of global memory; a ``.shared``, ``.local``,
``.const`` or parameter-space access is not.

The pointer slots are: a scalar parameter whose type the caller states is a
pointer; without stated types, every 64-bit scalar parameter, since PTX states
no pointer type (an ``extern "C"`` kernel's ``int64_t`` and a pointer are both
``.u64``); and every slot of a structure parameter, whose field types PTX does
not state. A 64-bit integer parameter or field that takes part in a constant
pointer's address arithmetic before the wait is declared with the same macro,
since its value addresses no step data either.

The analysis is deliberately narrow, and these are its limits:

- "Before the wait" is textual order: an instruction is before the wait when
  it precedes the entry's first ``griddepcontrol.wait`` in the PTX. That
  approximates "not dominated by the wait" for the straight-line prologues
  PDL kernels have; a wait inside a loop or under a branch that later code
  does not pass through is not modelled. An entry with no wait has every
  instruction before it.
- Provenance does not flow through memory other than the parameter space. A
  value loaded from global or shared memory carries no slot (an index read
  from a step buffer does not make the table it indexes step data), so a
  pointer stored to memory and loaded back is not followed, and predicate
  registers carry none (a predicate selects between operands; it is not an
  address).
- A non-inlined function (``.func``) that a call after the wait passes step
  data is checked with the call's arguments that derive from step-data slots
  as its step-data pointers: it reads them only through coherent loads, and
  passes them only to functions that do (rule 3); its writes and its other
  reads, all after the wait, break nothing. A call before the wait that
  passes step data, and a call whose callee the PTX does not define (an
  indirect or external call), are refused, since the callee's accesses are
  not seen.
- Copies through a tensor map (``cp.async.bulk.tensor``) are not checked:
  their global address is in the map, not in a register.
"""  # noqa: D205

from __future__ import annotations

import dataclasses
import functools
import re
from collections.abc import Mapping, Sequence

#: The PTX state spaces an access may name; an access naming none is generic.
SPACES = frozenset(
    {"global", "shared", "shared::cta", "shared::cluster", "local", "const"}
)

#: Opcodes, by their first component, that write no register: control flow,
#: synchronization and the dependency controls themselves.
NO_DESTINATION = frozenset(
    {
        "bra",
        "call",
        "ret",
        "exit",
        "trap",
        "bar",
        "barrier",
        "membar",
        "fence",
        "griddepcontrol",
    }
)

#: Opcodes, by their first component, whose destination is data read from
#: memory: only a load of the parameter space gives it a slot.
LOADS = frozenset({"ld", "ldu", "atom", "multimem"})

#: A virtual register (``%rd12``, ``%f3``), or a special register's base name
#: (``%tid``), which no instruction defines and so never carries a slot.
REGISTER = re.compile(r"%[A-Za-z_]\w*")

#: An instruction's guard predicate (``@%p3``, ``@!%p3``).
GUARD = re.compile(r"^@!?%\w+\s+")

#: A label (``$L__BB0_5:``).
LABEL = re.compile(r"^[\w$.]+:$")

#: A register declaration (``.reg .pred %p<66>``, ``.reg .b32 %r``).
DECLARATION = re.compile(r"^\.reg\s+\.(\w+)\s+(%\w+)")

#: The comment ``HLSE_PDL_CONSTANT`` emits: the parameter's name and, for
#: a field of a structure parameter, the field's byte offset.
DECLARED = re.compile(r"//\s*hlse\.pdl\.constant\s+(\w+)(?:\s+(\d+))?\s*;")

#: The comment ``HLSE_PDL_UPSTREAM`` emits: the parameter's name, a field's
#: byte offset, and the kernel launched directly before this one.
UPSTREAM = re.compile(
    r"//\s*hlse\.pdl\.upstream\s+(\w+)(?:\s+(\d+))?\s+after\s+(\w+)\s*;"
)

#: The comment ``HLSE_PDL_TRIGGER_AFTER_WAIT`` emits.
TRIGGER = re.compile(r"//\s*hlse\.pdl\.trigger_after_wait\s*;")

#: An address operand: its base (a register or a symbol) and constant offset.
ADDRESS = re.compile(r"^\[\s*([%\w$.]+)\s*(?:\+\s*(-?\d+))?\s*\]$")

#: An entry's opening in a PTX file: ``.visible .entry <name>(``.
ENTRY = re.compile(r"\.entry\s+([\w$]+)\s*\(")

#: The opening of an entry's or a function's definition or declaration:
#: ``.visible .entry <name>(``, ``.func (.param .b32 func_retval0) <name>(``,
#: whose `(` may stand on the next line.
OPENING = re.compile(r"\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)\s*(?:\(|$)")

#: A name followed by a parenthesized list: a declarator, an attribute or a
#: specifier's arguments.
DECLARATOR = re.compile(r"\b([A-Za-z_]\w*)\s*\(")

#: A preprocessor line marker: ``# 12 "kernels/a.cu"``.
LINE_MARKER = re.compile(r'# \d+ "([^"]*)"')

#: Two registers joined into one value: ``{%r1, %r2}``.
PAIR = re.compile(r"\{\s*(%\w+)\s*,\s*(%\w+)\s*\}")

#: An integer operand.
INTEGER = re.compile(r"-?\d+")


@dataclasses.dataclass(frozen=True)
class Violation:
    """One instruction of a kernel's PTX that breaks the contract."""

    #: The instruction's line in the PTX, from 1.
    line: int
    #: The instruction, as the PTX states it.
    instruction: str
    #: The slots its address may point into (:func:`check`): for a read or a
    #: call's argument, the step-data ones; for a write, every one, and none
    #: for an address no slot gives (rule 2 refuses every global write before
    #: the wait).
    parameters: tuple[str, ...]
    #: What the instruction does that the contract forbids.
    rule: str

    def __str__(self) -> str:
        stated = f"line {self.line}: `{self.instruction}` {self.rule}"
        if not self.parameters and self.rule.startswith("releases"):
            # A release reaches no memory: it names no parameter.
            return stated
        named = ", ".join(self.parameters) or "no pointer parameter"
        return f"{stated} ({named})"


@dataclasses.dataclass(frozen=True)
class Instruction:
    """One instruction of the entry's body."""

    line: int
    text: str
    #: The opcode's components: ``ld.global.nc.v4.u32`` is
    #: ``("ld", "global", "nc", "v4", "u32")``.
    opcode: tuple[str, ...]
    operands: tuple[str, ...]

    @property
    def spaces(self) -> list[str]:
        """The state spaces the opcode names, in its order."""
        return [part for part in self.opcode if part in SPACES]

    @property
    def width(self) -> int:
        """The bits of one element its type states, 0 when it states none."""
        found = re.fullmatch(r"[bsuf](\d+)", self.opcode[-1])
        return int(found.group(1)) if found else 0


@dataclasses.dataclass(frozen=True)
class Parameter:
    """One parameter of a PTX entry."""

    #: Its name in a violation: the caller's name for it, else ``#<index>``.
    name: str
    #: Its bytes when it is a structure passed by value, else ``None``.
    size: int | None
    #: Whether a scalar parameter is a pointer slot.
    pointer: bool

    def slot(self, offset: int | None) -> str:
        """The name of its slot at byte ``offset`` (``None``: every slot)."""
        if self.size is None:
            return self.name
        return f"{self.name}+{'*' if offset is None else offset - offset % 8}"

    def pointers(self) -> set[str]:
        """Its pointer slots."""
        if self.size is None:
            return {self.name} if self.pointer else set()
        return {self.slot(offset) for offset in range(0, self.size, 8)} | {
            self.slot(None)
        }


#: One fact of a register's provenance: ``("slot", name)``, the value of a
#: parameter slot; ``("address", index, offset)``, the address of parameter
#: ``index`` plus ``offset`` bytes (``None`` when not constant); ``("half",
#: index, offset)``, the 32 bits of parameter ``index`` at ``offset``.
Token = tuple


def entries(ptx: str) -> list[str]:
    """The names of the PTX's entries that wait on their predecessors (that
    state a ``griddepcontrol.wait``), in their order.
    """  # noqa: D205
    found = []
    openings = list(ENTRY.finditer(ptx))
    for index, opening in enumerate(openings):
        end = (
            openings[index + 1].start()
            if index + 1 < len(openings)
            else len(ptx)
        )
        if "griddepcontrol.wait" in ptx[opening.end() : end]:
            found.append(opening.group(1))
    return found


def check(
    ptx: str,
    name: str,
    types: Mapping[str, str] | None = None,
    source: str | None = None,
) -> list[Violation]:
    """The instructions of the PTX entry ``name`` that break the contract.

    ``types`` is the kernel's parameters in their order, each with its type as
    a module's signature spells one (a pointer's starts with ``*``): the PTX
    names the ``i``-th parameter ``<name>_param_<i>``, and the declarations
    and violations name it by its key. Without it, the parameters are named
    as the kernel's definition in ``source``, the unit's preprocessed device
    source, names them (:func:`definition`), and every 64-bit scalar
    parameter is a pointer slot; a parameter without a name is named
    ``#<index>``.

    The constant pointers are those the entry declares
    (``HLSE_PDL_CONSTANT``); a declaration that names no pointer slot of
    the kernel is itself a violation.

    Refuses (``SystemExit``) a PTX without the entry, or whose entry takes a
    different number of parameters than ``types`` states, since the
    parameters could then not be named.
    """
    header, body = entry(ptx, name)
    names = None
    if types is None and source is not None:
        found = definition(source, name, count(header, name))
        names = found.names if found is not None else None
    parameters = declare(header, name, types, names)
    pointers = set().union(*(parameter.pointers() for parameter in parameters))

    instructions, predicates, declared = parse(body)
    provenance = trace(instructions, predicates, name, parameters)

    def slots(register: str) -> set[str]:
        return {
            token[1]
            for token in provenance.get(register, ())
            if token[0] == "slot"
        }

    violations = []
    constant: set[str] = set()
    upstream: set[str] = set()
    labels = {parameter.name: parameter for parameter in parameters}
    for line, declared_name, offset, predecessor in declared:
        parameter = labels.get(declared_name)
        slot = None
        if parameter is not None and (offset is None) == (
            parameter.size is None
        ):
            slot = parameter.slot(offset)
        if slot not in pointers:
            stated = declared_name + ("" if offset is None else f" +{offset}")
            macro = (
                f"HLSE_PDL_CONSTANT({stated})"
                if predecessor is None
                else f"HLSE_PDL_UPSTREAM({predecessor}, {stated})"
            )
            violations.append(
                Violation(
                    line,
                    macro,
                    (),
                    "declares constant what is no pointer parameter or "
                    "pointer field of a structure parameter of the kernel",
                )
            )
            continue
        (constant if predecessor is None else upstream).add(slot)
    # An upstream pointer's data is complete before the kernel starts
    # (:func:`ordering`): it is read like a constant one, through any path,
    # but written like step data.
    step_data = pointers - constant
    unfinished = step_data - upstream

    def pointed(operand: str) -> set[str]:
        """The pointer slots an address operand may point into."""
        found = set()
        for register in REGISTER.findall(operand):
            found |= slots(register)
        return found & pointers

    def parameter_space(operand: str) -> bool:
        """Whether an address operand may address the parameter space."""
        return any(
            token[0] == "address"
            for register in REGISTER.findall(operand)
            for token in provenance.get(register, ())
        )

    waits = [
        index
        for index, instruction in enumerate(instructions)
        if instruction.opcode[:2] == ("griddepcontrol", "wait")
    ]
    wait = waits[0] if waits else len(instructions)

    seen: set[tuple[str, frozenset[int]]] = set()
    for index, instruction in enumerate(instructions):
        for kind, operand in accesses(instruction):
            reached = pointed(operand)

            # A generic access reaches global memory only through an address
            # a pointer slot gives; one that no slot gives may be a shared,
            # local or parameter address and is not judged.
            if not instruction.spaces and (
                not reached or parameter_space(operand)
            ):
                continue

            stepped = reached & (step_data if kind == "write" else unfinished)
            if kind == "argument" and stepped and index >= wait:
                found = passed(ptx, instructions, index, seen)
                if found is not None:
                    violations.extend(found)
                    continue
            rule = judge(kind, index < wait, bool(stepped))
            if rule is not None:
                named = reached if kind == "write" else stepped
                violations.append(
                    Violation(
                        instruction.line,
                        instruction.text,
                        tuple(sorted(named)),
                        rule,
                    )
                )
    return violations


def ordering(ptx: str, name: str) -> tuple[set[str], bool]:
    """The kernels the entry ``name`` names as its immediate predecessor
    (``HLSE_PDL_UPSTREAM``), and whether it states that it releases its
    own dependents only after its wait (``HLSE_PDL_TRIGGER_AFTER_WAIT``).
    """  # noqa: D205
    _, body = entry(ptx, name)
    predecessors = set()
    triggers = False
    for _, raw in body:
        _, _, comment = raw.partition("//")
        if not comment:
            continue
        marker = UPSTREAM.search("//" + comment)
        if marker:
            predecessors.add(marker.group(3))
        if TRIGGER.search("//" + comment):
            triggers = True
    return predecessors, triggers


def released(ptx: str, name: str) -> list[Violation]:
    """The ``griddepcontrol.launch_dependents`` of the entry ``name`` that a
    path from its start reaches without passing a ``griddepcontrol.wait``: an
    entry that states it releases its dependents after its wait
    (:func:`ordering`) and has any breaks that statement, as does one with no
    unguarded wait at all.

    The paths are the entry's control flow: its labels, its branches
    (``bra``, guarded or not), and ``ret``, ``exit`` and ``trap``, which end
    a path. A wait counts only unguarded (a guarded one may not execute); an
    indirect branch (``brx.idx``) may reach every label. The analysis is a
    must-analysis to a fixed point: a release is accepted only when every
    path to it, around loops included, passes a wait. Which paths a thread
    takes at run time (its warp's role) is not modelled, so a path no thread
    takes is still a path; that can refuse a kernel, never accept one.

    A grid's block that exits without releasing releases at its exit, which
    this check does not hold to a wait: the statement covers the releases the
    kernel makes, and its blocks are expected to wait before they exit, as a
    warp-specialized kernel's roles each do.
    """  # noqa: D205
    _, body = entry(ptx, name)
    instructions, _, _ = parse(body)
    labels = {
        line: raw.split("//", 1)[0].strip()[:-1]
        for line, raw in body
        if LABEL.match(raw.split("//", 1)[0].strip())
    }

    # The body in textual order: a label (`str`) or an instruction.
    events: list[str | Instruction] = []
    by_line: dict[int, list[Instruction]] = {}
    for instruction in instructions:
        by_line.setdefault(instruction.line, []).append(instruction)
    for line, _ in body:
        if line in labels:
            events.append(labels[line])
        events.extend(by_line.get(line, ()))

    # Whether every path to a point passed a wait: `None` while no path is
    # known to reach it, then `True` until a path without a wait reaches it.
    def meet(first: bool | None, second: bool | None) -> bool | None:
        if first is None:
            return second
        if second is None:
            return first
        return first and second

    entering: dict[str, bool | None] = dict.fromkeys(labels.values())
    violations: list[Violation] = []
    waits = 0
    changed = True
    while changed:
        changed = False
        violations = []
        waits = 0
        current: bool | None = False

        def reach(label: str, state: bool | None) -> None:
            nonlocal changed
            if label not in entering:
                return
            merged = meet(entering[label], state)
            if merged != entering[label]:
                entering[label] = merged
                changed = True

        for event in events:
            if isinstance(event, str):
                current = meet(current, entering[event])
                continue
            guarded = GUARD.match(event.text) is not None
            operation = event.opcode[:2]
            if operation == ("griddepcontrol", "launch_dependents"):
                if current is False:
                    violations.append(
                        Violation(
                            event.line,
                            event.text,
                            (),
                            "releases its dependents on a path that has not "
                            "passed griddepcontrol.wait",
                        )
                    )
            elif operation == ("griddepcontrol", "wait") and not guarded:
                waits += 1
                if current is not None:
                    current = True
            elif event.opcode[0] == "bra":
                reach(event.operands[0], current)
                if not guarded:
                    current = None
            elif event.opcode[0] == "brx":
                for label in entering:
                    reach(label, current)
                if not guarded:
                    current = None
            elif event.opcode[0] in ("ret", "exit", "trap") and not guarded:
                current = None
    if waits == 0:
        violations.append(
            Violation(
                0,
                "HLSE_PDL_TRIGGER_AFTER_WAIT()",
                (),
                "states it releases its dependents after its wait, but has "
                "no unguarded griddepcontrol.wait",
            )
        )
    return violations


def passed(
    ptx: str,
    instructions: list[Instruction],
    index: int,
    seen: set[tuple[str, frozenset[int]]],
) -> list[Violation] | None:
    """The violations of the function that the call whose argument the
    ``st.param`` ``instructions[index]`` stores step data into reaches through
    that argument (:func:`called`), or ``None`` when the PTX names no callee
    it defines for it: an indirect call, or an external function.
    """  # noqa: D205
    address = ADDRESS.match(instructions[index].operands[0].strip())
    call = next(
        (
            later
            for later in instructions[index + 1 :]
            if later.opcode[0] == "call"
        ),
        None,
    )
    if address is None or call is None:
        return None

    # `call.uni (retval0), callee, (param0, param1)`: the callee is the first
    # operand that is a symbol, and its argument list the operand after it.
    position = next(
        (
            at
            for at, operand in enumerate(call.operands)
            if re.fullmatch(r"[A-Za-z_$][\w$]*", operand.strip())
        ),
        None,
    )
    if position is None or position + 1 >= len(call.operands):
        return None
    callee = call.operands[position].strip()
    arguments = [
        argument.strip()
        for argument in call.operands[position + 1].strip("() \t").split(",")
    ]
    if address.group(1) not in arguments:
        return None
    try:
        return called(ptx, callee, {arguments.index(address.group(1))}, seen)
    except SystemExit:
        return None


def called(
    ptx: str,
    name: str,
    stepped: set[int],
    seen: set[tuple[str, frozenset[int]]],
) -> list[Violation]:
    """The instructions of the function ``name``, called after the wait with
    step data in its parameters ``stepped``, that break rule 3: a
    non-coherent read of step data, or step data passed on to a function the
    PTX does not define. ``seen`` holds the functions and step-data
    parameters already checked, so a recursion ends.

    Refuses (``SystemExit``) a PTX that defines no function ``name``.
    """  # noqa: D205
    key = (name, frozenset(stepped))
    if key in seen:
        return []
    seen.add(key)

    header, body = entry(ptx, name, "func")
    parameters = declare(header, name, None, None)
    step_data = set().union(
        *(parameters[index].pointers() for index in stepped)
    ) | {parameters[index].slot(None) for index in stepped}
    instructions, predicates, _ = parse(body)
    provenance = trace(instructions, predicates, name, parameters)

    violations = []
    for index, instruction in enumerate(instructions):
        for kind, operand in accesses(instruction):
            reached = {
                token[1]
                for register in REGISTER.findall(operand)
                for token in provenance.get(register, ())
                if token[0] == "slot"
            } & step_data
            if not reached:
                continue
            if kind == "argument":
                found = passed(ptx, instructions, index, seen)
                if found is not None:
                    violations.extend(found)
                    continue
            rule = judge(kind, False, True)
            if rule is not None:
                violations.append(
                    Violation(
                        instruction.line,
                        instruction.text,
                        tuple(sorted(reached)),
                        f"{rule}, in {name}",
                    )
                )
    return violations


def count(header: str, name: str) -> int:
    """The parameters the entry ``name`` whose parameter list is ``header``
    takes.
    """  # noqa: D205
    return len(re.findall(rf"\b{re.escape(name)}_param_\d+\b", header))


def defined_in(ptx: str, name: str, source: str) -> str | None:
    """The file the kernel of the PTX entry ``name`` is defined in, as the
    unit's preprocessed device source ``source`` names it, or ``None`` when it
    states no single definition of it (:func:`definition`).
    """  # noqa: D205
    header, _ = entry(ptx, name)
    found = definition(source, name, count(header, name))
    return found.file if found is not None else None


def symbol(text: str, name: str) -> int | None:
    """The index of the parameter of entry ``name`` whose symbol ``text`` is,
    or ``None``.
    """  # noqa: D205
    prefix = f"{name}_param_"
    if text.startswith(prefix) and text[len(prefix) :].isdigit():
        return int(text[len(prefix) :])
    return None


def declare(
    header: str,
    name: str,
    types: Mapping[str, str] | None,
    names: Sequence[str | None] | None,
) -> list[Parameter]:
    """The entry's parameters, from its parameter list and the caller's
    ``types`` or ``names`` (:func:`check`).
    """  # noqa: D205
    declared = re.findall(
        rf"\.param\s+([^,)]*?)\s*\b{re.escape(name)}_param_(\d+)"
        r"(?:\s*\[\s*(\d+)\s*\])?",
        header,
    )
    stated = list(types) if types is not None else names
    if stated is not None and len(declared) != len(stated):
        raise SystemExit(
            f"the PTX entry {name} takes {len(declared)} parameters; its "
            f"signature states {len(stated)}"
        )

    parameters = []
    for position, (kind, index, size) in enumerate(declared):
        if int(index) != position:
            raise SystemExit(
                f"the PTX entry {name} declares its parameters out of order"
            )
        wide = bool(re.search(r"\.[bsu]64\b", kind))
        label = (stated[position] if stated else None) or f"#{position}"
        pointer = wide and (types is None or types[label].startswith("*"))
        parameters.append(
            Parameter(label, int(size) if size else None, pointer)
        )
    return parameters


def judge(kind: str, before: bool, stepped: bool) -> str | None:
    """The rule an access breaks, or ``None``: an access of ``kind``
    (:func:`accesses`), ``before`` the wait or not, whose address may point
    into step data (a pointer slot not declared constant) or not.
    """  # noqa: D205
    if kind == "write":
        return (
            "writes global memory before griddepcontrol.wait"
            if before
            else None
        )
    if not stepped:
        return None
    if kind == "argument":
        return (
            "passes step data to a non-inlined function, whose accesses this "
            "check does not see"
        )
    if before:
        return "reads step data before griddepcontrol.wait"
    if kind == "non-coherent read":
        return "reads step data through the non-coherent read-only path"
    return None


@functools.lru_cache(maxsize=4)
def _openings(ptx: str) -> tuple[list[str], dict[tuple[str, str], list[int]]]:
    """The PTX's lines, and the lines that open each entry's and function's
    definitions and declarations, by kind and name: indexed once per PTX, as
    every kernel of a unit is checked against the same text.
    """  # noqa: D205
    lines = ptx.splitlines()
    openings: dict[tuple[str, str], list[int]] = {}
    for index, line in enumerate(lines):
        if ".entry" not in line and ".func" not in line:
            continue
        found = OPENING.search(line)
        if found is not None:
            openings.setdefault((found.group(1), found.group(2)), []).append(
                index
            )
    return lines, openings


def entry(
    ptx: str, name: str, kind: str = "entry"
) -> tuple[str, list[tuple[int, str]]]:
    """The parameter list of the entry ``name`` (of the function ``name``,
    for ``kind`` ``"func"``) in ``ptx``, and its body's lines, comments
    included, with their numbers from 1.
    """  # noqa: D205
    lines, openings = _openings(ptx)

    # A function states its return value's list before its name, and may be
    # declared before its definition: the definition's parameter list is
    # followed by its body's `{`, a declaration's by `;`.
    for start in openings.get((kind, name), []):
        found = OPENING.search(lines[start])
        assert found is not None

        # The parameter list closes with the first `)` after the name; the
        # body is the brace block after it, whose inner blocks (inline
        # assembly, a call's argument block) are balanced.
        close = start
        rest = lines[start][found.end() :]
        while ")" not in rest and close + 1 < len(lines):
            close += 1
            rest = lines[close]
        after = rest.split(")", 1)[1] if ")" in rest else ""
        following = next(
            (
                text.strip()
                for text in [after, *lines[close + 1 : close + 3]]
                if text.strip()
            ),
            "",
        )
        if not following.startswith(";"):
            break
    else:
        raise SystemExit(f"the PTX has no {kind} {name}")

    header = "\n".join(lines[start : close + 1])
    body = []
    depth = 0
    for index in range(close + 1, len(lines)):
        body.append((index + 1, lines[index]))
        text = lines[index].split("//", 1)[0]
        depth += text.count("{") - text.count("}")
        if depth == 0 and "}" in text:
            break
    return header, body


def parse(
    body: list[tuple[int, str]],
) -> tuple[
    list[Instruction], set[str], list[tuple[int, str, int | None, str | None]]
]:
    """The body's instructions in textual order, the names of its predicate
    registers, and its declarations, each as its line, the parameter's name,
    a field's offset and, for an upstream pointer, the predecessor it names
    (``None`` for a constant one).

    A line may hold several instructions (inline assembly's
    ``{ cvt.f32.bf16 %f1, %rs1;}``), and an instruction may span several
    lines (a call states its callee and each argument on a line of its own);
    an instruction's line is the one it starts on. Block braces, labels and
    directives other than register declarations are skipped.
    """  # noqa: D205
    instructions = []
    predicates = set()
    declared = []
    pending = ""
    start = 0
    for line, raw in body:
        text, _, comment = raw.partition("//")
        if comment:
            marker = DECLARED.search("//" + comment)
            if marker:
                offset = marker.group(2)
                declared.append(
                    (
                        line,
                        marker.group(1),
                        None if offset is None else int(offset),
                        None,
                    )
                )
            marker = UPSTREAM.search("//" + comment)
            if marker:
                offset = marker.group(2)
                declared.append(
                    (
                        line,
                        marker.group(1),
                        None if offset is None else int(offset),
                        marker.group(3),
                    )
                )

        # A label, and a directive without a `;` (`.loc`), stand alone on
        # their line.
        if not pending.strip() and (
            LABEL.match(text.strip())
            or (text.strip().startswith(".") and ";" not in text)
        ):
            continue
        if not pending.strip():
            start = line
        pieces = (pending + " " + text).split(";")
        pending = pieces.pop()
        # What follows a line's last `;` continues on the next line, unless
        # it is only the braces that close or open a block.
        if not pending.strip("{} \t"):
            pending = ""

        for position, piece in enumerate(pieces):
            # An inline-assembly or call block opens with `{` before its
            # first instruction and closes with `}` after its last.
            statement = piece.strip().lstrip("{}").strip()
            if not statement or LABEL.match(statement):
                continue
            if statement.startswith("."):
                declaration = DECLARATION.match(statement)
                if declaration and declaration.group(1) == "pred":
                    predicates.add(declaration.group(2))
                continue
            unguarded = GUARD.sub("", statement)
            opcode, _, rest = unguarded.partition(" ")
            instructions.append(
                Instruction(
                    line=start if position == 0 else line,
                    text=" ".join(statement.split()),
                    opcode=tuple(opcode.split(".")),
                    operands=tuple(split(rest)),
                )
            )
    return instructions, predicates, declared


def split(operands: str) -> list[str]:
    """An instruction's operands, split at the commas outside braces,
    brackets and parentheses.
    """  # noqa: D205
    parts = []
    depth = 0
    current = []
    for character in operands:
        if character in "{[(":
            depth += 1
        elif character in "}])":
            depth -= 1
        if character == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(character)
    if "".join(current).strip():
        parts.append("".join(current).strip())
    return parts


@dataclasses.dataclass(frozen=True)
class Flow:
    """What one instruction that writes registers gives them, stated once
    for the fixed point (:func:`trace`).
    """  # noqa: D205

    destinations: tuple[str, ...]
    #: For a load of the parameter space: the address's base, a parameter's
    #: index or a register, its constant offset, and the element's bits.
    load: tuple[int | str, int, int] | None
    #: For any other instruction: the registers it reads.
    sources: tuple[str, ...] = ()
    #: How it moves a parameter's address: ``"keep"`` (``mov``, ``cvta``),
    #: a constant ``int`` offset (``add``, ``sub`` of an integer), or ``None``
    #: (any other arithmetic, which leaves the offset unknown).
    move: str | int | None = None
    #: The parameter whose address a ``mov`` of its symbol takes.
    taken: int | None = None
    #: The two registers a ``mov.b64 %rd, {lo, hi}`` joins.
    pair: tuple[str, str] | None = None
    #: Whether it copies 32 bits (``mov.b32``), keeping a slot's half.
    copy: bool = False


def flows(
    instructions: list[Instruction], predicates: set[str], name: str
) -> list[Flow]:
    """The flows of the instructions that write registers.

    A predicate register is named by its declaration's base name followed by
    digits (``%p3`` of ``.reg .pred %p<66>``); it carries nothing, so no flow
    names it.
    """

    def registers(operand: str) -> tuple[str, ...]:
        return tuple(
            register
            for register in REGISTER.findall(operand)
            if register.rstrip("0123456789") not in predicates
        )

    found = []
    for instruction in instructions:
        root = instruction.opcode[0]
        operands = instruction.operands
        if root in NO_DESTINATION or not operands or operands[0][:1] == "[":
            continue
        destinations = registers(operands[0])
        sources = operands[1:]

        if root in LOADS:
            # A load gives its destination the data it reads, which is a
            # slot only when it reads the parameter space, through the
            # parameter's symbol or an address taken of it.
            if root not in ("ld", "ldu"):
                continue
            address = ADDRESS.match(sources[0].strip()) if sources else None
            if address is None:
                continue
            index = symbol(address.group(1), name)
            base = index if index is not None else address.group(1)
            offset = int(address.group(2) or 0)
            found.append(Flow(destinations, (base, offset, instruction.width)))
            continue

        integers = [int(one) for one in sources if INTEGER.fullmatch(one)]
        if root in ("mov", "cvta"):
            move: str | int | None = "keep"
        elif root in ("add", "sub") and len(integers) == 1:
            move = integers[0] if root == "add" else -integers[0]
        else:
            move = None
        taken = (
            symbol(sources[0].strip(), name)
            if root == "mov" and len(sources) == 1
            else None
        )
        pair = (
            PAIR.fullmatch(sources[0].strip())
            if root == "mov" and len(sources) == 1
            else None
        )
        found.append(
            Flow(
                destinations,
                None,
                tuple(r for one in sources for r in registers(one)),
                move,
                taken,
                (pair.group(1), pair.group(2)) if pair else None,
                root == "mov" and instruction.width == 32 and pair is None,
            )
        )
    return found


def trace(
    instructions: list[Instruction],
    predicates: set[str],
    name: str,
    parameters: list[Parameter],
) -> dict[str, set[Token]]:
    """Each register's provenance (:data:`Token`), at the fixed point.

    ``instructions`` are the body of the entry ``name``, whose parameters are
    ``parameters``; a predicate register (of ``predicates``) carries nothing.
    """
    provenance: dict[str, set[Token]] = {}
    empty: set[Token] = set()

    def loaded(flow: Flow) -> set[Token] | list[set[Token]]:
        """What a load gives each of its destinations."""
        assert flow.load is not None
        base, offset, width = flow.load
        if isinstance(base, int):
            bases = [(base, offset)]
        else:
            bases = [
                (token[1], None if token[2] is None else token[2] + offset)
                for token in provenance.get(base, empty)
                if token[0] == "address"
            ]
        given: list[set[Token]] = [set() for _ in flow.destinations]
        for index, at in bases:
            parameter = parameters[index]
            for position, tokens in enumerate(given):
                if at is None:
                    tokens.add(("slot", parameter.slot(None)))
                elif width == 64:
                    tokens.add(("slot", parameter.slot(at + position * 8)))
                elif width == 32:
                    tokens.add(("half", index, at + position * 4))
        return given

    def flowed(flow: Flow) -> set[Token]:
        """What any other instruction gives each of its destinations."""
        tokens: set[Token] = set()
        if flow.taken is not None:
            tokens.add(("address", flow.taken, 0))
        for register in flow.sources:
            for token in provenance.get(register, empty):
                kind = token[0]
                if kind == "slot":
                    tokens.add(token)
                elif kind == "address":
                    # A parameter's address moved by a constant keeps a known
                    # offset; any other arithmetic loses it.
                    offset = token[2]
                    if flow.move is None or offset is None:
                        offset = None
                    elif flow.move != "keep":
                        offset += flow.move
                    tokens.add(("address", token[1], offset))
                elif flow.copy:
                    tokens.add(token)
        if flow.pair is not None:
            low, high = flow.pair
            for token in provenance.get(low, empty):
                if token[0] != "half" or token[2] % 8:
                    continue
                if ("half", token[1], token[2] + 4) in provenance.get(
                    high, empty
                ):
                    tokens.add(("slot", parameters[token[1]].slot(token[2])))
        return tokens

    every = flows(instructions, predicates, name)
    changed = True
    while changed:
        changed = False
        for flow in every:
            if flow.load is not None:
                given = loaded(flow)
            else:
                given = [flowed(flow)] * len(flow.destinations)
            for destination, tokens in zip(
                flow.destinations, given, strict=True
            ):
                if not tokens:
                    continue
                known = provenance.setdefault(destination, set())
                if not tokens <= known:
                    known |= tokens
                    changed = True
    return provenance


def accesses(instruction: Instruction) -> list[tuple[str, str]]:
    """The global or generic memory accesses of one instruction, each as its
    kind and its address operand.

    The kinds are ``read``, ``non-coherent read``, ``write`` and ``argument``
    (a value stored into a non-inlined call's parameter). A ``.shared``,
    ``.local``, ``.const`` or parameter-space load, a prefetch, and a
    tensor-map copy are none.
    """  # noqa: D205
    opcode = instruction.opcode
    operands = instruction.operands
    root = opcode[0]
    spaces = instruction.spaces
    global_or_generic = not spaces or spaces[0] == "global"

    if root in ("ld", "ldu"):
        if "param" in opcode or not global_or_generic:
            return []
        coherent = root == "ld" and "nc" not in opcode
        return [("read" if coherent else "non-coherent read", operands[1])]
    if root == "st":
        if "param" in opcode:
            return [("argument", operands[1])]
        return [("write", operands[0])] if global_or_generic else []
    if root == "atom":
        return [("write", operands[1])] if global_or_generic else []
    if root == "red":
        return [("write", operands[0])] if global_or_generic else []
    if root == "multimem":
        # Multicast addresses are global: `ld_reduce` reads, `st` and `red`
        # write.
        if opcode[1] == "ld_reduce":
            return [("read", operands[1])]
        return [("write", operands[0])]
    if root in ("cp", "tensormap"):
        if "tensor" in opcode or "prefetch" in opcode:
            return []
        # A copy, and a tensor map's copy or edit, names its destination's
        # state space, then its source's, if it has one.
        found = []
        if spaces and spaces[0] == "global":
            found.append(("write", operands[0]))
        if len(spaces) >= 2 and spaces[1] == "global":
            found.append(("read", operands[1]))
        return found
    return []


def unqualified(symbol: str) -> str | None:
    """The unqualified name of the function an entry's symbol names: the
    symbol itself for an ``extern "C"`` kernel, else the last name of its
    Itanium-mangled nested name (``_ZN3gdn9k_combineILi1EEEvNS_8CombinePE``:
    ``k_combine``), template arguments left out; ``None`` for a mangled
    symbol it cannot read.
    """  # noqa: D205
    if not symbol.startswith("_Z"):
        return symbol
    text = symbol[2:]
    position = 0
    nested = text.startswith("N")
    if nested:
        position = 1
        while position < len(text) and text[position] in "rVKRO":
            position += 1
    last = None
    depth = 0
    while position < len(text):
        character = text[position]
        if character.isdigit():
            end = position
            while end < len(text) and text[end].isdigit():
                end += 1
            length = int(text[position:end])
            if depth == 0:
                last = text[end : end + length]
            position = end + length
            if depth == 0 and not nested:
                # An unscoped name is one name, whatever follows it.
                return last
            continue
        if character == "L":
            # A literal template argument (`Li1E`, `Lb0E`): its digits are a
            # value, not a name's length.
            position = text.find("E", position) + 1 or len(text)
            continue
        if character in "INX":
            depth += 1
        elif character == "E":
            if depth == 0:
                return last
            depth -= 1
        position += 1
    return last if not nested else None


@dataclasses.dataclass(frozen=True)
class Definition:
    """Where a kernel is defined in a unit's preprocessed device source."""

    #: Its parameters' names, ``None`` for an unnamed one.
    names: tuple[str | None, ...]
    #: The file its definition is in, as the preprocessor's line markers name
    #: it, or ``None`` when they name none.
    file: str | None


def definition(source: str, kernel: str, count: int) -> Definition | None:
    """The definition of the kernel of the entry symbol ``kernel`` in
    ``source``, a translation unit's preprocessed device source, or ``None``
    when no definition there takes ``count`` parameters or its definitions
    differ in their parameters' names.

    Its definitions are the ``__global__`` functions of its unqualified name
    (:func:`unqualified`; template instances share their template's names).
    """  # noqa: D205
    base = unqualified(kernel)
    if base is None:
        return None

    found: list[Definition] = []
    for name, end in _declared(source).get(base, []):
        close = _closing(source, end - 1)
        text = source[end:close].strip()
        parts = [] if text in ("", "void") else _parameters(text)
        if len(parts) != count:
            continue

        # The preprocessor's last line marker before it (`# 12 "file"`)
        # names the file it is in.
        marker = source.rfind("\n# ", 0, name)
        named = LINE_MARKER.match(source, marker + 1) if marker >= 0 else None
        found.append(
            Definition(
                tuple(_parameter_name(part) for part in parts),
                named.group(1) if named else None,
            )
        )

    complete = [one for one in found if None not in one.names] or found
    if not complete or any(one.names != complete[0].names for one in complete):
        return None
    return complete[0]


@functools.lru_cache(maxsize=4)
def _declared(source: str) -> dict[str, list[tuple[int, int]]]:
    """The names a ``__global__`` declaration of ``source`` declares, each
    with the offsets of its name and of the end of its `(`: indexed once per
    source, as every kernel of a unit is looked up in the same text.

    A kernel's declaration states ``__global__`` (preprocessed:
    ``__attribute__((global))``) in its specifiers, so its name is the one
    before the first parameter list that follows the specifier before the
    declaration's end (``;``) or its body (``{``).
    """  # noqa: D205
    declared: dict[str, list[tuple[int, int]]] = {}
    for specifier in re.finditer(r"\(\(global\)\)|__global__", source):
        ends = [
            at
            for at in (source.find(one, specifier.end()) for one in ";{")
            if at >= 0
        ]
        limit = min(ends) if ends else len(source)
        for match in DECLARATOR.finditer(source, specifier.end(), limit):
            declared.setdefault(match.group(1), []).append(
                (match.start(1), match.end())
            )
    return declared


def clear_caches() -> None:
    """Release cached PTX and preprocessed source indices after unit checks."""
    _openings.cache_clear()
    _declared.cache_clear()


def _parameters(text: str) -> list[str]:
    """A parameter list's declarations, split at the commas outside
    brackets, parentheses and template argument lists.
    """  # noqa: D205
    parts = []
    depth = 0
    current = []
    for character in text:
        if character in "([{<":
            depth += 1
        elif character in ")]}>":
            depth -= 1
        if character == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(character)
    parts.append("".join(current).strip())
    return parts


def _closing(text: str, opening: int) -> int:
    """The index of the parenthesis that closes ``text[opening]``."""
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return len(text)


def _parameter_name(declaration: str) -> str | None:
    """The name one parameter declaration states, or ``None``."""
    text = re.sub(r"__attribute__\s*\(\(.*?\)\)", " ", declaration)
    text = text.split("=", 1)[0]
    text = re.sub(r"\[[^\]]*\]\s*$", "", text.strip()).strip()
    tokens = re.findall(r"[A-Za-z_]\w*|[*&>]", text)
    if len(tokens) < 2 or not re.fullmatch(r"[A-Za-z_]\w*", tokens[-1]):
        return None
    return tokens[-1]
