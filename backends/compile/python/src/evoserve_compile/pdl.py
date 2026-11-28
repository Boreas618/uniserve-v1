"""The dependency-wait contract of a kernel launched with programmatic
dependent launch, checked on the kernel's PTX.

A grid launched with programmatic dependent launch (PDL) may start while the
grids before it in its stream still run; what any of them writes becomes
visible to it only after its ``griddepcontrol.wait``. Every PDL kernel keeps
one contract (:func:`check` finds the instructions of its PTX entry that break
it):

1. before the wait, it loads global memory only through the pointer
   parameters it declares constant: model parameters and constant tables,
   which no kernel of a step writes
   (:attr:`evoserve_compile.cuda.Kernel.constant`). An L2 prefetch
   (``prefetch``, ``cp.async.bulk.prefetch``) returns no data and may touch
   any parameter;
2. before the wait, it writes no global memory: no ``st``, ``atom``, ``red``,
   ``multimem`` store or reduction, no bulk copy into global memory, and no
   tensor-map write into global memory (``tensormap.cp_fenceproxy``,
   ``tensormap.replace`` of a global map);
3. after the wait, it reads the other pointer parameters, which hold data the
   step produces, with ordinary coherent loads, never through the
   non-coherent read-only path (``ld.global.nc``, ``ldu``): that path may
   serve a line fetched before the predecessor's writes, and ``ptxas`` may
   move such a load above the wait.

The analysis tracks the provenance of addresses: for each virtual register of
the entry, the pointer parameters its value may point into. Loading a pointer
parameter (``ld.param``, or ``mov`` of the parameter's symbol) gives the
register that parameter; any other instruction gives each of its destination
registers the union of its source registers' parameters (``mov``, ``cvta``,
``add``, ``mad``, ``mul``, ``shl``, ``selp``, ...), iterated to a fixed point
over the whole entry, so values merged around loops and branches carry every
definition's parameters. An access is judged by the parameters of the
registers in its address operand (``[%rd7+16]``). A global or generic memory
access whose address derives from a pointer parameter is an access of global
memory; a ``.shared``, ``.local`` or ``.const`` access is not.

The analysis is deliberately narrow, and these are its limits:

- "Before the wait" is textual order: an instruction is before the wait when
  it precedes the entry's first ``griddepcontrol.wait`` in the PTX. That
  approximates "not dominated by the wait" for the straight-line prologues
  PDL kernels have; a wait inside a loop or under a branch that later code
  does not pass through is not modelled. An entry with no wait has every
  instruction before it.
- Provenance does not flow through memory. A value loaded from memory carries
  no parameter (an index read from a step buffer does not make the table it
  indexes step data), so a pointer stored to memory and loaded back is not
  followed, and predicate registers carry none (a predicate selects between
  operands; it is not an address).
- A non-inlined function is not analysed. Passing a register that derives
  from a non-constant pointer parameter to a call (``st.param`` of a call's
  argument) anywhere in the entry is refused, since the callee's accesses,
  before or after the wait, are not seen.
- Copies through a tensor map (``cp.async.bulk.tensor``) are not checked:
  their global address is in the map, not in a register.
"""  # noqa: D205

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Collection, Mapping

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

#: A virtual register (``%rd12``, ``%f3``), or a special register's base name
#: (``%tid``), which no instruction defines and so never carries a parameter.
REGISTER = re.compile(r"%[A-Za-z_]\w*")

#: An instruction's guard predicate (``@%p3``, ``@!%p3``).
GUARD = re.compile(r"^@!?%\w+\s+")

#: A label (``$L__BB0_5:``).
LABEL = re.compile(r"^[\w$.]+:$")

#: A register declaration (``.reg .pred %p<66>``, ``.reg .b32 %r``).
DECLARATION = re.compile(r"^\.reg\s+\.(\w+)\s+(%\w+)")


@dataclasses.dataclass(frozen=True)
class Violation:
    """One instruction of a kernel's PTX that breaks the contract."""

    #: The instruction's line in the PTX, from 1.
    line: int
    #: The instruction, as the PTX states it.
    instruction: str
    #: The pointer parameters its address may point into, by their signature
    #: names: for a read or a call's argument, the non-constant ones; for a
    #: write, every one, and none for an address no parameter gives (rule 2
    #: refuses every global write before the wait).
    parameters: tuple[str, ...]
    #: What the instruction does that the contract forbids.
    rule: str

    def __str__(self) -> str:
        named = ", ".join(self.parameters) or "no pointer parameter"
        return f"line {self.line}: `{self.instruction}` {self.rule} ({named})"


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


def check(
    ptx: str,
    name: str,
    signature: Mapping[str, str],
    constant: Collection[str],
) -> list[Violation]:
    """The instructions of the PTX entry ``name`` that break the contract.

    ``signature`` is the kernel's parameters in their order, each with its
    type as a module's signature spells one (a pointer's starts with ``*``):
    the PTX names the ``i``-th parameter ``<name>_param_<i>``. ``constant``
    are the pointer parameters the kernel may read before its wait.

    Refuses (``SystemExit``) a PTX without the entry, or whose entry takes a
    different number of parameters than ``signature`` states, since the
    parameters could then not be named.
    """
    lines = ptx.splitlines()
    header, body = entry(lines, name)
    declared = len(re.findall(rf"\b{re.escape(name)}_param_\d+\b", header))
    if declared != len(signature):
        raise SystemExit(
            f"the PTX entry {name} takes {declared} parameters; its signature "
            f"states {len(signature)}"
        )

    names = list(signature)
    pointers = {
        index
        for index, parameter in enumerate(names)
        if signature[parameter].startswith("*")
    }
    step_data = {
        names[index] for index in pointers if names[index] not in constant
    }
    symbol = re.compile(rf"\b{re.escape(name)}_param_(\d+)\b")

    def parameters_named(text: str) -> set[str]:
        """The pointer parameters whose symbols ``text`` names."""
        return {
            names[int(index)]
            for index in symbol.findall(text)
            if int(index) in pointers
        }

    instructions, predicates = parse(body)
    provenance = trace(instructions, predicates, parameters_named)

    def pointed(operand: str) -> set[str]:
        """The pointer parameters an address operand may point into."""
        found = parameters_named(operand)
        for register in REGISTER.findall(operand):
            found |= provenance.get(register, set())
        return found

    waits = [
        index
        for index, instruction in enumerate(instructions)
        if instruction.opcode[:2] == ("griddepcontrol", "wait")
    ]
    wait = waits[0] if waits else len(instructions)

    violations = []
    for index, instruction in enumerate(instructions):
        for kind, operand in accesses(instruction):
            reached = pointed(operand)

            # A generic access reaches global memory only through an address
            # a pointer parameter gives; one that no parameter gives may be a
            # shared or local address and is not judged.
            if not instruction.spaces and not reached:
                continue

            stepped = reached & step_data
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


def judge(kind: str, before: bool, stepped: bool) -> str | None:
    """The rule an access breaks, or ``None``: an access of ``kind``
    (:func:`accesses`), ``before`` the wait or not, whose address may point
    into step data (a non-constant pointer parameter) or not.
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


def entry(lines: list[str], name: str) -> tuple[str, list[tuple[int, str]]]:
    """The entry ``name``'s parameter list, and its body's lines with their
    numbers from 1.
    """  # noqa: D205
    opening = re.compile(rf"\.entry\s+{re.escape(name)}\s*\(")
    start = next(
        (index for index, line in enumerate(lines) if opening.search(line)),
        None,
    )
    if start is None:
        raise SystemExit(f"the PTX has no entry {name}")

    # The parameter list closes with the first `)`; the body is the brace
    # block after it, whose inner blocks (inline assembly, a call's argument
    # block) are balanced.
    close = next(
        index for index in range(start, len(lines)) if ")" in lines[index]
    )
    header = "\n".join(lines[start : close + 1])
    body = []
    depth = 0
    for index in range(close + 1, len(lines)):
        text = lines[index].split("//", 1)[0]
        body.append((index + 1, text))
        depth += text.count("{") - text.count("}")
        if depth == 0 and "}" in text:
            break
    return header, body


def parse(body: list[tuple[int, str]]) -> tuple[list[Instruction], set[str]]:
    """The body's instructions in textual order, and the names of its
    predicate registers.

    A line may hold several instructions (inline assembly's
    ``{ cvt.f32.bf16 %f1, %rs1;}``); block braces, labels and directives other
    than register declarations are skipped.
    """  # noqa: D205
    instructions = []
    predicates = set()
    for line, text in body:
        for piece in text.split(";"):
            # An inline-assembly or call block opens with `{` before its
            # first instruction and closes with `}` after its last.
            statement = piece.strip().removeprefix("{").strip()
            if statement in ("", "}") or LABEL.match(statement):
                continue
            if statement.startswith("."):
                declared = DECLARATION.match(statement)
                if declared and declared.group(1) == "pred":
                    predicates.add(declared.group(2))
                continue
            unguarded = GUARD.sub("", statement)
            opcode, _, rest = unguarded.partition(" ")
            instructions.append(
                Instruction(
                    line=line,
                    text=" ".join(statement.split()),
                    opcode=tuple(opcode.split(".")),
                    operands=tuple(split(rest)),
                )
            )
    return instructions, predicates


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


def trace(
    instructions: list[Instruction],
    predicates: set[str],
    parameters_named: Callable[[str], set[str]],
) -> dict[str, set[str]]:
    """Each register's pointer parameters, at the fixed point over the entry.

    ``parameters_named`` gives the pointer parameters whose symbols an
    operand names.

    A predicate register is named by its declaration's base name followed by
    digits (``%p3`` of ``.reg .pred %p<66>``); it carries no parameter.
    """

    def predicate(register: str) -> bool:
        return register.rstrip("0123456789") in predicates

    flows = []
    for instruction in instructions:
        root = instruction.opcode[0]
        if (
            root in NO_DESTINATION
            or not instruction.operands
            or instruction.operands[0].startswith("[")
        ):
            continue
        destinations = [
            register
            for register in REGISTER.findall(instruction.operands[0])
            if not predicate(register)
        ]
        sources = instruction.operands[1:]

        # A load gives its destination the data it reads, which carries no
        # parameter, except a load of the parameter space, which reads a
        # parameter's value: the pointer itself.
        if root in ("ld", "ldu", "atom", "multimem"):
            if "param" not in instruction.opcode:
                continue
        flows.append(
            (
                destinations,
                [
                    register
                    for operand in sources
                    for register in REGISTER.findall(operand)
                    if not predicate(register)
                ],
                set().union(*map(parameters_named, sources)),
            )
        )

    provenance: dict[str, set[str]] = {}
    changed = True
    while changed:
        changed = False
        for destinations, registers, named in flows:
            reached = set(named)
            for register in registers:
                reached |= provenance.get(register, set())
            for destination in destinations:
                held = provenance.setdefault(destination, set())
                if not reached <= held:
                    held |= reached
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
