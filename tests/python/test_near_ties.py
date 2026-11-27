"""A greedy response held to a set of reference responses of its prompt
(:func:`evoserve_testing.chat.assert_close_to_any`): vLLM's near-tie rule
against the serving's own batch variance rather than a single response.
"""  # noqa: D205

from __future__ import annotations

import pytest
from evoserve_testing import chat

pytestmark = pytest.mark.unit


def response(*steps: tuple[str, str]) -> list[tuple[str, set[str]]]:
    """A response of `steps`, each its token and the other tokens it ranked
    beside it, separated by spaces.
    """  # noqa: D205
    return [(token, {token, *others.split()}) for token, others in steps]


#: Two references of one prompt that agree through token 1 and differ at
#: token 2, where each ranks a different set of names.
REFERENCES = [
    response(("A", "b"), ("B", "c"), ("Al", "L M"), ("x", "")),
    response(("A", "b"), ("B", "c"), ("Alison", "J Q"), ("y", "")),
]


def test_a_divergence_one_reference_ranks_both_ways_holds() -> None:
    # "J" is no token the first reference ranks, but the second ranks it, and
    # the response ranks that reference's token.
    actual = response(("A", "b"), ("B", "c"), ("J", "Alison"), ("z", ""))

    chat.assert_close_to_any(REFERENCES, actual, "case")


def test_a_divergence_no_reference_ranks_fails_naming_the_position() -> None:
    actual = response(("A", "b"), ("B", "c"), ("Z", "Al"), ("z", ""))

    with pytest.raises(AssertionError, match="at token 2"):
        chat.assert_close_to_any(REFERENCES, actual, "case")


def test_the_rule_needs_both_directions_with_one_reference() -> None:
    # The second reference ranks "J" but "J" ranks neither reference's token;
    # the first's ranks "J"'s ranked token but not "J".
    actual = response(("A", "b"), ("B", "c"), ("J", "L"), ("z", ""))

    with pytest.raises(AssertionError):
        chat.assert_close_to_any(REFERENCES, actual, "case")


def test_agreeing_with_one_reference_holds() -> None:
    # It agrees with the second reference throughout, though it differs from
    # the first at token 2 by a token the first does not rank.
    actual = response(("A", "b"), ("B", "c"), ("Alison", "J"), ("y", ""))

    chat.assert_close_to_any(REFERENCES, actual, "case")


def test_a_prefix_of_a_reference_holds() -> None:
    chat.assert_close_to_any(REFERENCES, REFERENCES[0][:2], "case")
