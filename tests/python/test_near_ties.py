"""A greedy response held to a set of reference responses of its prompt
(:func:`hlse_testing.chat.assert_close_to_any`): vLLM's near-tie rule
against the serving's own batch variance rather than a single response.
"""  # noqa: D205

from __future__ import annotations

from pathlib import Path

import pytest
from hlse_testing import chat, packages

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


def test_ranked_prompt_tokens_picks_likeliest_per_scored_position() -> None:
    response = {
        "prompt_logprobs": [
            None,
            {},
            {"a": -1.2, "b": -0.3, "c": -2.5},
            {"x": -0.1, "y": -0.9},
        ]
    }
    assert chat.ranked_prompt_tokens(response) == [
        ("b", {"a", "b", "c"}),
        ("x", {"x", "y"}),
    ]


def test_path_dependencies_resolves_hlse_and_workspace_packages() -> None:
    repo = Path(__file__).resolve().parents[2]
    deps = packages.path_dependencies(repo, "layers", "qwen3", "openai")
    assert deps == {
        "hlse": {"path": str(repo / "sdk" / "hlse")},
        "layers": {"path": str(repo / "packages" / "layers")},
        "qwen3": {"path": str(repo / "packages" / "models" / "qwen3")},
        "openai": {"path": str(repo / "packages" / "protocols" / "openai")},
    }


# A response that stops where the other goes on (:func:`hlse_testing.chat.
# compare`): the stopped response's choice there comes from the score of that
# position, by text and by token identifier.

#: The stop token's identifier in both responses below.
STOP = 248046


def stopping(*steps: tuple[str, str]) -> chat.Response:
    """A response of `steps` (as :func:`response`) that stopped after them,
    its token identifiers counting up from 10.
    """  # noqa: D205
    ranked = response(*steps)
    return chat.Response(ranked, [1, 2], list(range(10, 10 + len(ranked))))


def going_on(last: tuple[str, str], last_id: int) -> chat.Response:
    """The response of :func:`stopping`'s steps that goes on with `last`,
    whose token identifier is `last_id`.
    """  # noqa: D205
    ranked = response(("A", "b"), ("B", "c"), last)
    return chat.Response(ranked, [1, 2], [10, 11, last_id])


def test_the_same_stop_token_rendered_differently_is_the_same_token() -> None:
    # One server lists its stop token with the text '' (a special token's
    # text skipped), the other names it '<|im_end|>': the same identifier.
    stop = stopping(("A", "b"), ("B", "c"))
    other = going_on(("", "x y"), STOP)

    chat.compare(other, stop, "case", ("<|im_end|>", STOP, {"<|im_end|>", "z"}))


def test_a_different_token_at_the_stop_ranked_neither_way_fails() -> None:
    stop = stopping(("A", "b"), ("B", "c"))
    other = going_on(("x", "y"), 7)

    with pytest.raises(AssertionError, match="stops at token 2"):
        chat.compare(
            other, stop, "case", ("<|im_end|>", STOP, {"<|im_end|>", "z"})
        )


def test_a_different_token_at_the_stop_ranked_both_ways_holds() -> None:
    # The near-tie rule at the stop: the stop token among the other's
    # candidates, and the other's token among the stopped one's.
    stop = stopping(("A", "b"), ("B", "c"))
    other = going_on(("x", "<|im_end|>"), 7)

    chat.compare(other, stop, "case", ("<|im_end|>", STOP, {"<|im_end|>", "x"}))
