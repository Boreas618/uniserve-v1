"""Chat completions the text cases ask, and the rules they compare responds by.

One request shape, one streamed-token reader, one long prompt and one
closeness rule, shared by every text case instead of a copy per file.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Sequence
from typing import Any

import httpx

#: Greedy sampling with every filter off: the same prompt gives the same
#: tokens on the same weights.
GREEDY = {"temperature": 0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}

#: The chat template arguments of a Qwen3 deployment that responds without
#: its thinking section, so a short response is the response itself.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}

#: How long one completion may take, in seconds.
COMPLETION_S = 600.0


def body(
    model: str, prompt: str, max_tokens: int, **fields: Any
) -> dict[str, Any]:
    """A chat completion request for `prompt` with one user message, at
    most `max_tokens` completion tokens and `fields` beside them.
    """  # noqa: D205
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": max_tokens,
        **fields,
    }


def stream_options(request: dict[str, Any]) -> dict[str, Any]:
    """`request` streamed, with its usage in the last event."""
    return {
        **request,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def complete(
    base_url: str, request: dict[str, Any], timeout_s: float = COMPLETION_S
) -> dict[str, Any]:
    """The response to the chat completion `request`.

    Raises:
        httpx.HTTPStatusError: When the server refuses it.
        AssertionError: When a successful response's body is no JSON, naming
            its status, type and first bytes.
    """
    response = httpx.post(
        f"{base_url}/v1/chat/completions", json=request, timeout=timeout_s
    )
    response.raise_for_status()
    try:
        return response.json()
    except ValueError as error:
        raise AssertionError(
            f"the completion's body is not JSON: {response.status_code} "
            f"{response.headers.get('content-type')!r} {response.text[:400]!r}"
        ) from error


def content(response: dict[str, Any]) -> str:
    """The text of a response's first choice."""
    return response["choices"][0]["message"]["content"]


def stream_tokens(line: str) -> tuple[list[str], dict[str, Any] | None, bool]:
    """The tokens one line of a streamed response carries (from its logprobs),
    its usage, and whether it ends the stream.
    """  # noqa: D205
    if line == "data: [DONE]":
        return [], None, True
    if not line.startswith("data: "):
        return [], None, False
    chunk = json.loads(line.removeprefix("data: "))
    tokens = [
        entry["token"]
        for choice in chunk.get("choices", ())
        for entry in (choice.get("logprobs") or {}).get("content") or ()
    ]
    return tokens, chunk.get("usage"), False


def ranked_tokens(response: dict[str, Any]) -> list[tuple[str, set[str]]]:
    """Each sampled token of a response's first choice with the tokens its
    ``top_logprobs`` rank beside it.
    """  # noqa: D205
    return [
        (entry["token"], {top["token"] for top in entry["top_logprobs"]})
        for entry in response["choices"][0]["logprobs"]["content"]
    ]


def ranked_prompt_tokens(
    response: dict[str, Any],
) -> list[tuple[str, set[str]]]:
    """Each scored prompt position's most likely token with the tokens
    ranked beside it.
    """  # noqa: D205
    ranked = []
    for position in response["prompt_logprobs"]:
        if not position:
            continue
        likeliest = max(position, key=position.__getitem__)
        ranked.append((likeliest, set(position)))
    return ranked


def assert_logprobs_close(
    expected: Sequence[tuple[str, set[str]]],
    actual: Sequence[tuple[str, set[str]]],
    context: str,
) -> None:
    """Hold two greedy responses to vLLM's ``check_logprobs_close`` rule.

    The responses agree token for token until their first difference, where
    each one's token must be among the other's ranked tokens; past it they
    may differ, since each continues from its own token.
    """
    for position, ((token, top), (other, other_top)) in enumerate(
        zip(expected, actual, strict=False)
    ):
        if token == other:
            continue
        assert token in other_top and other in top, (
            f"{context}: the responses diverge at token {position}: {token!r} "
            f"is not among the other's ranked tokens {sorted(other_top)}, or "
            f"{other!r} not among its {sorted(top)}"
        )
        return


def assert_close_to_any(
    references: Sequence[Sequence[tuple[str, set[str]]]],
    actual: Sequence[tuple[str, set[str]]],
    context: str,
) -> None:
    """Hold a greedy response to vLLM's ``check_logprobs_close`` rule against
    a set of reference responses of the same prompt, the serving's own batch
    variance.

    `actual` agrees token for token with the reference that shares its
    longest prefix. Where it first differs from every reference, it holds
    when some reference with the same prefix ranks `actual`'s token among its
    tokens there and `actual` ranks that reference's token among its own;
    past that position the responses may differ. A response that is a prefix
    of a reference, or extends one, holds.

    Raises:
        AssertionError: When no reference with `actual`'s prefix through its
            first difference meets the rule there, naming the position and
            the tokens each such reference ranked.
    """  # noqa: D205
    assert references, f"{context}: no reference response"

    def shared(reference: Sequence[tuple[str, set[str]]]) -> int:
        """The positions `reference` and `actual` agree on, from the first."""
        count = 0
        for (token, _), (other, _) in zip(reference, actual, strict=False):
            if token != other:
                break
            count += 1
        return count

    position = max(shared(reference) for reference in references)
    if position >= len(actual) or any(
        shared(reference) == position == len(reference)
        for reference in references
    ):
        return

    # The references whose prefix is `actual`'s through `position` and that
    # differ from it there: one of them must hold `actual` to vLLM's rule.
    token, top = actual[position]
    candidates = [
        reference[position]
        for reference in references
        if shared(reference) == position and position < len(reference)
    ]
    assert any(
        token in other_top and other in top for other, other_top in candidates
    ), (
        f"{context}: the response diverges from every reference at token "
        f"{position}: {token!r}, ranking {sorted(top)}, against "
        f"{[(other, sorted(other_top)) for other, other_top in candidates]}"
    )


#: A position's sampled token with its most likely candidates.
Ranked = list[tuple[str, set[str]]]


@dataclasses.dataclass(frozen=True)
class Response:
    """A greedy response: its tokens with their most likely candidates, and
    the token identifiers of its prompt and of its tokens, which the score of
    the position where it stopped extends.
    """  # noqa: D205

    ranked: Ranked
    prompt_ids: list[int]
    ids: list[int]


def respond(
    base_url: str, model: str, prompt: str, max_tokens: int, top_logprobs: int
) -> Response:
    """A prompt's greedy response with its tokens' most likely candidates.

    The candidates rank the model's whole distribution: a top-k or nucleus
    cutoff from the checkpoint's generation defaults would leave fewer than
    `top_logprobs` tokens with a finite score.
    """
    response = complete(
        base_url,
        body(
            model,
            prompt,
            max_tokens,
            **GREEDY,
            **NO_THINKING,
            logprobs=True,
            top_logprobs=top_logprobs,
            return_token_ids=True,
        ),
    )
    ranked = ranked_tokens(response)
    ids = response["choices"][0]["token_ids"]
    assert len(ids) == len(ranked), (
        f"{len(ids)} token identifiers for {len(ranked)} listed tokens"
    )
    return Response(ranked, response["prompt_token_ids"], ids)


def stopped(expected: Response, actual: Response) -> Response | None:
    """The response of the two that stopped where the other went on, both
    alike up to there, or `None` when they differ earlier or are as long.

    The listed tokens of a response end before its stop token, so the
    near-tie rule cannot judge that position from the responses alone.
    """  # noqa: D205
    wanted = [token for token, _ in expected.ranked]
    tokens = [token for token, _ in actual.ranked]
    if (
        len(wanted) == len(tokens)
        or wanted[: len(tokens)] != tokens[: len(wanted)]
    ):
        return None
    return expected if len(wanted) < len(tokens) else actual


#: The ranked tokens of the position where a response stopped: its choice
#: there (the stop token) as text and as a token identifier, and its most
#: likely candidates.
Score = tuple[str, int, set[str]]


def score(
    base_url: str, model: str, response: Response, top_logprobs: int
) -> Score:
    """The ranked tokens of the position where `response` stopped, scored by
    the server that gave it: its prompt and its tokens as a prompt of token
    identifiers, one greedy token with `top_logprobs` candidates, the stop
    token kept as a token (``ignore_eos``) so the position is listed, and the
    chosen token's identifier.
    """  # noqa: D205
    reply = httpx.post(
        f"{base_url}/v1/completions",
        json={
            "model": model,
            "prompt": response.prompt_ids + response.ids,
            "max_tokens": 1,
            "logprobs": top_logprobs,
            "ignore_eos": True,
            "return_token_ids": True,
            **GREEDY,
        },
        timeout=COMPLETION_S,
    )
    reply.raise_for_status()
    choice = reply.json()["choices"][0]
    logprobs = choice["logprobs"]
    return (
        logprobs["tokens"][0],
        choice["token_ids"][0],
        set(logprobs["top_logprobs"][0]),
    )


def compare(
    expected: Response,
    actual: Response,
    context: str,
    stop: Score | None = None,
) -> None:
    """Holds `actual` to `expected` by vLLM's near-tie rule. Where one of them
    stopped and the other went on, both alike up to there, the rule judges
    that position with `stop`, the stopped response's ranked tokens there:
    the stopped response's choice is the other's token there when both are
    the same token identifier (servers render a special token's text
    differently: one lists the stop token as ``''``, the other by its name);
    otherwise the stop token is among the other's candidates and the other's
    token is among the stopped one's.
    """  # noqa: D205
    assert_logprobs_close(expected.ranked, actual.ranked, context)
    stop_side = stopped(expected, actual)
    if stop_side is None:
        return
    went_on = actual if stop_side is expected else expected
    position = len(stop_side.ranked)
    assert stop is not None, f"{context}: no score of the stop at {position}"
    choice, choice_id, top = stop
    token, candidates = went_on.ranked[position]
    if choice_id == went_on.ids[position]:
        return
    assert choice in candidates and token in top, (
        f"{context}: one response stops at token {position} ({choice!r}, "
        f"ranking {sorted(top)}) where the other goes on with {token!r}, "
        f"ranking {sorted(candidates)}"
    )


def long_prompt(records: int) -> str:
    """A prompt of `records` numbered records (about 19 tokens each) and a
    question about them, whose prefix blocks a cache can hold and reuse.
    """  # noqa: D205
    listing = " ".join(
        f"Record {index}: the value of item {index * 7919 % 1000} is "
        f"{index * 104729 % 997}."
        for index in range(records)
    )
    return f"{listing} Summarize the first three records in one sentence."


class Traffic:
    """A closed loop of chat completion requests, one in flight per prompt.

    Records every completion, every HTTP failure, and—when ``logprobs`` is
    enabled in ``fields``—each prompt's ranked token responses as they happen.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        prompts: Sequence[str],
        max_tokens: int,
        **fields: Any,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.max_tokens = max_tokens
        self._fields = fields
        self._record_ranked = bool(fields.get("logprobs"))
        self.failures: list[str] = []
        #: Each prompt's ranked token responses, in completion order.
        self.responses: dict[str, list[list[tuple[str, set[str]]]]] = {
            prompt: [] for prompt in prompts
        }
        self.completed = 0
        self._progress = threading.Condition()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._loop, args=(prompt,), daemon=True)
            for prompt in prompts
        ]
        for thread in self._threads:
            thread.start()

    def served(self, count: int, *, timeout: float | None = None) -> None:
        """Wait until the loop completed `count` requests, or one failed."""
        with self._progress:
            self._progress.wait_for(
                lambda: self.completed >= count or bool(self.failures),
                timeout=timeout,
            )

    def served_each(self, count: int, *, timeout: float | None = None) -> None:
        """Wait until the loop kept `count` responses of every prompt, or one
        request failed.
        """  # noqa: D205
        with self._progress:
            self._progress.wait_for(
                lambda: (
                    bool(self.failures)
                    or all(
                        len(kept) >= count for kept in self.responses.values()
                    )
                ),
                timeout=timeout,
            )

    def counts(self) -> dict[str, int]:
        """How many responses of each prompt the loop has kept so far."""
        with self._progress:
            return {
                prompt: len(responses)
                for prompt, responses in self.responses.items()
            }

    def _loop(self, prompt: str) -> None:
        request = body(self.model, prompt, self.max_tokens, **self._fields)
        while not self._stop.is_set():
            try:
                response = complete(self.base_url, request)
            except httpx.HTTPError as error:
                with self._progress:
                    self.failures.append(f"{prompt!r}: {error!r}")
                    self._progress.notify_all()
                return
            with self._progress:
                if self._record_ranked:
                    self.responses[prompt].append(ranked_tokens(response))
                self.completed += 1
                self._progress.notify_all()

    def stop(self, *, timeout: float | None = None) -> None:
        """End the loop once every request in flight responded."""
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout)
