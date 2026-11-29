"""Writes `prompts.json`: Ergo chat requests and SGLang's prompts of them.

Each case is an OpenAI chat completion request body and what SGLang's serving
makes of it: the prompt's token identifiers, from SGLang's own encoder
(`encoding_ergo.encode_messages`) over its `ErgoTokenizer` and the checkpoint's
SentencePiece model, and the same prompt as pieces, each text the encoder
tokenizes on its own (`["text", ...]`) and each control piece it appends by
identifier (`["special", "<ctrl0>"]`). An empty text, which adds no token, is
no piece.

The request reaches the encoder as SGLang's `/v1/chat/completions` hands it
over: validated by its `ChatCompletionRequest` (which turns `reasoning_effort`
into the `thinking` template argument), the messages dumped and their history
tool-call arguments parsed strictly
(`serving_chat.normalize_assistant_tool_call_arguments`), the tools the request
states unless `tool_choice` is `none` (`OpenAIServingChat._process_messages`),
and thinking as `OpenAIServingChat._thinking_requested` reads it, with
`SGLANG_DEFAULT_THINKING` unset.

Run it with SGLang's Python environment, its `python/` directory importable:

    python prompts.py --tokenizer TOKENIZER_MODEL --out prompts.json

where TOKENIZER_MODEL is the Ergo checkpoint's `tokenizer.model`.
"""

from __future__ import annotations

import argparse
import copy
import json
from typing import Any

from sglang.srt.entrypoints.openai import encoding_ergo
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    normalize_assistant_tool_call_arguments,
)
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

# The text the cases type into messages: Ergo's tool-call and turn-opening
# control pieces, which a message's text must never turn into control tokens.
TYPED = '<ctrl3>{"a":1}<ctrl4> and <ctrl0>'

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather — by city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. 東京",
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "default": "celsius",
                },
            },
            "required": ["city"],
        },
    },
}

CASES: list[tuple[str, dict[str, Any]]] = [
    (
        "plain chat",
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Hello! What is the capital of France?",
                }
            ]
        },
    ),
    (
        "system prompt and tools",
        {
            "messages": [
                # A system prompt ending in a newline joins the tool block's
                # leading newline.
                {"role": "system", "content": "You are a careful assistant.\n"},
                {
                    "role": "user",
                    "content": "What's the weather in Zürich? Answer in °C.",
                },
            ],
            "tools": [
                WEATHER,
                {
                    # No description, and parameters without `type`: the
                    # encoder adds it first.
                    "type": "function",
                    "function": {
                        "name": "search",
                        "parameters": {
                            "properties": {
                                "query": {"type": "string"},
                                "top_k": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 10,
                                },
                                "threshold": {
                                    "type": "number",
                                    "default": 0.5,
                                    "minimum": 1e-07,
                                    "maximum": 1e16,
                                },
                            }
                        },
                    },
                },
                # No parameters at all.
                {
                    "type": "function",
                    "function": {"name": "ping", "description": "Liveness."},
                },
                {
                    # `type` after another key and no `properties`: they
                    # follow `type`.
                    "type": "function",
                    "function": {
                        "name": "noop",
                        "description": "",
                        "parameters": {
                            "additionalProperties": False,
                            "type": "object",
                        },
                    },
                },
            ],
            "tool_choice": "auto",
        },
    ),
    (
        "tool round trip",
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Compare the weather in Paris and Tokyo.",
                },
                {
                    "role": "assistant",
                    "reasoning_content": "I need two lookups.",
                    "content": "Let me check both.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": (
                                    '{"city": "Paris", "unit": "celsius"}'
                                ),
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": (
                                    '{"city":"東京","scale":1.5e-7, '
                                    '"days": 3, "ratio": 2.0}'
                                ),
                            },
                        },
                    ],
                },
                # Results in completion order: the encoder writes them in the
                # calls' order.
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": "Tokyo: 18°C, clear",
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "Paris: 12°C, rain",
                },
            ],
            "tools": [WEATHER],
            "chat_template_kwargs": {"thinking": True},
        },
    ),
    (
        "thinking off",
        {
            "messages": [
                {"role": "user", "content": "Name a prime."},
                {"role": "assistant", "content": "7"},
                {"role": "user", "content": "Another one, please."},
            ],
            "chat_template_kwargs": {"thinking": False},
        },
    ),
    (
        "reasoning effort turns thinking on",
        {
            "messages": [
                {"role": "user", "content": "Prove that √2 is irrational."}
            ],
            "reasoning_effort": "high",
        },
    ),
    (
        "control pieces typed in text",
        {
            "messages": [
                {"role": "system", "content": "Quote " + TYPED + " verbatim."},
                {
                    "role": "user",
                    "content": "Echo "
                    + TYPED
                    + " and <ctrl100><mask>\n\n done",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_9",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "<ctrl0>"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_9",
                    "content": TYPED + "<ctrl100>",
                },
            ],
            "tools": [WEATHER],
        },
    ),
    (
        "continued final assistant message",
        {
            "messages": [
                {"role": "user", "content": "Finish the sentence: the sky is"},
                {"role": "assistant", "content": "The sky is"},
            ],
            "continue_final_message": True,
            "chat_template_kwargs": {"thinking": True},
        },
    ),
    (
        "developer role with text parts",
        {
            "messages": [
                {
                    "role": "developer",
                    "content": [
                        {"type": "text", "text": "Be brief."},
                        {"type": "text", "text": " Use metric units."},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "How tall is Everest?"}
                    ],
                },
            ]
        },
    ),
]


def served(body: dict[str, Any]) -> dict[str, Any]:
    """The arguments SGLang's chat completions hand `encode_messages`."""
    request = ChatCompletionRequest.model_validate(copy.deepcopy(body))

    messages = [message.model_dump() for message in request.messages]
    for message in messages:
        normalize_assistant_tool_call_arguments(message, strict=True)

    # `_process_messages`: the request's tools unless `tool_choice` is
    # `none`; the cases name no single function.
    tools = None
    effective_tools = OpenAIServingChat._effective_tools(None, request)
    if effective_tools and request.tool_choice != "none" and request.tools:
        tools = [tool.model_dump() for tool in request.tools]

    return {
        "messages": messages,
        "tools": tools,
        "thinking": bool(OpenAIServingChat._thinking_requested(None, request)),
        "continue_final_message": request.continue_final_message,
    }


class _Recorded:
    """A tokenizer that encodes a text as itself.

    Its control pieces are their spellings, so what `encode_messages` builds
    over it is the prompt's pieces in order.
    """

    name_or_path = "pieces"

    class control_protocol:  # noqa: N801 - the attribute `encode_messages` reads.
        open_id = ("special", "<ctrl0>")
        close_id = ("special", "<ctrl100>")
        reasoning_open_id = ("special", "<ctrl1>")
        reasoning_close_id = ("special", "<ctrl2>")
        function_open_id = ("special", "<ctrl3>")
        function_close_id = ("special", "<ctrl4>")

    def encode(self, text: str) -> list[tuple[str, str]]:
        return [("text", text)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tokenizer", required=True, help="Ergo's tokenizer.model"
    )
    parser.add_argument("--out", required=True, help="the fixture to write")
    arguments = parser.parse_args()

    tokenizer = ErgoTokenizer(arguments.tokenizer)
    cases = []
    for name, body in CASES:
        ids = encoding_ergo.encode_messages(**served(body), tokenizer=tokenizer)
        pieces = [
            list(piece)
            for piece in encoding_ergo.encode_messages(
                **served(body), tokenizer=_Recorded()
            )
            if piece != ("text", "")
        ]

        # The pieces tokenized one by one are the encoder's identifiers.
        joined = []
        for kind, text in pieces:
            joined += (
                tokenizer.encode(text)
                if kind == "text"
                else [tokenizer.sp_model.piece_to_id(text)]
            )
        assert joined == ids, name

        cases.append(
            {"name": name, "request": body, "pieces": pieces, "ids": ids}
        )

    # One case a line.
    with open(arguments.out, "w", encoding="utf-8") as out:
        lines = (json.dumps(case, ensure_ascii=False) for case in cases)
        out.write("[\n" + ",\n".join(lines) + "\n]\n")


if __name__ == "__main__":
    main()
