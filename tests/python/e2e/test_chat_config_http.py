"""Chat options: a deployment's ``chat_config`` reaches every chat request.

Qwen3-30B-A3B serves on one GPU with ``chat_config`` naming a template file,
template arguments and ``reasoning_parser = "none"``
(``docs/configuration.md``, ``chat_config``):

- **Template and arguments.** Every request renders with the deployment's
  template in place of the checkpoint's, the deployment's arguments bound
  into it and a request's own ``chat_template_kwargs`` bound over them. The
  template opens the prompt with as many ``<|endoftext|>`` tokens as its
  ``pad`` argument states, so a request's prompt token count tells which
  ``pad`` it rendered with.
- **No reasoning parser.** The response's thinking section, delimiters and
  all, is its content; it states no ``reasoning_content``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from evoserve_testing import chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

NAME = "qwen3-chat-config"

#: The deployment's ``pad`` argument.
DEPLOYMENT_PAD = 2

#: The ``pad`` argument a request states over the deployment's.
REQUEST_PAD = 7

#: A ChatML template that opens with ``pad`` single-token ``<|endoftext|>``
#: markers, then the messages and the assistant's turn, with no thinking
#: switch: Qwen3 then opens its response with its thinking section. The
#: turn's newline is an expression's output, since Jinja drops a template's
#: trailing newline.
TEMPLATE = (
    "{%- for _ in range(pad) %}<|endoftext|>{% endfor %}"
    "{%- for message in messages %}"
    "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
    "{% endfor %}"
    "{{ '<|im_start|>assistant\\n' }}"
)

PROMPT = "What is 17 times 23?"


def _prompt_tokens(response: dict[str, Any]) -> int:
    return response["usage"]["prompt_tokens"]


def test_the_deployments_chat_options_reach_every_chat_request(
    deployments: Deployments, tmp_path: Path
) -> None:
    """The deployment's template, its arguments beneath a request's and its
    reasoning parser shape the chat completions it serves.
    """  # noqa: D205
    template = tmp_path / "chat.jinja"
    template.write_text(TEMPLATE)
    config = {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "chat_config": {
            "template": {"file": str(template)},
            "template_kwargs": {"pad": DEPLOYMENT_PAD},
            "reasoning_parser": "none",
        },
    }
    with deployments.serve(config, name="chat-config") as server:
        # The deployment's arguments alone, then a request's over them: the
        # prompts differ by the difference of their markers alone, so the
        # deployment's template renders both, each with the stated `pad`.
        deployed = chat.complete(
            server.base_url, chat.body(NAME, PROMPT, 1, **chat.GREEDY)
        )
        requested = chat.complete(
            server.base_url,
            chat.body(
                NAME,
                PROMPT,
                1,
                chat_template_kwargs={"pad": REQUEST_PAD},
                **chat.GREEDY,
            ),
        )
        assert (
            _prompt_tokens(requested) - _prompt_tokens(deployed)
            == REQUEST_PAD - DEPLOYMENT_PAD
        ), (deployed["usage"], requested["usage"])

        # Qwen3 opens its response with its thinking section; with no
        # reasoning parser its opening delimiter is content.
        answered = chat.complete(
            server.base_url, chat.body(NAME, PROMPT, 16, **chat.GREEDY)
        )
        message = answered["choices"][0]["message"]
        assert message["content"].startswith("<think>"), message
        assert not message.get("reasoning_content"), message
