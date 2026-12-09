# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""ms-swift plugin: the ``samtok_coldstart`` template of Cold-start SFT.

    swift sft ... --template samtok_coldstart --loss_scale last_round \
        --custom_register_path modeling/swift/coldstart_template.py

The prompt is exactly what the model sees at inference: the conversation without its final answer, rendered by
the model's chat template with the adaptive segmentation rewrite (``modeling/mopd/prompt_protocol.py``) and
``enable_thinking=False``. Segmentation prompts (RES, GRES, MRRS) therefore end with an open ``<think>``, all
other prompts with ``<think>\\n\\n</think>\\n\\n``, and every final answer must start with that same text. The text of
earlier turns (e.g. earlier MRRS answers) reaches the chat template unchanged. Only the final answer after this
opening and its ``<|im_end|>`` are trained.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from swift.template.base import Template  # noqa: E402
from swift.template.register import TEMPLATE_MAPPING, register_template  # noqa: E402
from swift.template.templates.qwen import Qwen3_5Template, QwenTemplateMeta  # noqa: E402

from modeling.mopd.prompt_protocol import segmentation_template  # noqa: E402

SEG_MARKERS = (
    "Segment one COCO instance:",
    "Segment all matching COCO instances, or say none:",
    "Always output a mask.",
)
THINK_OPEN = "<think>"
THINK_EMPTY = "<think>\n\n</think>\n\n"


def is_segmentation(messages) -> bool:
    return any(marker in m["content"] for m in messages if m["role"] == "user" for marker in SEG_MARKERS)


class ColdstartTemplate(Qwen3_5Template):
    _chat_template = None

    def _swift_prepare_inputs(self, inputs):
        # Skip the Qwen3.5 normalizer: it re-pads <think> blocks and would change the bytes of earlier turns.
        Template._swift_prepare_inputs(self, inputs)

    def _swift_encode(self, inputs):
        if self._chat_template is None:
            self._chat_template = segmentation_template(self.tokenizer.chat_template)
        messages = list(inputs.messages)
        if len(messages) < 2 or messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
            raise ValueError("a cold-start row must end with a user turn followed by the assistant answer")
        answer = messages.pop()["content"]
        opening = THINK_OPEN if is_segmentation(messages) else THINK_EMPTY
        if not answer.startswith(opening):
            raise ValueError(f"the answer must start with {opening!r}: {answer[:80]!r}")
        prompt = self.tokenizer.apply_chat_template(
            messages, chat_template=self._chat_template, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        if not prompt.endswith(opening):
            raise ValueError(f"the rendered prompt does not end with {opening!r}")
        return [prompt, answer[len(opening):], "<|im_end|>\n"], [0.0, 1.0, 1.0], 2


if "samtok_coldstart" not in TEMPLATE_MAPPING:
    register_template(QwenTemplateMeta("samtok_coldstart", template_cls=ColdstartTemplate, default_system=None))
