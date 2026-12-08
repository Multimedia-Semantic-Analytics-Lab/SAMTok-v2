# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
import unittest

from jinja2 import Environment, StrictUndefined
from modeling.mopd.prompt_protocol import segmentation_template
from modeling.mopd.shared_vocab import check_ids, restrict_sampling, shared_vocab_limit

# Minimal Qwen template exercising generation and assistant-history branches.
TEMPLATE = """{%- macro render_content(content, flag) -%}{{ content }}{%- endmacro %}
{%- set ns = namespace(last_query_index=2) %}
{%- for message in messages %}
{{- message.content }}
{%- if loop.index0 > ns.last_query_index %}HISTORY{%- endif %}
{%- endfor %}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\\n\\n</think>\\n\\n' }}
{%- else %}{{- '<think>\\n' }}{%- endif %}"""


class ProtocolTest(unittest.TestCase):
    def render(self, template, text):
        return Environment(undefined=StrictUndefined).from_string(template).render(
            messages=[{"role": "user", "content": text}], enable_thinking=False)

    def test_segmentation_adaptive_prefix_and_other_domains_unchanged(self):
        changed = segmentation_template(TEMPLATE)
        self.assertTrue(self.render(changed, "Segment one COCO instance: person").endswith("<think>"))
        self.assertEqual(self.render(changed, "Describe this image"), self.render(TEMPLATE, "Describe this image"))

    def test_unknown_template_fails_closed(self):
        with self.assertRaises(ValueError):
            segmentation_template("unexpected template")

    def test_opt_in_thinking_template_and_idempotent_rewrite(self):
        opt_in = TEMPLATE.replace("enable_thinking is defined and enable_thinking is false",
                                  "enable_thinking is defined and enable_thinking is true")
        for protocol in ("old", "v2"):
            rendered = segmentation_template(opt_in, protocol)
            self.assertEqual(segmentation_template(rendered, protocol), rendered)

    def test_shared_vocab_requires_exact_ids_and_restricts_sampling(self):
        self.assertEqual(shared_vocab_limit({"a": 0, "b": 1, "mask": 2}, {"a": 0, "b": 1}, 4), 2)
        with self.assertRaises(ValueError):
            shared_vocab_limit({"a": 1, "b": 0, "mask": 2}, {"a": 0, "b": 1}, 4)
        self.assertEqual(restrict_sampling({"allowed_token_ids": [0, 2]}, 2)["allowed_token_ids"], [0])
        with self.assertRaises(ValueError):
            check_ids([0, 2], 2, "VQA")
