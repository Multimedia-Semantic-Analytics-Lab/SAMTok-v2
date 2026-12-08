# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Render the shared segmentation template for MOPD launchers."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modeling.mopd.legacy_template import segmentation_template as _legacy_segmentation_template


def segmentation_template(template, student_protocol='v2'):
    """Support original, opt-in-thinking 0.8B/2B and newer Qwen3.5 layouts."""
    detection = '''{%- set seg = namespace(active=false) %}
{%- for m in messages if m.role == 'user' %}
    {%- set c = render_content(m.content, false) %}
    {%- if m.samtok_seg | default(false) or 'Segment one COCO instance:' in c or 'Segment all matching COCO instances, or say none:' in c or 'Always output a mask.' in c %}
        {%- set seg.active = true %}
    {%- endif %}
{%- endfor %}
'''
    # Cold-start exports can already contain our adaptive template. Recover
    # its base only when regenerating it produces an exact match.
    if detection in template:
        base = template.replace(detection, '', 1)
        base = base.replace('{%- if seg.active or ', '{%- if ', 1)
        for protocol, suffix in (('v2', '<think>'), ('old', '<think>\\n\\n</think>\\n\\n')):
            prefix = "{%- if seg.active %}\n        {{- '" + suffix + "' }}\n    {%- elif "
            if prefix in base:
                base = base.replace(prefix, '{%- if ', 1)
                if segmentation_template(base, protocol) == template:
                    return segmentation_template(base, student_protocol)
                break
        raise ValueError('Unexpected adaptive Qwen template; refusing an unverified rewrite')
    history = '{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}'
    opt_in = '{%- if enable_thinking is defined and enable_thinking is true %}'
    if history not in template and opt_in not in template:
        return _legacy_segmentation_template(template, student_protocol)
    if history not in template:
        history = '{%- if loop.index0 > ns.last_query_index %}'
    generation = opt_in if opt_in in template else '{%- if enable_thinking is defined and enable_thinking is false %}'
    marker = '{%- set ns = namespace('
    if student_protocol not in ('old', 'v2') or any(template.count(x) != 1 for x in (history, generation, marker)):
        raise ValueError('Unexpected Qwen template; refusing an unverified rewrite')
    template = template.replace(marker, detection + marker)
    if student_protocol == 'v2':
        template = template.replace(history, history.replace('if ', 'if seg.active or ', 1))
    suffix = '<think>' if student_protocol == 'v2' else '<think>\\n\\n</think>\\n\\n'
    return template.replace(generation, "{%- if seg.active %}\n        {{- '" + suffix + "' }}\n    " + generation.replace('if ', 'elif ', 1))


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--student-protocol', choices=['old','v2'], default='v2')
    parser.add_argument('--stock-output')
    args = parser.parse_args()
    template = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True).chat_template
    if args.stock_output:
        Path(args.stock_output).write_text(template)
    Path(args.output).write_text(segmentation_template(template, args.student_protocol))
