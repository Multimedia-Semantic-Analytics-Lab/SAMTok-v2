# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""v2 segmentation rendering; other teacher domains retain their template."""

def segmentation_template(template, student_protocol='v2'):
    if student_protocol not in ('old', 'v2'):
        raise ValueError('student protocol must be old or v2')
    history = '{%- if loop.index0 > ns.last_query_index %}'
    generation = "{%- if enable_thinking is defined and enable_thinking is false %}"
    if template.count(history) != 1 or template.count(generation) != 1:
        raise ValueError('Unexpected Qwen chat template; refusing an unverified rewrite')
    detection = '''{%- set seg = namespace(active=false) %}
{%- for m in messages if m.role == 'user' %}
    {%- set c = render_content(m.content, false) %}
    {%- if m.samtok_seg | default(false) or 'Segment one COCO instance:' in c or 'Segment all matching COCO instances, or say none:' in c or 'Always output a mask.' in c %}
        {%- set seg.active = true %}
    {%- endif %}
{%- endfor %}
'''
    marker = '{%- set ns = namespace('
    if template.count(marker) != 1:
        raise ValueError('Missing Qwen conversation boundary')
    template = template.replace(marker, detection + marker)
    if student_protocol == 'v2':
        template = template.replace(history, '{%- if seg.active or loop.index0 > ns.last_query_index %}')
    suffix = '<think>' if student_protocol == 'v2' else '<think>\\n\\n</think>\\n\\n'
    return template.replace(generation, "{%- if seg.active %}\n        {{- '" + suffix + "' }}\n    {%- elif enable_thinking is defined and enable_thinking is false %}")
