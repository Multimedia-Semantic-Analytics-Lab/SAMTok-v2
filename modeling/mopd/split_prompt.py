# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Independent segmentation conditions with unchanged sampled response tokens."""
import copy
import os
import torch

SEG_DOMAINS = ('res', 'gres', 'mrrs')


def convert_messages(messages, domain, protocol):
    if protocol not in ('old', 'v2'):
        raise ValueError('Unknown segmentation prompt protocol: ' + protocol)
    messages = copy.deepcopy(list(messages))
    if domain not in SEG_DOMAINS:
        return messages
    for message in messages:
        if message['role'] == 'user':
            content = message['content']
            if domain in ('res', 'gres'):
                old = 'Please segment ' if domain == 'res' else 'Please segment: '
                new = ('Segment one COCO instance: ' if domain == 'res' else
                       'Segment all matching COCO instances, or say none: ')
                if protocol == 'old':
                    if new not in content:
                        raise ValueError('Expected canonical v2 user question')
                    content = content.replace(new, old, 1)
                    if domain == 'res':
                        content += ' in this image.'
                else:
                    if new not in content:
                        if old not in content:
                            raise ValueError('Unrecognized old segmentation question')
                        content = content.replace(old, new, 1)
                        if domain == 'res':
                            if not content.endswith(' in this image.'):
                                raise ValueError('Missing old RES suffix')
                            content = content[:-len(' in this image.')]
            elif message is messages[0]:
                suffix = ' Always output a mask.'
                if protocol == 'old':
                    if not content.endswith(suffix):
                        raise ValueError('Missing canonical MRRS first-turn suffix')
                    content = content[:-len(suffix)]
                elif not content.endswith(suffix):
                    content += suffix
            message['content'] = content
        elif message['role'] == 'assistant':
            content = message['content'].rsplit('</think>', 1)[-1].lstrip('\n')
            if protocol == 'old' and not content.startswith('Sure, '):
                content = 'Sure, ' + content
            elif protocol == 'v2' and content.startswith('Sure, '):
                content = content[len('Sure, '):]
            message['content'] = content
    return messages


def teacher_sequence(worker, output, prompt_ids, response_ids, sample_kwargs):
    """Return teacher input and its prefix length; only segmentation is adapted."""
    from modeling.mopd.prompt_protocol import segmentation_template
    from verl.utils.tokenizer import build_multimodal_processor_inputs, normalize_token_ids

    domain = sample_kwargs.get('data_source')
    domain = domain.item() if hasattr(domain, 'item') else domain
    student = os.environ.get('SAMTOK_MOPD_STUDENT_SEG_PROMPT', 'v2')
    teacher = os.environ.get('SAMTOK_MOPD_TEACHER_SEG_PROMPT', student)
    if domain not in SEG_DOMAINS or student == teacher:
        return prompt_ids + response_ids, len(prompt_ids)
    if (student, teacher) != ('old', 'v2'):
        raise ValueError('Only old student / v2 teacher split is supported')
    # raw_prompt has typed multimodal content. Change text fields without touching images.
    messages = copy.deepcopy(list(sample_kwargs['raw_prompt']))
    plain = []
    for m in messages:
        parts = m['content']
        text = ''.join(p.get('text', '') for p in parts if p.get('type') == 'text')
        plain.append({'role': m['role'], 'content': text})
    converted = convert_messages(plain, domain, 'v2')
    for m, changed in zip(messages, converted, strict=True):
        text_parts = [p for p in m['content'] if p.get('type') == 'text']
        if len(text_parts) != 1:
            raise ValueError('Split segmentation expects one text part per turn')
        text_parts[0]['text'] = changed['content']
    processor = worker.model_config.processor
    if processor is None:
        raise ValueError('Segmentation split requires a multimodal processor')
    # Stock tokenizer template is retained separately by the launcher for this path.
    from pathlib import Path
    template = getattr(worker, '_samtok_teacher_seg_template', None)
    if template is None:
        template = segmentation_template(Path(os.environ['SAMTOK_MOPD_STOCK_TEMPLATE']).read_text())
        worker._samtok_teacher_seg_template = template
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         chat_template=template)
    if not text.endswith('<think>'):
        raise ValueError('Teacher adaptive prefix mismatch')
    # Student old/nothink response starts after the closed empty think block.
    # Tokenize this bridge with the prefix so the two newlines form token 271.
    text += '\n\n</think>\n\n'
    mm = output.multi_modal_data or {}
    inputs = build_multimodal_processor_inputs(processor, text=[text],
        images=mm.get('images'), videos=mm.get('videos'), audio=mm.get('audios'),
        mm_processor_kwargs=output.mm_processor_kwargs)
    prefix = normalize_token_ids(inputs['input_ids'])
    max_length = worker.rollout_config.prompt_length + worker.rollout_config.response_length
    if len(prefix) + len(response_ids) > max_length:
        raise ValueError('Teacher prompt+response exceeds configured context; increase prompt budget')
    return prefix + response_ids, len(prefix)


def align_teacher_response(ids, logprobs, student_prefix_length, teacher_prefix_length, response_length):
    """Reindex teacher tensors to student sequence positions without retokenization."""
    if ids.shape[0] != teacher_prefix_length + response_length or logprobs.shape[0] != ids.shape[0]:
        raise ValueError('Teacher output length mismatch')
    if student_prefix_length < 1 or teacher_prefix_length < 1:
        raise ValueError('Empty prompt cannot align next-token teacher scores')
    # vLLM extraction has already shifted scores left: row P-1 scores response[0].
    # Keep the final dummy row too, matching the existing verl sequence layout.
    start = teacher_prefix_length - 1
    pad = student_prefix_length - 1
    shape = (pad, *ids.shape[1:])
    return (torch.cat([ids.new_zeros(shape), ids[start:]], dim=0),
            torch.cat([logprobs.new_zeros((pad, *logprobs.shape[1:])),
                       logprobs[start:]], dim=0))
