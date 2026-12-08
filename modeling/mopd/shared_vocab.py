# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Explicit shared-token contract for the unexpanded Qwen VQA teacher."""
import os


def shared_vocab_limit(student_vocab, teacher_vocab, teacher_rows):
    if not teacher_vocab or any(student_vocab.get(t) != i for t, i in teacher_vocab.items()):
        raise ValueError('VQA teacher must be an exact token-ID subset of the student')
    limit = len(teacher_vocab)
    if set(teacher_vocab.values()) != set(range(limit)) or teacher_rows < limit:
        raise ValueError('Shared VQA vocabulary must be contiguous and fit the teacher weights')
    if len(student_vocab) <= limit:
        raise ValueError('Shared-vocabulary mode expects an unexpanded VQA teacher')
    return limit


def configured_limit():
    limit = int(os.environ['SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE'])
    if limit < 1:
        raise ValueError('Invalid shared VQA vocabulary size')
    return limit


def is_vqa(sample):
    key = sample.get('teacher_key', sample.get('data_source'))
    return (key.item() if hasattr(key, 'item') else key) == 'vqa'


def check_ids(ids, limit, label):
    bad = next((int(i) for i in ids if not 0 <= int(i) < limit), None)
    if bad is not None:
        raise ValueError(f'{label}: token {bad} is outside shared VQA vocabulary [0, {limit})')


def restrict_sampling(params, limit):
    params = dict(params)
    allowed = params.get('allowed_token_ids')
    params['allowed_token_ids'] = (list(range(limit)) if allowed is None else
                                   [i for i in allowed if 0 <= i < limit])
    if not params['allowed_token_ids']:
        raise ValueError('Empty VQA allowed-token intersection')
    return params
