# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""VQA-only sampling restriction and teacher guard; response IDs are never retokenized."""
from contextvars import ContextVar

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from modeling.mopd import split_prompt
from modeling.mopd.shared_vocab import check_ids, configured_limit, is_vqa, restrict_sampling

_vqa_limit = ContextVar('mopd_vqa_limit', default=None)


class SharedVocabSingleTurnAgentLoop(SingleTurnAgentLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.config.distillation.distillation_loss.loss_mode != 'k1':
            raise ValueError('Shared VQA teacher currently supports k1 sampled-token loss only')

    async def apply_chat_template(self, *args, **kwargs):
        ids = await super().apply_chat_template(*args, **kwargs)
        limit = _vqa_limit.get()
        if limit is not None:
            check_ids(ids, limit, 'VQA rollout prompt')
        return ids

    async def run(self, sampling_params, priority=0, **kwargs):
        limit = configured_limit() if is_vqa(kwargs) else None
        if limit is not None and self.enable_continuous_token:
            raise ValueError('Shared VQA route requires continuous token mode disabled')
        token = _vqa_limit.set(limit)
        try:
            params = restrict_sampling(sampling_params, limit) if limit is not None else dict(sampling_params)
            output = await super().run(params, priority=priority, **kwargs)
            if limit is not None:
                check_ids(output.prompt_ids, limit, 'VQA rollout prompt')
                check_ids(output.response_ids, limit, 'VQA rollout response')
            return output
        finally:
            _vqa_limit.reset(token)


def teacher_sequence(worker, output, prompt_ids, response_ids, sample_kwargs):
    if is_vqa(sample_kwargs):
        limit = configured_limit()
        check_ids(prompt_ids, limit, 'VQA teacher prompt')
        check_ids(response_ids, limit, 'VQA teacher response')
        # Score the same conditioning and sampled IDs. Common IDs have exact semantics.
        return prompt_ids + response_ids, len(prompt_ids)
    return split_prompt.teacher_sequence(worker, output, prompt_ids, response_ids, sample_kwargs)


align_teacher_response = split_prompt.align_teacher_response
