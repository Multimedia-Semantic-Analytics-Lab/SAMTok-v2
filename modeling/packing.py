# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Forward step for packed Qwen3.5-VL SFT on Megatron-Bridge.

A micro-batch arrives as padded rows, one per conversation, with an attention mask of the real tokens. The
rows are laid out as one THD sequence with per-conversation boundaries (``cu_seqlens``, each conversation
padded only to the tensor-parallel multiple):

* the model strips the padding of the token embeddings and of the per-row M-RoPE positions (computed per
  conversation, each starting at 0) with the same layout;
* full attention and the gated-DeltaNet layers (convolution and recurrent state) restart at each boundary;
* labels and the loss mask are laid out the same way; labels never cross a boundary because they were
  shifted within each row.

Unlike the stock Qwen3-VL step, padding is never computed: a row's padding is dropped, not kept as part of
its sub-sequence.
"""

from __future__ import annotations

from typing import Iterable

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import preprocess_packed_seqs
from megatron.bridge.models.qwen_vl.qwen3_vl_step import get_batch
from megatron.bridge.training.losses import create_masked_next_token_loss_function
from megatron.bridge.training.state import GlobalState
from megatron.bridge.training.utils.pg_utils import get_pg_collection
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.utils import get_model_config


def pack_rows(tensor: torch.Tensor, attention_mask: torch.Tensor, pg_collection) -> torch.Tensor:
    """(B, S) row tensor -> (1, T) packed layout matching the model's packed token order."""
    return preprocess_packed_seqs(tensor, attention_mask, pre_process=True, pg_collection=pg_collection)[0].reshape(1, -1)


def forward_step(state: GlobalState, data_iterator: Iterable, model, return_schedule_plan: bool = False):
    if return_schedule_plan:
        raise NotImplementedError("packed SFT does not support MoE schedule plans")
    pg = get_pg_collection(model)
    config = get_model_config(model)
    use_mtp = (getattr(config, "mtp_num_layers", None) or 0) > 0

    timers = state.timers
    timers("batch-generator", log_level=2).start()
    with state.straggler_timer(bdata=True):
        tokens, labels, loss_mask, attention_mask, _, visual = get_batch(
            data_iterator, state.cfg, use_mtp, is_first_pp_stage=is_pp_first_stage(pg.pp), is_last_pp_stage=is_pp_last_stage(pg.pp)
        )
    timers("batch-generator").stop()

    attention_mask = attention_mask.bool()
    _, packed_seq_params = preprocess_packed_seqs(tokens, attention_mask, pre_process=False, pg_collection=pg)
    if labels is not None:
        labels = pack_rows(labels, attention_mask, pg)
        loss_mask = pack_rows(loss_mask, attention_mask, pg)

    forward_args = {
        "input_ids": tokens,
        "attention_mask": attention_mask,
        "labels": labels,
        "loss_mask": loss_mask,
        "position_ids": None,  # M-RoPE positions are computed in the model, per row
        "packed_seq_params": packed_seq_params,
    }
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        if key in visual:
            forward_args[key] = visual[key]

    with state.straggler_timer:
        output_tensor = model(**forward_args)
    loss_function = create_masked_next_token_loss_function(
        loss_mask, state.cfg.rerun_state_machine.check_for_nan_in_loss, state.cfg.rerun_state_machine.check_for_spiky_loss
    )
    return output_tensor, loss_function
