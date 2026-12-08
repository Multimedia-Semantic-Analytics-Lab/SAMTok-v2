# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Packed SFT data for SAMTok-v2 on Megatron-Bridge (see datalib/sft_data.py for the record format).

Each micro-batch holds whole packs. The collate turns their conversations into padded rows whose attention
mask marks the real tokens; :mod:`modeling.packing` then lays the rows out as one packed (THD) sequence.
Object tokens (``<|mt_start|><|mt_XXXX|>...``) are ordinary vocabulary entries.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from megatron.bridge.data.datasets.utils import IGNORE_INDEX
from megatron.bridge.data.vlm_datasets.token_utils import extract_skipped_token_ids
from megatron.bridge.data.vlm_processing import build_assistant_loss_mask
from megatron.bridge.training.config import DatasetBuildContext, DatasetProvider
from megatron.bridge.training.utils.visual_inputs import GenericVisualInputs
from transformers import AutoProcessor

from datalib.image_pool import KeyedImagePool
from datalib.sft_data import IMAGE_FACTOR, MIN_IMAGE_TOKENS, PackedSFTDataset

logger = logging.getLogger(__name__)
END_OF_TURN = "<|im_end|>"


def train_on_end_of_turn(batch: Dict[str, Any], end_id: int) -> Dict[str, Any]:
    """Add the ``<|im_end|>`` that closes each assistant span to the loss.

    The assistant loss mask leaves ``<|im_end|>`` out, so a model trained on it never learns to stop.
    ``labels[:, p]`` predicts ``input_ids[:, p + 1]``; whenever the previous position is trained and the
    next input token is ``<|im_end|>``, train position ``p`` on it as well.
    """
    input_ids, labels, loss_mask = batch["input_ids"], batch["labels"], batch["loss_mask"]
    next_is_end = torch.zeros_like(loss_mask, dtype=torch.bool)
    next_is_end[:, :-1] = input_ids[:, 1:] == end_id
    prev_trained = torch.zeros_like(next_is_end)
    prev_trained[:, 1:] = loss_mask[:, :-1] > 0
    closing = next_is_end & prev_trained & (loss_mask == 0)
    labels[closing] = end_id
    loss_mask[closing] = 1.0
    return batch


def collate_conversations(examples: List[Dict[str, Any]], processor: Any, max_image_tokens: int) -> Dict[str, Any]:
    """Conversations with already resized images -> padded rows, labels and loss mask (assistant turns only).

    Labels are shifted within each row, so no position predicts a token of another conversation.
    """
    texts = [processor.apply_chat_template(e["conversation"], tokenize=False) for e in examples]
    images = [part["image"] for e in examples for msg in e["conversation"] for part in msg["content"] if part["type"] == "image"]
    kwargs = {"text": texts, "padding": True, "return_tensors": "pt"}
    if images:
        # The images already fit this budget, so the processor keeps their size (and the measured lengths hold).
        kwargs.update(images=images, min_pixels=MIN_IMAGE_TOKENS * IMAGE_FACTOR**2, max_pixels=max_image_tokens * IMAGE_FACTOR**2)
    batch = dict(processor(**kwargs))

    lengths = batch["attention_mask"].sum(1).tolist()
    for e, n in zip(examples, lengths):
        if "length" in e and n > e["length"]:  # a longer example can push its pack over the capacity
            logger.warning("collated length %d > indexed length %d; re-measure the data", n, e["length"])

    skipped = extract_skipped_token_ids(processor)
    loss_mask = torch.stack(
        [build_assistant_loss_mask(e["conversation"], ids, processor, skipped) for e, ids in zip(examples, batch["input_ids"])]
    )
    labels = torch.cat([batch["input_ids"][:, 1:], torch.full_like(batch["input_ids"][:, :1], IGNORE_INDEX)], dim=1)
    if skipped.numel() > 0:
        labels = labels.masked_fill(torch.isin(labels, skipped), IGNORE_INDEX)
    loss_mask = torch.cat([loss_mask[:, 1:], torch.zeros_like(loss_mask[:, :1])], dim=1)
    batch["labels"] = labels.masked_fill(loss_mask == 0, IGNORE_INDEX)
    batch["loss_mask"] = loss_mask
    batch["attention_mask"] = batch["attention_mask"].bool()
    seq_len = batch["input_ids"].shape[1]
    batch["position_ids"] = torch.arange(seq_len).unsqueeze(0).expand(len(examples), -1).clone()
    batch = train_on_end_of_turn(batch, processor.tokenizer.convert_tokens_to_ids(END_OF_TURN))

    batch["visual_inputs"] = GenericVisualInputs(
        pixel_values=batch.pop("pixel_values", None), image_grid_thw=batch.pop("image_grid_thw", None)
    )
    return batch


@dataclass(kw_only=True)
class PackedSFTProvider(DatasetProvider):
    """Packs of JSONL conversations (``<jsonl>.index.npz`` from ``jobs/data/measure_lengths.py``), with
    images from keyed TFRecords (``image_tfrecord_globs``) or files under ``image_folder``."""

    seq_length: int  # pack capacity in tokens
    hf_processor_path: str
    train_data_path: str
    image_tfrecord_globs: List[str] = field(default_factory=list)
    image_folder: Optional[str] = None
    max_image_tokens: int = 2048
    seed: int = 1234
    # The packed step needs the attention mask that marks the real tokens of each row.
    skip_getting_attention_mask_from_dataset: bool = False
    dataloader_type: Optional[str] = "single"

    def build_datasets(self, context: DatasetBuildContext):
        processor = AutoProcessor.from_pretrained(self.hf_processor_path)
        train = PackedSFTDataset(
            self.train_data_path, context.train_samples, self.seq_length,
            KeyedImagePool(self.image_tfrecord_globs, self.image_folder).preload(), processor, self.max_image_tokens, self.seed,
        )
        logger.info("packed %d records into %d packs of <= %d tokens", int((train.index.lengths <= self.seq_length).sum()),
                    len(train.packs), self.seq_length)
        return train, None, None
