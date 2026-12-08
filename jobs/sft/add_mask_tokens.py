# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Add the SAMTok-v2 mask tokens to a Hugging Face VLM checkpoint (the starting point of stage-1 SFT).

Adds ``<|mt_start|>``, ``<|mt_0000|>`` ... ``<|mt_{K*D-1}|>``, ``<|mt_end|>`` as regular (non-special) tokens and
resizes the embeddings. The new rows of the input embedding (and of the output layer when it is not tied) are drawn
to look like the existing vocabulary: per-dimension mean and std of the old rows, each row rescaled to their mean
norm. Near-identical small rows would leave the mask tokens indistinguishable for thousands of steps.

    python jobs/sft/add_mask_tokens.py --src Qwen/Qwen3.5-4B --dst <dir>/Qwen3.5-4B-MT2048x2
    python jobs/sft/add_mask_tokens.py --src <checkpoint with mask tokens> --dst <dir> --reinit   # re-draw only
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from tokenizers import AddedToken
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datalib.mask_tokens import mask_vocab  # noqa: E402

SEED = 20260903


def norm_matched_rows(old: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """``n`` rows drawn per dimension from the old rows' mean and std, rescaled to the old rows' mean norm."""
    idx = torch.randperm(old.shape[0], generator=torch.Generator().manual_seed(seed))[:32768].to(old.device)
    sample = old[idx].float()
    mean, std, norm = sample.mean(0).cpu(), sample.std(0).cpu(), sample.norm(dim=1).mean().cpu()
    new = mean + std * torch.randn(n, old.shape[1], generator=torch.Generator().manual_seed(seed))
    return new * (norm / new.norm(dim=1, keepdim=True))


@torch.no_grad()
def init_new_rows(model, n: int) -> None:
    tables = [model.get_input_embeddings().weight]
    output = model.get_output_embeddings()
    if output is not None and output.weight.data_ptr() != tables[0].data_ptr():
        tables.append(output.weight)
    for role, w in enumerate(tables):
        w[-n:] = norm_matched_rows(w[:-n], n, SEED + role).to(w.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="Hugging Face checkpoint (local dir or hub id)")
    parser.add_argument("--dst", required=True)
    parser.add_argument("--codebook-size", type=int, default=2048)
    parser.add_argument("--codebook-depth", type=int, default=2)
    parser.add_argument("--reinit", action="store_true", help="the tokens already exist: only re-draw their rows")
    args = parser.parse_args()

    tokens = mask_vocab(args.codebook_size, args.codebook_depth)
    processor = AutoProcessor.from_pretrained(args.src)
    tokenizer = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(args.src, dtype=torch.bfloat16)
    if args.reinit:
        ids = tokenizer.convert_tokens_to_ids(tokens)
        if ids != list(range(len(tokenizer) - len(tokens), len(tokenizer))):
            raise SystemExit("the mask tokens are not the last rows of the vocabulary")
    else:
        added = tokenizer.add_tokens(
            [AddedToken(t, lstrip=False, rstrip=False, single_word=False, normalized=False) for t in tokens],
            special_tokens=False,
        )
        if added != len(tokens):
            raise SystemExit(f"{len(tokens) - added} mask tokens already exist in {args.src}; use --reinit")
        model.resize_token_embeddings(len(tokenizer))
    init_new_rows(model, len(tokens))

    # Stop generation at the end of the assistant turn. Some Qwen3.5 checkpoints ship without a
    # generation_config.json, and the one derived from config.json only stops at <|endoftext|>.
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if im_end not in eos:
        model.generation_config = GenerationConfig(
            bos_token_id=eot, pad_token_id=eot, eos_token_id=[im_end, eot], do_sample=True, temperature=1.0, top_p=0.95, top_k=20
        )

    os.makedirs(args.dst, exist_ok=True)
    processor.save_pretrained(args.dst)
    model.save_pretrained(args.dst)
    print(f"{len(tokens)} mask-token rows initialized; vocab {len(tokenizer)} -> {args.dst}")


if __name__ == "__main__":
    main()
