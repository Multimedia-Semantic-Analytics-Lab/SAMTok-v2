# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Merge a Stage 2 ms-swift LoRA checkpoint into a full Hugging Face checkpoint.

    python jobs/sft/merge_lora.py --base <model the run started from> --checkpoint <run>/checkpoint-<N> --out <dir>

If the checkpoint holds ``new_vocab_rows.safetensors`` (Joint SFT and Expert-SFT, ``modeling/swift/new_vocab_rows.py``),
those rows are first written into a copy of the base; a tied output layer is untied, its new rows being the trained
output rows. The adapter is then merged with PEFT. Tokenizer, processor, generation config and chat template are the
base's. The original vocabulary rows of the input embedding and output layer are checked to be bit-identical to the
base, and the new rows to equal the trained ones (or, without new rows, the base's).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

NEW_ROWS_FILES = ("new_vocab_rows.safetensors", "sharded_vocab_new_rows.safetensors")
TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json")


def weight_map(model_dir: str) -> dict[str, str]:
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    shards = [f for f in os.listdir(model_dir) if f.endswith(".safetensors")]
    if len(shards) != 1:
        raise FileNotFoundError(f"{model_dir}: no safetensors index and {len(shards)} shards")
    with safe_open(os.path.join(model_dir, shards[0]), framework="pt") as f:
        return dict.fromkeys(f.keys(), shards[0])


def vocab_keys(index: dict[str, str]) -> dict:
    embed = [k for k in index if k.endswith("embed_tokens.weight") and "visual" not in k]
    head = [k for k in index if k.endswith("lm_head.weight")]
    if len(embed) != 1 or len(head) > 1:
        raise KeyError(f"cannot identify the vocabulary tables: {embed} {head}")
    return {"embed": embed[0], "head": head[0] if head else "lm_head.weight", "tied": not head}


def load_new_rows(checkpoint: str, keys: dict) -> dict[str, torch.Tensor]:
    path = next((os.path.join(checkpoint, n) for n in NEW_ROWS_FILES if os.path.exists(os.path.join(checkpoint, n))), None)
    if path is None:
        return {}
    rows = {}
    for name, t in load_file(path).items():
        rows[keys["head"] if "lm_head" in name else keys["embed"] if "embed_tokens" in name else name] = t
    if set(rows) != {keys["embed"], keys["head"]}:
        raise KeyError(f"{path}: unexpected tensors {sorted(rows)}")
    return rows


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def patch_base(base: str, dst: str, rows: dict, index: dict, keys: dict) -> None:
    """Copy ``base`` to ``dst`` with the last rows of the vocabulary tables replaced by ``rows``."""
    os.makedirs(dst)
    hot = {index[k] for k in rows if k in index}
    for name in os.listdir(base):
        src, out = os.path.join(base, name), os.path.join(dst, name)
        if os.path.isdir(src):
            shutil.copytree(src, out)
        elif name in hot:
            continue
        elif name.endswith(".safetensors"):
            _link_or_copy(src, out)
        else:
            shutil.copy2(src, out)
    for shard in sorted(hot):
        tensors = load_file(os.path.join(base, shard))
        for key in (k for k in rows if index.get(k) == shard):
            w = tensors[key]
            new = rows[key].to(w.dtype)
            if new.shape[1] != w.shape[1] or new.shape[0] >= w.shape[0]:
                raise ValueError(f"{key}: rows {tuple(new.shape)} do not fit {tuple(w.shape)}")
            w[-new.shape[0]:] = new
            print(f"[merge] {key}: rows {w.shape[0] - new.shape[0]}..{w.shape[0] - 1} <- trained rows ({shard})")
        if keys["tied"] and keys["embed"] in tensors:
            base_embed = load_file(os.path.join(base, shard))[keys["embed"]]
            head = base_embed.clone()
            new = rows[keys["head"]].to(head.dtype)
            head[-new.shape[0]:] = new
            tensors[keys["head"]] = head
            print(f"[merge] {keys['head']}: untied from {keys['embed']}, last {new.shape[0]} rows <- trained rows")
        save_file(tensors, os.path.join(dst, shard), metadata={"format": "pt"})
    if keys["tied"]:
        index_path = os.path.join(dst, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                idx = json.load(f)
            idx["weight_map"][keys["head"]] = index[keys["embed"]]
            with open(index_path, "w") as f:
                json.dump(idx, f, indent=2)
        config_path = os.path.join(dst, "config.json")
        with open(config_path) as f:
            config = json.load(f)

        def untie(c):
            if isinstance(c, dict):
                if "tie_word_embeddings" in c:
                    c["tie_word_embeddings"] = False
                for v in c.values():
                    untie(v)

        untie(config)
        config["tie_word_embeddings"] = False
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)


def read_rows(model_dir: str, role: str, tail: int) -> tuple[torch.Tensor, torch.Tensor]:
    index = weight_map(model_dir)
    keys = vocab_keys(index)
    key = keys[role] if keys[role] in index else keys["embed"]
    with safe_open(os.path.join(model_dir, index[key]), framework="pt") as f:
        w = f.get_tensor(key)
    return w[:-tail], w[-tail:]


def verify(base: str, merged: str, rows: dict, keys: dict, n_new: int) -> bool:
    ok = True
    for role in ("embed", "head"):
        trained = rows.get(keys[role])
        tail = trained.shape[0] if trained is not None else n_new
        base_old, base_new = read_rows(base, role, tail)
        old, new = read_rows(merged, role, tail)
        frozen = torch.equal(base_old, old)
        if trained is None:
            same = torch.equal(base_new, new)
            print(f"[verify] {keys[role]}: original rows bit-identical={frozen}, new rows unchanged={same}")
            ok &= frozen and same
        else:
            restored = torch.equal(new, trained.to(new.dtype))
            moved = (trained.float() - base_new.float()).abs().max().item()
            print(f"[verify] {keys[role]}: original rows bit-identical={frozen}, new rows == trained={restored}, "
                  f"max |trained - start| = {moved:.4g}")
            ok &= frozen and restored and moved > 0
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="the Hugging Face checkpoint the run started from")
    parser.add_argument("--checkpoint", required=True, help="ms-swift checkpoint directory (adapter_model.safetensors)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu", help="cpu (default) or e.g. cuda:0")
    parser.add_argument("--new-rows", type=int, default=4098, help="mask-token rows checked when none were trained")
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, GenerationConfig

    base = args.base
    if not os.path.isdir(base):
        from huggingface_hub import snapshot_download

        base = snapshot_download(base)
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists")
    index = weight_map(base)
    keys = vocab_keys(index)
    rows = load_new_rows(args.checkpoint, keys)
    source = base
    staging = args.out.rstrip("/") + ".patched_base"
    if rows:
        shutil.rmtree(staging, ignore_errors=True)
        patch_base(base, staging, rows, index, keys)
        source = staging

    torch.set_num_threads(min(16, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(source)
    config = AutoConfig.from_pretrained(source)
    text_config = getattr(config, "text_config", config)
    if getattr(text_config, "mtp_num_hidden_layers", 0):
        text_config.mtp_num_hidden_layers = 0
    config.eos_token_id = text_config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = text_config.pad_token_id = tokenizer.pad_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        source, config=config, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=args.device)
    model = PeftModel.from_pretrained(model, args.checkpoint, is_trainable=False, torch_device=args.device)
    print("[merge] merging the LoRA adapter", flush=True)
    model = model.merge_and_unload(safe_merge=True)
    model.generation_config = GenerationConfig.from_pretrained(source)
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(args.out)
    AutoProcessor.from_pretrained(source).save_pretrained(args.out)
    for name in TEMPLATE_FILES:
        if os.path.exists(os.path.join(base, name)):
            shutil.copy2(os.path.join(base, name), os.path.join(args.out, name))
    with open(os.path.join(base, "tokenizer_config.json")) as f:
        base_template = json.load(f).get("chat_template")
    if base_template is not None:
        path = os.path.join(args.out, "tokenizer_config.json")
        with open(path) as f:
            tokenizer_config = json.load(f)
        tokenizer_config["chat_template"] = base_template
        with open(path, "w") as f:
            json.dump(tokenizer_config, f, ensure_ascii=False, indent=2)
    if rows:
        shutil.rmtree(staging)

    ok = verify(base, args.out, rows, keys, args.new_rows)
    with open(os.path.join(args.out, "merge_report.json"), "w") as f:
        json.dump({"base": os.path.abspath(base), "checkpoint": os.path.abspath(args.checkpoint),
                   "new_vocab_rows_trained": bool(rows), "verified": ok}, f, indent=2)
    print(f"[merge] {'PASS' if ok else 'FAIL'}: {args.out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
