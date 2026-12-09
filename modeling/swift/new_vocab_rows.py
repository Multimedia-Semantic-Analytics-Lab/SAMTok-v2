# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""ms-swift plugin: train only the new vocabulary rows of the input embedding and the output layer.

    swift sft ... --tuner_type lora --custom_register_path modeling/swift/new_vocab_rows.py

Do not pass ``--modules_to_save embed_tokens lm_head``. When the optimizer is created, ``embed_tokens`` and
``lm_head`` are replaced by modules that keep the full tables frozen and train the last ``SAMTOK_NEW_VOCAB_ROWS``
rows (default 4,098: the mask tokens) as two small parameters without weight decay. The two copies of the new rows
are trained separately, so a tied embedding comes out untied.

Every checkpoint gets ``new_vocab_rows.safetensors`` (fp32) next to the LoRA adapter, and a resumed run reloads
it. ``jobs/sft/merge_lora.py`` writes these rows into the base model before merging the adapter.

Under DeepSpeed ZeRO-3 the tables are partitioned. The original modules then stay in place as the frozen lookup
and only the last rows are gathered into the new parameter, which is kept in the dtype of the LoRA weights (ZeRO-3
needs one dtype for all trainable parameters) and computed on every rank (a ZeRO-3 parameter must receive a
gradient on every rank).
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

NEW_ROWS = int(os.environ.get("SAMTOK_NEW_VOCAB_ROWS", "4098"))
SAVE_NAME = "new_vocab_rows.safetensors"
_MIN_VOCAB_ROWS = 50_000
_SUFFIX = "new_rows_weight"


class NewRowsEmbedding(nn.Module):
    """Frozen full-table lookup; ids of the last rows read the trainable table instead."""

    def __init__(self, orig_weight: torch.Tensor, new_rows: int):
        super().__init__()
        self.num_embeddings, self.embedding_dim = orig_weight.shape
        self.offset = self.num_embeddings - new_rows
        self.register_buffer("frozen", orig_weight.detach().clone(), persistent=False)
        self.new_rows_weight = nn.Parameter(orig_weight[self.offset:].detach().clone())

    @property
    def weight(self):
        return self.frozen

    def forward(self, ids):
        out = F.embedding(ids, self.frozen)
        mask = ids >= self.offset
        if mask.any():
            new = F.embedding((ids - self.offset).clamp_min(0), self.new_rows_weight).to(out.dtype)
            out = torch.where(mask.unsqueeze(-1), new, out)
        return out


class NewRowsLMHead(nn.Module):
    """logits = [x @ frozen_old^T | x @ new^T]; only the new block trains."""

    def __init__(self, orig_weight: torch.Tensor, new_rows: int):
        super().__init__()
        self.out_features, self.in_features = orig_weight.shape
        self.offset = self.out_features - new_rows
        self.register_buffer("frozen_old", orig_weight[: self.offset].detach().clone(), persistent=False)
        self.new_rows_weight = nn.Parameter(orig_weight[self.offset:].detach().clone())
        self.bias = None

    @property
    def weight(self):
        # Must stay differentiable: fused linear + cross-entropy kernels compute through this tensor.
        return torch.cat([self.frozen_old, self.new_rows_weight.to(self.frozen_old.dtype)])

    def forward(self, x):
        return torch.cat([F.linear(x, self.frozen_old), F.linear(x, self.new_rows_weight.to(x.dtype))], dim=-1)


class Zero3NewRowsEmbedding(nn.Module):
    """ZeRO-3: the original partitioned embedding answers ids below the offset."""

    def __init__(self, base: nn.Embedding, init_rows: torch.Tensor, offset: int):
        super().__init__()
        self.base = base
        self.offset = offset
        self.num_embeddings, self.embedding_dim = offset + init_rows.shape[0], init_rows.shape[1]
        self.new_rows_weight = nn.Parameter(init_rows)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, ids):
        out = self.base(ids)
        mask = ids >= self.offset
        new = F.embedding((ids - self.offset).clamp_min(0), self.new_rows_weight).to(out.dtype)
        return torch.where(mask.unsqueeze(-1), new, out)


class Zero3NewRowsLMHead(nn.Module):
    """ZeRO-3: logits = [base(x)[:, :offset] | x @ new^T] with the original partitioned head as ``base``."""

    def __init__(self, base: nn.Linear, init_rows: torch.Tensor, offset: int):
        super().__init__()
        self.base = base
        self.offset = offset
        self.out_features, self.in_features = offset + init_rows.shape[0], init_rows.shape[1]
        self.new_rows_weight = nn.Parameter(init_rows)
        self.bias = None

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return torch.cat([self.base(x)[..., : self.offset], F.linear(x, self.new_rows_weight.to(x.dtype))], dim=-1)


def _is_zero3(p) -> bool:
    return getattr(p, "ds_id", None) is not None


def _tail_rows(w, n):
    if not _is_zero3(w):
        return w.data[-n:].detach().clone()
    import deepspeed

    with deepspeed.zero.GatheredParameters([w], modifier_rank=None):
        return w.data[-n:].detach().clone()


def _lora_dtype(model):
    for name, p in model.named_parameters():
        if p.requires_grad and not name.endswith(_SUFFIX):
            return p.dtype
    return None


def convert(model, new_rows: int = NEW_ROWS) -> list[str]:
    """Replace the vocabulary-sized ``embed_tokens`` / ``lm_head`` modules; returns their names."""
    replaced = []
    lora_dtype = _lora_dtype(model)
    for name, module in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ("embed_tokens", "lm_head"):
            continue
        src = getattr(module, "original_module", module)  # peft ModulesToSaveWrapper
        w = getattr(src, "weight", None)
        shape = tuple(getattr(w, "ds_shape", None) or getattr(w, "shape", ())) if w is not None else ()
        if len(shape) != 2 or shape[0] < _MIN_VOCAB_ROWS:
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        is_embedding = isinstance(src, nn.Embedding)
        if _is_zero3(w):
            init = _tail_rows(w, new_rows)
            if tuple(init.shape) != (new_rows, shape[1]):
                raise RuntimeError(f"{name}: gathered rows have shape {tuple(init.shape)}")
            init = init.to(device=w.device, dtype=lora_dtype or init.dtype)
            cls = Zero3NewRowsEmbedding if is_embedding else Zero3NewRowsLMHead
            new_module = cls(src, init, shape[0] - new_rows)
        else:
            cls = NewRowsEmbedding if is_embedding else NewRowsLMHead
            new_module = cls(w.data, new_rows).to(device=w.device)
            # e.g. the hook of enable_input_require_grads that reentrant gradient checkpointing relies on
            new_module._forward_hooks.update(src._forward_hooks)
        setattr(parent, leaf, new_module)
        replaced.append(name)
        print(f"[new_vocab_rows] {name} -> {type(new_module).__name__}: {new_rows} x {shape[1]} trainable "
              f"({new_module.new_rows_weight.dtype}), {shape[0] - new_rows} rows frozen", flush=True)
    return replaced


def new_row_state_dict(model) -> dict[str, torch.Tensor]:
    """fp32 CPU copies of the trainable rows. Collective under ZeRO-3: call it on every rank."""
    params = [(n, p) for n, p in model.named_parameters() if n.endswith(_SUFFIX)]
    partitioned = [p for _, p in params if _is_zero3(p)]
    if partitioned:
        import deepspeed

        with deepspeed.zero.GatheredParameters(partitioned, modifier_rank=None):
            return {n: p.detach().to(torch.float32).cpu() for n, p in params}
    return {n: p.detach().to(torch.float32).cpu() for n, p in params}


def load_new_row_state_dict(model, path: str) -> None:
    """Copy rows saved by :func:`new_row_state_dict` back into a converted model (before DeepSpeed wraps it)."""
    import safetensors.torch

    saved = safetensors.torch.load_file(path)
    params = dict((n, p) for n, p in model.named_parameters() if n.endswith(_SUFFIX))
    if set(saved) != set(params):
        raise KeyError(f"{path} holds {sorted(saved)}, the model has {sorted(params)}")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved[name].to(device=p.device, dtype=p.dtype))
    print(f"[new_vocab_rows] restored {len(params)} tables from {path}", flush=True)


def _install() -> None:
    try:
        import transformers
        from swift.trainers.mixin import SwiftMixin
    except ImportError:
        return
    if getattr(SwiftMixin, "_samtok_new_vocab_rows", False):
        return
    original = SwiftMixin.create_optimizer

    class SaveNewRows(transformers.TrainerCallback):
        def __init__(self, model):
            self.model = model

        def on_save(self, args, state, control, **kwargs):
            import safetensors.torch

            zero3 = any(_is_zero3(p) for n, p in self.model.named_parameters() if n.endswith(_SUFFIX))
            rows = new_row_state_dict(self.model) if zero3 else None
            if not state.is_world_process_zero:
                return control
            ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(ckpt):
                path = os.path.join(ckpt, SAVE_NAME)
                if os.path.exists(path):
                    os.remove(path)
                safetensors.torch.save_file(rows if rows is not None else new_row_state_dict(self.model), path)
                print(f"[new_vocab_rows] saved {path}", flush=True)
            return control

    def create_optimizer(self, model=None):
        m = model if model is not None else self.model
        if not getattr(self, "_samtok_new_vocab_rows_done", False):
            names = convert(m)
            if len(names) < 2:
                raise RuntimeError(f"[new_vocab_rows] expected embed_tokens and lm_head, found {names}")
            resume = getattr(self.args, "resume_from_checkpoint", None)
            if resume and os.path.isfile(os.path.join(resume, SAVE_NAME)):
                load_new_row_state_dict(m, os.path.join(resume, SAVE_NAME))
            self.add_callback(SaveNewRows(m))
            self._samtok_new_vocab_rows_done = True
        optimizer = original(self, model=model)
        # AdamW decays every parameter of a decayed group; embedding rows get none.
        ids = {id(p) for n, p in m.named_parameters() if n.endswith(_SUFFIX)}
        moved = []
        for group in optimizer.param_groups:
            hit = [p for p in group["params"] if id(p) in ids]
            if hit and group.get("weight_decay", 0.0) != 0.0:
                group["params"] = [p for p in group["params"] if id(p) not in ids]
                new_group = {k: v for k, v in group.items() if k != "params"}
                new_group["params"], new_group["weight_decay"] = hit, 0.0
                moved.append(new_group)
        optimizer.param_groups.extend(moved)
        return optimizer

    SwiftMixin.create_optimizer = create_optimizer
    SwiftMixin._samtok_new_vocab_rows = True
    print(f"[new_vocab_rows] training the last {NEW_ROWS} vocabulary rows only", flush=True)


_install()
