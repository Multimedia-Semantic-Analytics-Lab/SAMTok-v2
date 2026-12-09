# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Megatron-SWIFT plugin: freeze original vocabulary rows and train only the newly added mask-token rows.

Keeps the pretrained rows of ``word_embeddings`` and ``output_layer`` as non-trainable weights and attaches a
standalone trainable parameter ``new_rows`` (shape ``[N, H]``, default ``N=4098``) to each table. DDP gradient
buffers, data-parallel communication, and distributed-optimizer shards then cover only the new rows instead of
the full vocabulary, and the output-layer weight-gradient GEMM is computed only for ``new_rows``.

Constraints (megatron-core 0.16.1, ms-swift 4.3.1):
  * TP=1 and untied embeddings/output weights only (tied models such as Qwen3.5-4B train the whole table with
    this plugin disabled).
  * ``VocabParallelEmbedding.forward`` must be patched at class level: ``mcore_bridge`` swaps that class method
    per call to inject image embeddings and captures the class attribute as ``origin_forward``.
  * After every ``optimizer.step()``, ``new_rows`` are copied back into the tail of each frozen table so saved
    Megatron checkpoints hold merged weights and ``swift export --to_hf`` works unchanged.

Environment variables:
  SAMTOK_NEW_VOCAB_MCORE=1      enable the split-table plugin
  SAMTOK_NEW_VOCAB_ROWS=4098    number of trailing vocabulary rows to train
  SAMTOK_NEW_VOCAB_REINIT=1     optional: re-draw new rows to match old-row per-dim mean/std and mean norm
                                after loading a checkpoint that lacks ``new_rows`` (also works standalone when
                                SAMTOK_NEW_VOCAB_MCORE=0)
  SAMTOK_NEW_VOCAB_LR_MULT=<m>  optional: give ``new_rows`` their own param group at ``m * lr``
  SAMTOK_NEW_VOCAB_SNAPSHOT=1   optional: atexit self-check that old rows are bit-identical and tail == new_rows
"""

from __future__ import annotations

import atexit
import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

NEW_ROWS = int(os.environ.get("SAMTOK_NEW_VOCAB_ROWS", "4098"))
_MIN_VOCAB_ROWS = 50_000
NEW_PARAM = "new_rows"
_TARGET_LEAVES = ("word_embeddings", "output_layer")
_REINIT_SEED = 20260903

_CONVERTED: list[tuple[str, nn.Module]] = []
_SD_INCLUDE_NEW_ROWS = True
_SNAPSHOTS: list[tuple[str, nn.Module, torch.Tensor]] = []


class _SplitVocabLinear(torch.autograd.Function):
    """Compute ``x @ [W_old ; W_new]^T`` into one buffer; backward computes dgrad for both and wgrad for W_new."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_old: torch.Tensor, w_new: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        v_old = w_old.shape[0]
        out = x2.new_empty((x2.shape[0], v_old + w_new.shape[0]))
        # Column slices of a row-major buffer remain cuBLAS-valid (unit trailing stride, ld = V).
        torch.matmul(x2, w_old.t(), out=out[:, :v_old])
        torch.matmul(x2, w_new.t(), out=out[:, v_old:])
        ctx.save_for_backward(x2, w_old, w_new)
        ctx.lead = lead
        return out.view(*lead, out.shape[-1])

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        x2, w_old, w_new = ctx.saved_tensors
        v_old = w_old.shape[0]
        g2 = g.reshape(-1, g.shape[-1])
        gx = torch.matmul(g2[:, :v_old], w_old)
        gx.addmm_(g2[:, v_old:], w_new)
        g_new = torch.matmul(g2[:, v_old:].t(), x2)
        return gx.view(*ctx.lead, gx.shape[-1]), None, g_new


def dual_lookup(
    ids: torch.Tensor,
    table: torch.Tensor,
    new_rows: torch.Tensor,
    offset: int,
    deterministic: bool = False,
) -> torch.Tensor:
    """Look up ``ids < offset`` from frozen ``table`` and ``ids >= offset`` from trainable ``new_rows``."""
    out = table[ids] if deterministic else F.embedding(ids, table)
    new = F.embedding((ids - offset).clamp_min(0), new_rows)
    return torch.where((ids >= offset).unsqueeze(-1), new, out)


def _emb_forward(self, input_: torch.Tensor) -> torch.Tensor:
    from megatron.core.tensor_parallel.mappings import (
        reduce_from_tensor_model_parallel_region,
        reduce_scatter_to_sequence_parallel_region,
    )

    out = dual_lookup(input_, self.weight, self.new_rows, self._sv_offset, self.deterministic_mode)
    if self.reduce_scatter_embeddings:
        out = out.transpose(0, 1).contiguous()
        return reduce_scatter_to_sequence_parallel_region(out, group=self.tp_group)
    return reduce_from_tensor_model_parallel_region(out, group=self.tp_group)


def _out_forward(self, input_: torch.Tensor, weight=None, runtime_gather_output=None, **kwargs):
    assert weight is None or weight is self.weight, "[new_vocab_rows_mcore] tied embeddings are unsupported"
    # Pass only the frozen prefix [:offset] so logits width stays V and mask labels hit new_rows.
    logits = _SplitVocabLinear.apply(input_, self.weight[: self._sv_offset], self.new_rows)
    return logits, (self.bias if self.skip_bias_add else None)


_ORIG_EMB_FORWARD = None


def _install_class_dispatch() -> None:
    global _ORIG_EMB_FORWARD
    from megatron.core.tensor_parallel import VocabParallelEmbedding

    if getattr(VocabParallelEmbedding, "_samtok_new_vocab_dispatch", False):
        return
    _ORIG_EMB_FORWARD = VocabParallelEmbedding.forward

    def forward(self, input_):
        if hasattr(self, NEW_PARAM):
            return _emb_forward(self, input_)
        return _ORIG_EMB_FORWARD(self, input_)

    VocabParallelEmbedding.forward = forward
    VocabParallelEmbedding._samtok_new_vocab_dispatch = True


def _make_sharded_state_dict(mod: nn.Module, orig):
    from megatron.core.utils import make_sharded_tensor_for_checkpoint

    def sharded_state_dict(prefix="", sharded_offsets=(), metadata=None):
        sd = orig(prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata)
        key = f"{prefix}{NEW_PARAM}"
        if _SD_INCLUDE_NEW_ROWS:
            if key not in sd:
                sd[key] = make_sharded_tensor_for_checkpoint(
                    mod.new_rows,
                    key,
                    prepend_offsets=sharded_offsets,
                    tp_group=mod.tp_group,
                    dp_cp_group=(metadata or {}).get("dp_cp_group"),
                )
        else:
            sd.pop(key, None)
        return sd

    return sharded_state_dict


def convert(model: nn.Module, new_rows: int = NEW_ROWS) -> list[str]:
    """Freeze vocab tables, attach ``new_rows``, and patch forward + sharded_state_dict."""
    done: list[str] = []
    for name, mod in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in _TARGET_LEAVES or hasattr(mod, NEW_PARAM):
            continue
        w = getattr(mod, "weight", None)
        if not isinstance(w, nn.Parameter) or w.ndim != 2 or w.shape[0] < _MIN_VOCAB_ROWS:
            continue
        tp = getattr(mod, "tp_group", None)
        assert tp is None or tp.size() == 1, "[new_vocab_rows_mcore] TP>1 is unsupported"
        off = w.shape[0] - new_rows
        assert off > 0, f"[new_vocab_rows_mcore] vocab rows ({w.shape[0]}) <= new_rows ({new_rows})"
        w.requires_grad_(False)
        mod.new_rows = nn.Parameter(w.data[off:].clone())
        mod._sv_offset = off
        if leaf == "word_embeddings":
            _install_class_dispatch()
        else:
            mod.forward = types.MethodType(_out_forward, mod)
        if hasattr(mod, "sharded_state_dict"):
            mod.sharded_state_dict = _make_sharded_state_dict(mod, mod.sharded_state_dict)
        _CONVERTED.append((name, mod))
        done.append(name)
        print(
            f"[new_vocab_rows_mcore] {name}: table {tuple(w.shape)} frozen, "
            f"{NEW_PARAM} {tuple(mod.new_rows.shape)} trainable",
            flush=True,
        )
    return done


def reinit_from_tables() -> None:
    for _, mod in _CONVERTED:
        mod.new_rows.data.copy_(mod.weight.data[mod._sv_offset :])


def sync_tables() -> None:
    for _, mod in _CONVERTED:
        mod.weight.data[mod._sv_offset :].copy_(mod.new_rows.data)


def norm_matched_rows(old: torch.Tensor, n: int, seed: int) -> tuple[torch.Tensor, float, float]:
    """Draw ``n`` rows matching the old rows' per-dim mean/std, rescaled to their mean L2 norm."""
    k_sample = min(32768, old.shape[0])
    idx = torch.randperm(old.shape[0], generator=torch.Generator().manual_seed(seed))[:k_sample].to(old.device)
    sample = old[idx].float()
    mean, std = sample.mean(0), sample.std(0)
    target_norm = sample.norm(dim=1).mean()
    g = torch.Generator(device="cpu").manual_seed(seed)
    new = mean.cpu() + std.cpu() * torch.randn(n, old.shape[1], generator=g)
    new = new * (target_norm.cpu() / new.norm(dim=1, keepdim=True).clamp_min(1e-12))
    k = min(256, n)
    cos_m = F.normalize(new[:k], dim=1)
    cos = (cos_m @ cos_m.T)[~torch.eye(k, dtype=torch.bool)].mean().item() if k > 1 else 0.0
    return new, target_norm.item(), cos


def reinit_tables_standalone(model: nn.Module, new_rows: int = NEW_ROWS, seed: int = _REINIT_SEED) -> int:
    """Re-draw the trailing ``new_rows`` rows in place when the split-table plugin is off."""
    n_done = 0
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if (
            name.rsplit(".", 1)[-1] not in _TARGET_LEAVES
            or not isinstance(w, nn.Parameter)
            or w.ndim != 2
            or w.shape[0] < _MIN_VOCAB_ROWS
        ):
            continue
        off = w.shape[0] - new_rows
        role = 1 if name.rsplit(".", 1)[-1] == "output_layer" else 0
        new, norm, cos = norm_matched_rows(w.data[:off], new_rows, seed + role)
        w.data[off:].copy_(new.to(device=w.device, dtype=w.dtype))
        print(
            f"[new_vocab_rows_mcore] REINIT(standalone) {name}: {new_rows} rows, "
            f"norm {norm:.3f}, pairwise cos {cos:.3f}",
            flush=True,
        )
        n_done += 1
    return n_done


def reinit_norm_matched(seed: int = _REINIT_SEED) -> None:
    """Re-draw ``new_rows`` and sync back to the frozen table; seed offset by table role for PP safety."""
    for name, mod in _CONVERTED:
        old = mod.weight.data[: mod._sv_offset]
        n = mod.new_rows.shape[0]
        role = 1 if name.rsplit(".", 1)[-1] == "output_layer" else 0
        new, target_norm, cos = norm_matched_rows(old, n, seed + role)
        mod.new_rows.data.copy_(new.to(device=mod.new_rows.device, dtype=mod.new_rows.dtype))
        mod.weight.data[mod._sv_offset :].copy_(mod.new_rows.data)
        print(
            f"[new_vocab_rows_mcore] REINIT {name}: {n} rows, "
            f"norm {target_norm:.3f}, pairwise cos {cos:.3f}",
            flush=True,
        )


def _ckpt_has_new_rows(load_dir: str) -> bool:
    from megatron.core import dist_checkpointing

    tracker = os.path.join(load_dir, "latest_checkpointed_iteration.txt")
    try:
        with open(tracker) as f:
            it = int(f.read().strip())
    except Exception:
        return False
    try:
        meta = dist_checkpointing.load_tensors_metadata(os.path.join(load_dir, f"iter_{it:07d}"))
    except Exception as e:
        print(f"[new_vocab_rows_mcore] metadata read failed ({e}); assuming no {NEW_PARAM}", flush=True)
        return False
    return any(k.endswith("." + NEW_PARAM) for k in meta)


def _verify_snapshots() -> None:
    for name, mod, snap in _SNAPSHOTS:
        try:
            old = mod.weight.detach()[: mod._sv_offset]
            d_old = (old.cpu().float() - snap.float()).abs().max().item()
            d_tail = (mod.weight.detach()[mod._sv_offset :].float() - mod.new_rows.detach().float()).abs().max().item()
            ok = d_old == 0.0 and d_tail == 0.0
            print(
                f"[new_vocab_rows_mcore] SNAPSHOT_{'OK' if ok else 'FAIL'} {name}: "
                f"max|d(old_rows)|={d_old:.3e} max|table_tail-new_rows|={d_tail:.3e}",
                flush=True,
            )
        except Exception as e:
            print(f"[new_vocab_rows_mcore] snapshot check error {name}: {e}", flush=True)


def _install_reinit_only() -> None:
    try:
        from swift.megatron.trainers import base as _tb
    except Exception:
        return
    if getattr(_tb, "_samtok_new_vocab_reinit_only", False):
        return
    _orig_load = _tb.load_mcore_checkpoint

    def load_mcore_checkpoint(args, ddp_models, optimizer=None, opt_param_scheduler=None, load_arg="mcore_model", **kw):
        out = _orig_load(args, ddp_models, optimizer, opt_param_scheduler, load_arg=load_arg, **kw)
        models = ddp_models if isinstance(ddp_models, (list, tuple)) else [ddp_models]
        n = sum(reinit_tables_standalone(m) for m in models)
        if n and optimizer is not None and (getattr(args, "bf16", False) or getattr(args, "fp16", False)):
            optimizer.reload_model_params()
        return out

    _tb.load_mcore_checkpoint = load_mcore_checkpoint
    _tb._samtok_new_vocab_reinit_only = True
    print("[new_vocab_rows_mcore] reinit-only mode installed (split vocab off)", flush=True)


def _install() -> None:
    if os.environ.get("SAMTOK_NEW_VOCAB_MCORE") != "1":
        if os.environ.get("SAMTOK_NEW_VOCAB_REINIT") == "1":
            _install_reinit_only()
        return
    try:
        from swift.megatron.trainers import base as _tb
    except Exception:
        return
    if getattr(_tb, "_samtok_new_vocab_patched", False):
        return

    _orig_prepare = _tb.prepare_mcore_model

    def prepare_mcore_model(args, model):
        tuner = getattr(args, "tuner_type", "full")
        assert tuner in ("full", "lora"), f"[new_vocab_rows_mcore] tuner_type {tuner!r} unsupported (full|lora)"
        mts = list(getattr(args, "modules_to_save", None) or [])
        assert not any(x in ("word_embeddings", "output_layer", "all-embedding") for x in mts), (
            f"[new_vocab_rows_mcore] vocab tables must not be in --modules_to_save ({mts})"
        )
        m = _orig_prepare(args, model)
        names = convert(m)
        if not names:
            try:
                from megatron.core import parallel_state as _ps

                edge = _ps.is_pipeline_first_stage() or _ps.is_pipeline_last_stage()
            except Exception:
                edge = True
            assert not edge, "[new_vocab_rows_mcore] no vocab-sized word_embeddings/output_layer found"
            print("[new_vocab_rows_mcore] middle pipeline stage: nothing to convert", flush=True)
        return m

    _tb.prepare_mcore_model = prepare_mcore_model
    try:
        from swift.megatron.utils import utils as _tu

        _tu.prepare_mcore_model = prepare_mcore_model
    except Exception:
        pass

    _orig_load = _tb.load_mcore_checkpoint

    def load_mcore_checkpoint(
        args, ddp_models, optimizer=None, opt_param_scheduler=None, load_arg="mcore_model", **kw
    ):
        global _SD_INCLUDE_NEW_ROWS
        has = _ckpt_has_new_rows(getattr(args, load_arg))
        _SD_INCLUDE_NEW_ROWS = has
        try:
            out = _orig_load(args, ddp_models, optimizer, opt_param_scheduler, load_arg=load_arg, **kw)
        finally:
            _SD_INCLUDE_NEW_ROWS = True
        if _CONVERTED and not has:
            reinit_from_tables()
            if optimizer is not None and (getattr(args, "bf16", False) or getattr(args, "fp16", False)):
                optimizer.reload_model_params()
            print(
                f"[new_vocab_rows_mcore] {load_arg} had no {NEW_PARAM}: "
                f"initialized from loaded tables + reload_model_params()",
                flush=True,
            )
        else:
            print(f"[new_vocab_rows_mcore] {load_arg}: {NEW_PARAM} loaded from checkpoint", flush=True)
        if _CONVERTED and os.environ.get("SAMTOK_NEW_VOCAB_REINIT") == "1":
            if has:
                print(
                    f"[new_vocab_rows_mcore] REINIT skipped for {load_arg}: {NEW_PARAM} loaded from checkpoint",
                    flush=True,
                )
            else:
                reinit_norm_matched()
                if optimizer is not None and (getattr(args, "bf16", False) or getattr(args, "fp16", False)):
                    optimizer.reload_model_params()
        return out

    _tb.load_mcore_checkpoint = load_mcore_checkpoint

    try:
        from swift.megatron.utils import megatron_lm_utils as _mlu

        _orig_filter = _mlu._filter_adapter_state_dict

        def _filter_adapter_state_dict(state_dict, peft_format, adapter_name="default"):
            keep = {}
            if peft_format:
                for mk in [k for k in state_dict if k == "model" or (k.startswith("model") and k[5:].isdigit())]:
                    keep[mk] = {k: v for k, v in state_dict[mk].items() if k.endswith(NEW_PARAM)}
            out = _orig_filter(state_dict, peft_format, adapter_name)
            for mk, extra in keep.items():
                state_dict[mk].update(extra)
            return out

        _mlu._filter_adapter_state_dict = _filter_adapter_state_dict
    except Exception:
        pass

    _orig_save = _tb.save_mcore_checkpoint

    def save_mcore_checkpoint(args, *sa, **sk):
        out = _orig_save(args, *sa, **sk)
        try:
            import torch.distributed as dist

            if _CONVERTED and (not dist.is_initialized() or dist.get_rank() == 0):
                from safetensors.torch import save_file

                it = sk.get("iteration")
                out_dir = sk.get("output_dir") or getattr(args, "output_dir", None)
                if it is not None and out_dir:
                    d = os.path.join(out_dir, f"iter_{int(it):07d}")
                    os.makedirs(d, exist_ok=True)
                    tensors = {
                        f"{name}.{NEW_PARAM}": mod.new_rows.detach().to("cpu").contiguous()
                        for name, mod in _CONVERTED
                    }
                    meta = {"offsets": ",".join(f"{name}={mod._sv_offset}" for name, mod in _CONVERTED)}
                    save_file(tensors, os.path.join(d, "new_vocab_rows.safetensors"), metadata=meta)
        except Exception as e:
            print(f"[new_vocab_rows_mcore] WARN sidecar not written: {e}", flush=True)
        return out

    _tb.save_mcore_checkpoint = save_mcore_checkpoint

    _orig_gmo = _tb.get_megatron_optimizer
    want_snapshot = os.environ.get("SAMTOK_NEW_VOCAB_SNAPSHOT") == "1"
    lr_mult = float(os.environ.get("SAMTOK_NEW_VOCAB_LR_MULT", "0") or 0)

    def get_megatron_optimizer(config, model_chunks, *a, **k):
        if lr_mult and lr_mult != 1.0 and "config_overrides" not in k and not a:
            from megatron.core.optimizer import get_standard_config_overrides
            from megatron.core.optimizer.optimizer_config import ParamKey

            overrides = dict(get_standard_config_overrides(config) or {})
            ov = {"max_lr": float(config.lr) * lr_mult}
            if getattr(config, "min_lr", None):
                ov["min_lr"] = float(config.min_lr) * lr_mult
            overrides[ParamKey(name=f"*{NEW_PARAM}")] = ov
            k["config_overrides"] = overrides
            print(
                f"[new_vocab_rows_mcore] {NEW_PARAM} param group: max_lr={ov['max_lr']:.2e} (x{lr_mult:g})",
                flush=True,
            )
        opt = _orig_gmo(config, model_chunks, *a, **k)
        _orig_step = opt.step

        def step(*sa, **sk):
            if want_snapshot and not _SNAPSHOTS:
                for name, mod in _CONVERTED:
                    _SNAPSHOTS.append((name, mod, mod.weight.detach()[: mod._sv_offset].to("cpu", copy=True)))
                atexit.register(_verify_snapshots)
            out = _orig_step(*sa, **sk)
            sync_tables()
            return out

        opt.step = step
        print("[new_vocab_rows_mcore] optimizer.step wrapped with table sync", flush=True)
        return opt

    _tb.get_megatron_optimizer = get_megatron_optimizer
    _tb._samtok_new_vocab_patched = True
    print(f"[new_vocab_rows_mcore] installed (new_rows={NEW_ROWS})", flush=True)


_install()
