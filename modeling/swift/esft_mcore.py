# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Megatron-SWIFT plugin for Expert-Specialized Fine-Tuning (ESFT) on Qwen3.5 MoE models.

Supports all three ESFT pieces via environment variables:
  1. Expert freezing (``SAMTOK_ESFT_PROFILE=<path.json>``): sets ``requires_grad`` per local expert on
     every ``TEGroupedLinear`` (``decoder.layers.<i>.mlp.experts.linear_fc1|linear_fc2``) according to the
     selection JSON ``{"layers": {"<global layer idx>": [expert ids...]}}`` and freezes routers by default.
     Because TE ``_GroupedLinear`` gates weight-grad computation for the entire group on
     ``weights[0].requires_grad``, ``SAMTOK_ESFT_FORCE_LOCAL0=1`` (default) keeps local expert 0 trainable
     on every EP rank.
  2. TE grouped-GEMM subset wgrad (``SAMTOK_ESFT_WGRAD_SUBSET=1``, default on when ``SAMTOK_ESFT_PROFILE``
     is set): runs the wgrad grouped GEMM only on the indices of trainable experts within each group.
  3. Phase-1 routing profiler (``SAMTOK_EXPERT_PROFILE_OUT=<dir>``): hooks ``TopKRouter.forward`` (at class
     level, compatible with ``mcore_bridge``) to accumulate per-layer, per-expert token counts and gate mass
     split by token class (text, image placeholder, mask token, unknown) into ``<dir>/<tag>.npz``.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import time

import torch
import torch.nn as nn

_EXPERTS_RE = re.compile(r"^(.*decoder\.layers\.(\d+))\.mlp\.experts\.(linear_fc1|linear_fc2)$")
_ROUTER_RE = re.compile(r"^(.*decoder\.layers\.(\d+))\.mlp\.router$")
_SHARED_RE = re.compile(r"^(.*decoder\.layers\.(\d+))\.mlp\.shared_experts(\..*)?$")

# --------------------------------------------------------------------------- phase 2: expert freeze
def _ep_rank_size() -> tuple[int, int]:
    try:
        from megatron.core import parallel_state as ps

        return ps.get_expert_model_parallel_rank(), ps.get_expert_model_parallel_world_size()
    except Exception:
        return 0, 1


def _global_layer(model: nn.Module, prefix: str, local_idx: int) -> int:
    try:
        router = model.get_submodule(prefix + ".mlp.router")
        ln = getattr(router, "layer_number", None)
        if isinstance(ln, int) and ln >= 1:
            return ln - 1
    except Exception:
        pass
    return local_idx


def apply_esft(
    model: nn.Module,
    selection: dict,
    ep_rank: int | None = None,
    ep_size: int | None = None,
    freeze_router: bool = True,
    force_local0: bool = True,
    train_shared: bool = True,
    log=print,
) -> dict[str, int]:
    if ep_rank is None:
        ep_rank, ep_size = _ep_rank_size()
    layers = {int(k): set(v) for k, v in selection["layers"].items()}
    stats = {
        "layers": 0,
        "local_trainable": 0,
        "local_total": 0,
        "forced": 0,
        "routers_frozen": 0,
        "expert_params_trainable": 0,
        "expert_params_total": 0,
    }
    seen_layers: set[int] = set()
    for name, mod in model.named_modules():
        m = _EXPERTS_RE.match(name)
        if m:
            prefix, li = m.group(1), int(m.group(2))
            g = _global_layer(model, prefix, li)
            if g not in layers:
                raise KeyError(f"[esft] profile has no entry for global layer {g} (module {name})")
            sel = layers[g]
            weights = [(k, getattr(mod, f"weight{k}")) for k in range(10_000) if hasattr(mod, f"weight{k}")]
            n_local = len(weights)
            off = ep_rank * n_local
            for k, w in weights:
                e = off + k
                on = e in sel
                if not on and force_local0 and k == 0:
                    on = True
                    stats["forced"] += 1
                w.requires_grad_(on)
                b = getattr(mod, f"bias{k}", None)
                if isinstance(b, nn.Parameter):
                    b.requires_grad_(on)
                stats["local_total"] += 1
                stats["expert_params_total"] += w.numel()
                if on:
                    stats["local_trainable"] += 1
                    stats["expert_params_trainable"] += w.numel()
            seen_layers.add(g)
            continue
        m = _ROUTER_RE.match(name)
        if m and freeze_router:
            for p in mod.parameters(recurse=True):
                p.requires_grad_(False)
            stats["routers_frozen"] += 1
            continue
        m = _SHARED_RE.match(name)
        if m and not train_shared:
            for p in mod.parameters(recurse=False):
                p.requires_grad_(False)
    stats["layers"] = len(seen_layers)
    if stats["local_total"] == 0:
        raise RuntimeError("[esft] no TEGroupedLinear expert params found (requires moe_grouped_gemm=true)")
    log(
        f"[esft] ep_rank {ep_rank}/{ep_size}: layers {stats['layers']}, local expert mats trainable "
        f"{stats['local_trainable']}/{stats['local_total']} (forced local0: {stats['forced']}), "
        f"expert params trainable {stats['expert_params_trainable'] / 1e9:.2f}B / "
        f"{stats['expert_params_total'] / 1e9:.2f}B, "
        f"routers frozen {stats['routers_frozen']}, shared trainable={train_shared}"
    )
    return stats


def _install_esft_freeze() -> None:
    path = os.environ.get("SAMTOK_ESFT_PROFILE")
    if not path:
        return
    try:
        from swift.megatron.trainers import base as _tb
    except Exception:
        return
    if getattr(_tb, "_samtok_esft_patched", False):
        return
    with open(path) as f:
        selection = json.load(f)
    freeze_router = os.environ.get("SAMTOK_ESFT_FREEZE_ROUTER", "1") == "1"
    force_local0 = os.environ.get("SAMTOK_ESFT_FORCE_LOCAL0", "1") == "1"
    train_shared = os.environ.get("SAMTOK_ESFT_TRAIN_SHARED", "1") == "1"
    _orig = _tb.prepare_mcore_model

    def prepare_mcore_model(args, model):
        m = _orig(args, model)
        apply_esft(
            m,
            selection,
            freeze_router=freeze_router,
            force_local0=force_local0,
            train_shared=train_shared,
            log=lambda s: print(s, flush=True),
        )
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in m.parameters())
        print(f"[esft] rank-local trainable params {n_tr / 1e9:.3f}B / {n_all / 1e9:.3f}B", flush=True)
        return m

    _tb.prepare_mcore_model = prepare_mcore_model
    try:
        from swift.megatron.utils import utils as _tu

        _tu.prepare_mcore_model = prepare_mcore_model
    except Exception:
        pass
    _tb._samtok_esft_patched = True
    sizes = selection.get("sizes") or [len(v) for v in selection["layers"].values()]
    print(
        f"[esft] installed: {path} mean {sum(sizes) / len(sizes):.1f}/{selection.get('n_exp')} experts/layer; "
        f"freeze_router={freeze_router} force_local0={force_local0} train_shared={train_shared}",
        flush=True,
    )


# --------------------------------------------------------------------------- TE grouped-GEMM subset wgrad
_WGRAD_STATE = {"fwd_keep": None, "bwd_keep": None, "n_calls": 0, "n_sub": 0, "kept": 0, "total": 0, "logged": False}


def _install_te_wgrad_subset() -> None:
    default = "1" if os.environ.get("SAMTOK_ESFT_PROFILE") else "0"
    if os.environ.get("SAMTOK_ESFT_WGRAD_SUBSET", default) != "1":
        return
    try:
        from transformer_engine.pytorch.module import grouped_linear as gl
    except Exception as e:
        print(f"[esft] te_wgrad_subset skipped: {e}", flush=True)
        return
    if getattr(gl, "_samtok_wgrad_subset_patched", False):
        return

    _orig_mod_fwd = gl.GroupedLinear.forward

    def mod_forward(self, *a, **k):
        n = getattr(self, "num_gemms", 0)
        keep = [i for i in range(n) if getattr(getattr(self, f"weight{i}", None), "requires_grad", False)]
        prev = _WGRAD_STATE["fwd_keep"]
        _WGRAD_STATE["fwd_keep"] = keep if 0 < len(keep) < n else None
        try:
            return _orig_mod_fwd(self, *a, **k)
        finally:
            _WGRAD_STATE["fwd_keep"] = prev

    gl.GroupedLinear.forward = mod_forward

    _orig_fn_fwd = gl._GroupedLinear.forward
    _orig_fn_bwd = gl._GroupedLinear.backward

    def fn_forward(ctx, *a, **k):
        out = _orig_fn_fwd(ctx, *a, **k)
        if ctx is not None:  # TE calls forward(None, ...) under no_grad during activation recompute
            ctx.esft_keep = _WGRAD_STATE["fwd_keep"]
        return out

    def fn_backward(ctx, *a, **k):
        prev = _WGRAD_STATE["bwd_keep"]
        _WGRAD_STATE["bwd_keep"] = getattr(ctx, "esft_keep", None)
        try:
            return _orig_fn_bwd(ctx, *a, **k)
        finally:
            _WGRAD_STATE["bwd_keep"] = prev

    gl._GroupedLinear.forward = staticmethod(fn_forward)
    gl._GroupedLinear.backward = staticmethod(fn_backward)

    _orig_gemm = gl.general_grouped_gemm

    def general_grouped_gemm(
        A,
        B,
        out,
        quantization_params,
        out_dtype,
        layout="TN",
        m_splits=None,
        gelu=False,
        grad=False,
        accumulate=False,
        bias=None,
        use_bias=False,
        use_split_accumulator=False,
        D_dtype=None,
        single_output=False,
    ):
        keep = _WGRAD_STATE["bwd_keep"]
        is_wgrad = bool(grad) and layout == "NT" and isinstance(out, (list, tuple)) and len(out) > 1
        if is_wgrad and keep and len(out) > len(keep) and max(keep) < len(out):
            n = len(out)
            _WGRAD_STATE["n_calls"] += 1
            _WGRAD_STATE["n_sub"] += 1
            _WGRAD_STATE["total"] += n
            _WGRAD_STATE["kept"] += len(keep)
            if not _WGRAD_STATE["logged"]:
                print(f"[esft] te_wgrad_subset active: wgrad on {len(keep)}/{n} experts in group", flush=True)
                _WGRAD_STATE["logged"] = True
            sub = lambda L: [L[i] for i in keep] if isinstance(L, (list, tuple)) else L
            res = _orig_gemm(
                sub(A),
                sub(B),
                sub(out),
                sub(quantization_params),
                out_dtype,
                layout=layout,
                m_splits=[m_splits[i] for i in keep] if m_splits is not None else None,
                gelu=gelu,
                grad=grad,
                accumulate=accumulate,
                bias=sub(bias) if bias is not None else None,
                use_bias=use_bias,
                use_split_accumulator=use_split_accumulator,
                D_dtype=D_dtype,
                single_output=single_output,
            )
            full = []
            for comp in res:
                if isinstance(comp, (list, tuple)) and len(comp) == len(keep):
                    exp = [None] * n
                    for j, i in enumerate(keep):
                        exp[i] = comp[j]
                    full.append(exp)
                else:
                    full.append(comp)
            return tuple(full)
        if is_wgrad:
            _WGRAD_STATE["n_calls"] += 1
            _WGRAD_STATE["total"] += len(out)
            _WGRAD_STATE["kept"] += len(out)
        return _orig_gemm(
            A,
            B,
            out,
            quantization_params,
            out_dtype,
            layout=layout,
            m_splits=m_splits,
            gelu=gelu,
            grad=grad,
            accumulate=accumulate,
            bias=bias,
            use_bias=use_bias,
            use_split_accumulator=use_split_accumulator,
            D_dtype=D_dtype,
            single_output=single_output,
        )

    gl.general_grouped_gemm = general_grouped_gemm
    gl._samtok_wgrad_subset_patched = True
    print("[esft] te_wgrad_subset installed", flush=True)


# --------------------------------------------------------------------------- phase 1: routing profiler
_PROFILE_NEW_ROWS = int(os.environ.get("SAMTOK_NEW_VOCAB_ROWS", "4098"))
_PROFILE_VOCAB = int(os.environ.get("SAMTOK_EXPERT_PROFILE_VOCAB", "252175"))
_PROFILE_IMAGE_IDS = tuple(
    int(x) for x in os.environ.get("SAMTOK_EXPERT_PROFILE_IMAGE_IDS", "248056,248057").split(",") if x.strip()
)
_PROFILE_MASK_OFFSET = _PROFILE_VOCAB - _PROFILE_NEW_ROWS
N_CLASS = 4
CLASS_NAMES = ["text", "image", "mask", "unk"]

_PROF = {
    "ids": None,
    "cnt": None,
    "gate": None,
    "calls": None,
    "tokens": None,
    "layer_of": {},
    "next_layer": 0,
    "warned": False,
    "dumped": False,
    "n_layers": 0,
    "n_exp": 0,
}


def classify_tokens(
    ids: torch.Tensor,
    image_ids: tuple[int, ...] = _PROFILE_IMAGE_IDS,
    mask_offset: int = _PROFILE_MASK_OFFSET,
) -> torch.Tensor:
    cls = torch.zeros_like(ids, dtype=torch.long)
    img = torch.zeros_like(ids, dtype=torch.bool)
    for t in image_ids:
        img |= ids == t
    cls[img] = 1
    cls[ids >= mask_offset] = 2
    return cls


def _ensure_prof(n_layers: int, n_exp: int, device) -> None:
    if _PROF["cnt"] is None:
        _PROF["cnt"] = torch.zeros(N_CLASS, n_layers, n_exp, dtype=torch.float64, device=device)
        _PROF["gate"] = torch.zeros(N_CLASS, n_layers, n_exp, dtype=torch.float64, device=device)
        _PROF["calls"] = torch.zeros(n_layers, dtype=torch.float64, device=device)
        _PROF["tokens"] = torch.zeros(N_CLASS, dtype=torch.float64, device=device)
        _PROF["n_layers"], _PROF["n_exp"] = n_layers, n_exp


@torch.no_grad()
def accumulate_routing(layer: int, probs: torch.Tensor, routing_map: torch.Tensor, ids: torch.Tensor | None) -> None:
    """Accumulate detached router counts and gate mass without retaining the autograd graph."""
    probs, routing_map = probs.detach(), routing_map.detach()
    n, _ = routing_map.shape
    if ids is not None and ids.numel() == n:
        cls = classify_tokens(ids.to(routing_map.device))
    else:
        if ids is not None and not _PROF["warned"]:
            print(f"[expert_profile] token/ids length mismatch {n} vs {ids.numel()} -> class unk", flush=True)
            _PROF["warned"] = True
        cls = torch.full((n,), 3, dtype=torch.long, device=routing_map.device)
    rm = routing_map.to(torch.float64)
    pr = probs.to(torch.float64)
    for c in range(N_CLASS):
        m = cls == c
        if not bool(m.any()):
            continue
        _PROF["cnt"][c, layer] += rm[m].sum(0)
        _PROF["gate"][c, layer] += pr[m].sum(0)
        _PROF["tokens"][c] += float(m.sum())
    _PROF["calls"][layer] += 1


def _dump_profile(tag_suffix: str = "") -> None:
    if _PROF["cnt"] is None or _PROF["dumped"]:
        return
    out_dir = os.environ.get("SAMTOK_EXPERT_PROFILE_OUT", "")
    tag = os.environ.get("SAMTOK_EXPERT_PROFILE_TAG", "profile")
    import numpy as np

    rank, world = 0, 1
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank, world = dist.get_rank(), dist.get_world_size()
            if not tag_suffix:
                for k in ("cnt", "gate", "calls", "tokens"):
                    dist.all_reduce(_PROF[k], op=dist.ReduceOp.SUM)
    except Exception:
        tag_suffix = tag_suffix or f".rank{rank}.partial"
    if rank == 0 or tag_suffix:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{tag}{tag_suffix}.npz")
        meta = {
            "tag": tag,
            "world": world,
            "n_layers": _PROF["n_layers"],
            "n_exp": _PROF["n_exp"],
            "classes": CLASS_NAMES,
            "mask_offset": _PROFILE_MASK_OFFSET,
            "image_ids": list(_PROFILE_IMAGE_IDS),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        np.savez(
            path,
            cnt=_PROF["cnt"].cpu().numpy(),
            gate=_PROF["gate"].cpu().numpy(),
            calls=_PROF["calls"].cpu().numpy(),
            tokens=_PROF["tokens"].cpu().numpy(),
            meta=json.dumps(meta),
        )
        print(f"[expert_profile] wrote {path}", flush=True)
    _PROF["dumped"] = not tag_suffix


def _install_profiler() -> None:
    if not os.environ.get("SAMTOK_EXPERT_PROFILE_OUT"):
        return
    try:
        from megatron.core.transformer.moe.router import TopKRouter
        from swift.megatron.trainers import base as _tb
    except Exception:
        return
    if getattr(TopKRouter, "_samtok_expert_profile_patched", False):
        return
    _orig_fwd = TopKRouter.forward

    def _layer_idx(router) -> int:
        ln = getattr(router, "layer_number", None)
        key = id(router)
        if key not in _PROF["layer_of"]:
            _PROF["layer_of"][key] = (ln - 1) if isinstance(ln, int) and ln >= 1 else _PROF["next_layer"]
            _PROF["next_layer"] += 1
        return _PROF["layer_of"][key]

    def forward(self, input, *a, **k):
        probs, routing_map = _orig_fwd(self, input, *a, **k)
        try:
            n_exp = routing_map.shape[-1]
            n_layers = int(getattr(self.config, "num_layers", 0)) or 64
            _ensure_prof(n_layers, n_exp, routing_map.device)
            accumulate_routing(
                _layer_idx(self),
                probs.detach().reshape(-1, n_exp),
                routing_map.detach().reshape(-1, n_exp),
                _PROF["ids"],
            )
        except Exception as e:
            if not _PROF["warned"]:
                print(f"[expert_profile] accumulate error: {e}", flush=True)
                _PROF["warned"] = True
        return probs, routing_map

    TopKRouter.forward = forward
    TopKRouter._samtok_expert_profile_patched = True

    _orig_prepare = _tb.prepare_mcore_model

    def prepare_mcore_model(args, model):
        m = _orig_prepare(args, model)

        def pre_hook(mod, args_, kwargs):
            ids = kwargs.get("input_ids", None)
            if ids is None and args_:
                ids = args_[0]
            _PROF["ids"] = ids.reshape(-1) if isinstance(ids, torch.Tensor) else None

        m.register_forward_pre_hook(pre_hook, with_kwargs=True)
        return m

    _tb.prepare_mcore_model = prepare_mcore_model
    try:
        from swift.megatron.utils import utils as _tu

        _tu.prepare_mcore_model = prepare_mcore_model
    except Exception:
        pass

    _orig_train = _tb.BaseMegatronTrainer.train

    def train(self, *a, **k):
        try:
            return _orig_train(self, *a, **k)
        finally:
            _dump_profile()

    _tb.BaseMegatronTrainer.train = train
    atexit.register(lambda: _dump_profile(".atexit") if not _PROF["dumped"] else None)
    print(
        f"[expert_profile] installed: out={os.environ['SAMTOK_EXPERT_PROFILE_OUT']} "
        f"tag={os.environ.get('SAMTOK_EXPERT_PROFILE_TAG', 'profile')}",
        flush=True,
    )


_install_esft_freeze()
_install_te_wgrad_subset()
_install_profiler()
