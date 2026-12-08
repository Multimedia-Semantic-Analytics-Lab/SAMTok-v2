# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Sanity-check a samtokv2 runtime environment built by setup_env.py.

Run with the environment's Python, e.g. ``/tmp/samtokv2_envs/sft/bin/python jobs/env/check_env.py``.
Reports package versions and imports the training stack that is installed:
  * Megatron-Bridge: the Qwen3.5-VL bridge and the SFT entry point.
  * verl: the rollout engine and the on-policy distillation modules.
  * SAM2: the object tokenizer.
Exits non-zero on any failure.
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import json

import torch

PACKAGES = ["torch", "transformers", "megatron-core", "megatron-bridge", "verl", "vllm",
            "flash-linear-attention", "causal-conv1d", "flash-attn", "transformer-engine", "tensordict"]


def versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def check_megatron() -> dict:
    from megatron.bridge.models.qwen_vl.qwen35_vl_bridge import Qwen35VLBridge  # noqa: F401
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet  # noqa: F401

    import modeling.sft  # noqa: F401

    return {"megatron_qwen35_vl_import": "ok"}


def check_verl() -> dict:
    import vllm  # noqa: F401
    import verl.experimental.teacher_loop.teacher_manager  # noqa: F401
    import verl.models.transformers.qwen3_5  # noqa: F401
    import verl.trainer.distillation.losses  # noqa: F401
    import verl.trainer.main_ppo  # noqa: F401

    return {"verl_distillation_import": "ok"}


def check_tokenizer() -> dict:
    import tfd_utils  # noqa: F401
    from sam2.build_sam import build_sam2  # noqa: F401

    from modeling.tokenizer import RegionTokenizer  # noqa: F401

    return {"tokenizer_import": "ok"}


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:  # parent package missing
        return False


def main() -> None:
    report = {"versions": versions(), "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    if has_module("megatron.bridge"):
        report["megatron"] = check_megatron()
    if has_module("verl"):
        report["verl"] = check_verl()
    if has_module("sam2"):
        report["tokenizer"] = check_tokenizer()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
