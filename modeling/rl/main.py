# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Run verl Dr. GRPO on a local or explicitly configured Ray cluster."""

from __future__ import annotations

import os
import sys
import tempfile
import uuid


def main() -> None:
    inspect = any(arg in ("--cfg", "--help", "-h") or arg.startswith("--cfg=") for arg in sys.argv[1:])
    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    address = os.environ.get("RL_RAY_ADDRESS")
    os.environ["VERL_DISABLE_RAY_RUNTIME_ENV"] = "0" if address else "1"
    if not inspect:
        import ray

        required_gpus = int(os.environ["VERL_LAUNCHER_NUM_GPUS"])
        if address:
            env = {
                k: v
                for k, v in os.environ.items()
                if k.startswith(("RL_", "MOPD_", "SAMTOK_", "VERL_"))
                or k in ("PYTHONPATH", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "WANDB_MODE")
            }
            ray.init(
                address=address,
                namespace=f"rl-{uuid.uuid4().hex}",
                runtime_env={"env_vars": env, "py_executable": sys.executable},
            )
            if ray.available_resources().get("GPU", 0) < required_gpus:
                raise RuntimeError(f"Ray cluster needs {required_gpus} available GPUs")
        else:
            import torch

            if torch.cuda.device_count() < required_gpus:
                raise RuntimeError(f"Local RL recipe needs {required_gpus} GPUs; only {torch.cuda.device_count()} visible")
            ray.init(
                address="local",
                include_dashboard=False,
                num_gpus=required_gpus,
                namespace=f"rl-{uuid.uuid4().hex}",
                _temp_dir=tempfile.mkdtemp(prefix="ray_rl_"),
            )
    from verl.trainer.main_ppo import main as verl_main

    verl_main()


if __name__ == "__main__":
    main()
