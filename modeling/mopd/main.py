# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Run verl on a local or explicitly selected Ray cluster."""
import os
import sys
import tempfile
import uuid


def main():
    inspect = any(arg in ("--cfg", "--help", "-h") or arg.startswith("--cfg=") for arg in sys.argv[1:])
    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    address = os.environ.get("MOPD_RAY_ADDRESS")
    os.environ["VERL_DISABLE_RAY_RUNTIME_ENV"] = "0" if address else "1"
    if not inspect:
        import ray
        required_gpus = int(os.environ["VERL_LAUNCHER_NUM_GPUS"])
        if address:
            # All nodes use this checkout and the same Python environment. Forward
            # only training configuration, never unrelated credentials from the shell.
            env = {k: v for k, v in os.environ.items()
                   if k.startswith(("MOPD_", "SAMTOK_", "VERL_")) or k in
                   ("PYTHONPATH", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "WANDB_MODE", "WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_CONFIG_DIR")}
            ray.init(address=address, namespace=f"mopd-{uuid.uuid4().hex}",
                     runtime_env={"env_vars": env, "py_executable": sys.executable})
            if ray.available_resources().get("GPU", 0) < required_gpus:
                raise RuntimeError(f"Ray cluster needs {required_gpus} available GPUs")
        else:
            import torch
            if torch.cuda.device_count() < required_gpus:
                raise RuntimeError(f"Local recipe needs {required_gpus} GPUs; "
                                   f"only {torch.cuda.device_count()} are visible")
            ray.init(address="local", include_dashboard=False, num_gpus=required_gpus,
                     namespace=f"mopd-{uuid.uuid4().hex}",
                     _temp_dir=tempfile.mkdtemp(prefix="ray_mopd_"))
    from verl.trainer.main_ppo import main as verl_main
    verl_main()


if __name__ == "__main__":
    main()
