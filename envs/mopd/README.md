# Isolated MOPD Runtime

Multi-expert on-policy distillation (MOPD) uses an isolated Python 3.12 runtime with PyTorch 2.11.0 (CUDA 13.0), vLLM 0.22.1, Transformers 5.14.1, FlashAttention 2.8.3, flash-linear-attention 0.5.2, Ray 2.59.0, tensordict 0.10.0, and `tfd-utils>=1.3.0`. Keep it separate from the root NeMo-RL container environments used for tokenizer training and SFT.

From the repository root:

```bash
bash jobs/mopd/setup_env.sh
source envs/mopd/.venv/bin/activate
```

The environment installs on local disk at `/tmp/samtok-mopd-venv` with a symlink at `envs/mopd/.venv`. Override `MOPD_VENV` to choose another path, and set `MOPD_PYTHON` in your ignored `jobs/mopd/paths.local.env` to match.

`verl` is loaded from the pinned, patched `third_parts/verl` submodule via `PYTHONPATH` (do not install `verl` as a package, as its declared vLLM bounds conflict with this stack). `jobs/mopd/setup_env.sh` applies `third_parts/verl.patch` idempotently.

Notes:
- `causal-conv1d` may compile from source against the installed PyTorch and requires a CUDA toolkit and C++ compiler.
- Use a CUDA 13-compatible driver or set `MOPD_CUDA_COMPAT_DIR` in `jobs/mopd/paths.local.env` to prepend CUDA forward-compatibility libraries to `LD_LIBRARY_PATH`.
