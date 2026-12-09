# Stage 1 Environment (Megatron-SWIFT)

Stage 1 mid-training uses an isolated Python 3.11 environment (`ms-swift==4.3.1`, `megatron-core==0.16.1`, `mcore-bridge==1.5.1`, `transformer-engine-cu12==2.16.0`, `transformers==5.12.1`, `torch==2.7.1`).

```bash
ENV_DIR="${SAMTOKV2_MEGATRON_ENV:-envs/megatron/.venv}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"  # cu126 on Hopper, cu128 on Blackwell

uv venv "$ENV_DIR" --python 3.11
P="$ENV_DIR/bin/python"

uv pip install --python "$P" "torch==2.7.1" "torchvision==0.22.1" --index-url "$TORCH_INDEX"
uv pip install --python "$P" \
    "ms-swift==4.3.1" "megatron-core==0.16.1" "mcore-bridge==1.5.1" \
    "transformers==5.12.1" "peft==0.19.1" "accelerate==1.14.0" "datasets==4.8.4" \
    "qwen-vl-utils==0.0.14" "tfd-utils==1.3.0" "tensorboard==2.21.0" \
    "apache-tvm-ffi==0.1.11" "tilelang==0.1.11" "setuptools==78.1.0" "ninja==1.13.0"
uv pip install --python "$P" --no-build-isolation "transformer-engine-cu12==2.16.0"
uv pip install --python "$P" --no-build-isolation "flash-attn==2.8.3"
uv pip install --python "$P" --no-build-isolation "causal-conv1d==1.6.2.post1" "flash-linear-attention==0.5.1"
```

`jobs/sft/stage1.sh` uses `envs/megatron/.venv/bin/python` by default (override with `PY`). Key pins: keep `megatron-core==0.16.1` (Python 3.11), `transformer-engine-cu12` (CUDA 12 wheel), and `apache-tvm-ffi==0.1.11` (for `flash-linear-attention==0.5.1`).
