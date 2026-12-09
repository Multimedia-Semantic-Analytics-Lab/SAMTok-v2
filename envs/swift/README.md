# Stage 2 SFT Environment (ms-swift)

Joint SFT, Expert-SFT, and Cold-start SFT ([docs/sft.md](../../docs/sft.md)) run in a pinned Python 3.11 environment (`ms-swift 4.2.2`, `torch 2.8.0+cu128`, `transformers 5.6.2`, `deepspeed 0.19.3`, `peft 0.19.1`, `flash-attn 2.8.3`).

```bash
uv sync --project envs/swift    # creates envs/swift/.venv, used by jobs/sft/stage2_*.sh
source envs/swift/.venv/bin/activate
```

Override the environment location with `UV_PROJECT_ENVIRONMENT` (and pass `PY=/path/to/venv/bin/python` to the launchers). Prebuilt wheels are pinned in `pyproject.toml` for Python 3.11 + PyTorch 2.8 + CUDA 12; to run without FlashAttention, pass `--attn_impl sdpa` to the launchers.
