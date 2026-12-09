# Stage 2a: Task-Expert Reinforcement Learning

Stage 2a builds four task experts on top of the frozen object tokenizer:

- **RES Expert (Dr. GRPO)** — included here (`modeling/rl/`, `jobs/rl/`), initialized from Expert-SFT and trained on RES, GRES, and MRRS prompts.
- **REGC Expert (CycleGRPO)** — trained externally with CycleGRPO on full images and region crops.
- **DGC Expert** — the Stage 1 mid-training checkpoint, used directly without RL.
- **VQA Expert** — the same-size base Qwen checkpoint, used directly in MOPD.

## RES Expert (Dr. GRPO)

### Reward

Generated mask tokens are decoded on GPU by a companion HTTP codec server (`modeling/rl/codec_server.py`) and scored against ground-truth masks (`modeling/rl/reward.py`):

| Prompt kind | Reward |
|---|---|
| RES / MRRS | `0.5 * 1[IoU >= 0.5] + 0.5 * IoU`, minus `0.2` unless exactly one mask group is emitted |
| Positive-target GRES | Union IoU of predicted masks vs. ground-truth masks |
| No-target GRES | `1.0` for exact `"There is no such object in the image."` with no mask tokens, else `0.0` |

### 1. Prepare RL Data

Build fixed-mix per-step blocks (default: 32 prompts/step = 8 RES + 6 positive GRES + 6 no-target GRES + 12 MRRS over 96 steps; benchmark images in `datalib/exclusions/` are excluded automatically):

```bash
python jobs/rl/prepare_data.py \
    --res "$DATA_DIR/res.jsonl" \
    --gres-target "$DATA_DIR/gres_pos.jsonl" \
    --gres-notarget "$DATA_DIR/gres_notarget.jsonl" \
    --mrrs "$DATA_DIR/mrrs.jsonl" \
    --image-mode keys --steps 96 --batch 32 --mix 8,6,6,12 \
    --out "$DATA_DIR/rl_res"
```

### 2. Launch Dr. GRPO

Default hyperparameters (`jobs/rl/grpo_res.sh`): batch 32 prompts/step, 8 rollouts/prompt (`temperature=1.0`), prompt/response limits 1,024 / 256, max 2,048 visual tokens, adaptive `<think>` enabled (`ENABLE_THINKING=True`), Dr. GRPO lr `1e-6`, KL coef `0.005`, clip `[0.2, 0.28]`, 96 steps, vision tower frozen.

```bash
MODEL_PATH="$OUT_DIR/expert_sft_4b/merged" \
DATA_DIR="$DATA_DIR/rl_res" \
CKPTS_DIR="$OUT_DIR/res_expert_rl" \
MOPD_IMAGE_GLOBS='["/path/to/images/*.tfrecord"]' \
    bash jobs/rl/grpo_res.sh    # pass --dry-run to preview commands
```

Override `SAMTOK_CODEC` to use a local tokenizer directory (default: `MSALabPKU/SAMTok-v2-Tokenizer`). For local image files instead of keyed TFRecords, pass `--image-mode files --image-root "$DATA_DIR/images"` during data preparation and export `MOPD_IMAGE_ROOT="$DATA_DIR/images"`.
