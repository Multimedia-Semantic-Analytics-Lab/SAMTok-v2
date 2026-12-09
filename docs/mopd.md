# Multi-Expert On-Policy Distillation (MOPD)

MOPD distills four task experts into one SAMTok-v2 model: the student samples on-policy responses, and each expert scores the tokens on its domain (`k1` distillation loss, equal domain weights, no task reward).

| Data source | Teacher env var |
|---|---|
| `res`, `gres`, `mrrs` | `SEG_TEACHER_MODEL` |
| `region_caption` | `REGION_TEACHER_MODEL` |
| `vqa` | `VQA_TEACHER_MODEL` |
| `dgc` | `DGC_TEACHER_MODEL` |

## Setup

MOPD runs in an isolated Python 3.12 environment ([envs/mopd](../envs/mopd/README.md)) using `verl` and `vLLM`:

```bash
bash jobs/mopd/setup_env.sh
cp jobs/mopd/env.example.sh jobs/mopd/paths.local.env
# Fill in local model, data, and TFRecord paths in jobs/mopd/paths.local.env
source jobs/mopd/env.sh
```

All five model paths (`STUDENT_MODEL` and the four teachers) must be full merged Hugging Face checkpoints. An unexpanded base Qwen model is supported for `VQA_TEACHER_MODEL`.

## 1. Prepare 100K Prompt Parquet

Prepare `train.parquet` and `smoke.parquet` with the paper's 100K six-domain prompt mixture (15K RES, 24K GRES, 30K MRRS, 16K REGC, 6K VQA, 9K DGC; default 4–2,048 visual tokens):

```bash
uv run --no-project --python "$MOPD_PYTHON" python jobs/mopd/prepare.py \
    --source res="$DATA_DIR/res.jsonl" \
    --source gres="$DATA_DIR/gres.jsonl" \
    --source mrrs="$DATA_DIR/mrrs.jsonl" \
    --source region_caption="$DATA_DIR/caption.jsonl" \
    --source vqa="$DATA_DIR/vqa.jsonl" \
    --source dgc="$DATA_DIR/dgc.jsonl" \
    --domain-ratios 15 24 30 16 6 9 \
    --image-mode keys --rows 100000 --out "$DATA_DIR/mopd_100k"
```

- **Keyed TFRecords** (`--image-mode keys`): set `MOPD_IMAGE_GLOBS` to a JSON list of TFRecord globs (or `<glob>::<index>`).
- **Local image files** (`--image-mode files --image-root "$DATA_DIR/images"`): set `MOPD_IMAGE_ROOT` at runtime.

## 2. Train

Single-node recipes use 8 GPUs (4 student GPUs + 1 GPU per teacher):

```bash
bash jobs/mopd/train.sh --dry-run         # preview resolved command
bash jobs/mopd/train.sh --preflight-only  # verify models, vocabularies, and parquet
bash jobs/mopd/train.sh                   # 4B default
```

Per-size wrappers configure memory offloading and parallelism:
- **0.8B / 2B / 4B / 9B** (1 node, 8 GPUs): `jobs/mopd/train_08b.sh`, `train_2b.sh`, `train.sh`, `train_9b.sh`.
- **27B** (2 nodes, 16 GPUs via Ray): start a two-node Ray cluster with the same checkout and environment, then run:
  ```bash
  MOPD_RAY_ADDRESS="<head-ip>:6379" bash jobs/mopd/train_27b.sh
  ```

All recipes default to `MAX_PROMPT_LENGTH=4096`, `MAX_RESPONSE_LENGTH=2048`, `MAX_PIXELS=2097152`, and `enable_thinking=False` for non-segmentation domains (segmentation domains still open adaptive `<think>`). Training auto-resumes from the latest valid checkpoint in `CKPTS_DIR` (`SAMTOK_MOPD_RESUME_MODE=disable` for a fresh run). Any Hydra override can be appended to the command; set `MOPD_LOGGERS='[console,wandb]'` and `WANDB_MODE=online` for W&B logging.

## 3. Export

Convert an FSDP checkpoint to Hugging Face format, then evaluate with [docs/eval.md](eval.md):

```bash
bash jobs/mopd/export.sh "$CKPTS_DIR/global_step_780" "$OUT_DIR/student_hf"
```
