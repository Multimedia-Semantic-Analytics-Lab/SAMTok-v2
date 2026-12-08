# Multi-Expert On-Policy Distillation (MOPD)

MOPD distills four capability experts into a single SAMTok-v2 MLLM. The student samples on-policy responses; each domain expert scores the sampled token IDs on its assigned tasks. Defaults use sampled-token `k1` distillation loss, domain-balanced equal teacher weights, and no task reward.

| Data source | Teacher environment variable |
|---|---|
| `res`, `gres`, `mrrs` | `SEG_TEACHER_MODEL` |
| `region_caption` | `REGION_TEACHER_MODEL` |
| `vqa` | `VQA_TEACHER_MODEL` |
| `dgc` | `DGC_TEACHER_MODEL` |

`modeling/mopd` implements prompt adaptation, shared-vocabulary VQA guards, spawn-based prompt filtering, preflight checks, and validated checkpoint recovery. `jobs/mopd` provides environment setup, data preparation, training recipes, Hugging Face export, inference, and offline evaluation. Mask decoding reuses `RegionTokenizer` from `modeling/tokenizer`.

## Environment and Local Configuration

MOPD uses the isolated Python 3.12 runtime in [envs/mopd/README.md](../envs/mopd/README.md) (PyTorch 2.11 / CUDA 13, vLLM 0.22.1, Transformers 5.14.1, `tfd-utils>=1.3.0`), separate from the root NeMo-RL container used for SFT and tokenizer training.

```bash
bash jobs/mopd/setup_env.sh
cp jobs/mopd/env.example.sh jobs/mopd/paths.local.env
# Edit jobs/mopd/paths.local.env with local model, data, and TFRecord paths
source jobs/mopd/env.sh
```

Launchers automatically source `jobs/mopd/paths.local.env` (ignored by Git); set `MOPD_ENV_FILE` to select a different file. `MOPD_PYTHON` defaults to `/tmp/samtok-mopd-venv/bin/python`. `SAMTOK_MOPD_CKPTS_DIR` takes priority over `CKPTS_DIR`.

All five model paths must point to full merged Hugging Face checkpoints (not LoRA adapters). The segmentation, region-captioning, and DGC teacher tokenizers must match the student vocabulary exactly; an unexpanded Qwen VQA teacher is supported via exact contiguous shared-vocabulary sampling and input guards.

## Data Preparation & Keyed TFRecords (`tfd-utils`)

Prepare six-domain prompt parquet (`train.parquet` and `smoke.parquet`) from JSONL or saved Hugging Face Arrow datasets:

```bash
uv run --no-project --python "$MOPD_PYTHON" python jobs/mopd/prepare.py \
  --source res="$DATA_DIR/res.jsonl" \
  --source gres="$DATA_DIR/gres.jsonl" \
  --source mrrs="$DATA_DIR/mrrs.jsonl" \
  --source region_caption="$DATA_DIR/caption.jsonl" \
  --source vqa="$DATA_DIR/vqa.jsonl" \
  --source dgc="$DATA_DIR/dgc.jsonl" \
  --image-mode keys --rows 100000 --out "$DATA_DIR/mopd_100k"
```

- **Keyed TFRecord images (`samtok-key://`)**: Resolved via `datalib.image_pool.KeyedImagePool` (`tfd-utils`). Set `MOPD_IMAGE_GLOBS` to a JSON array of `'<dir>/*.tfrecord'` or `'<dir>/*.tfrecord::<index>'` specs (use `jobs/data/rebase_index.py` if reusing an index from another mount).
- **Local file images (`samtok-file://`)**: Pass `--image-mode files --image-root "$DATA_DIR/images"` and set `MOPD_IMAGE_ROOT` at runtime.
- **Optional local byte cache**: When TFRecords reside on slower shared storage, set `SAMTOK_LOCAL_IMAGE_CACHE=/tmp/samtok-mopd-images` (and optionally colon-separated `SAMTOK_PRIOR_IMAGE_CACHES`). Pre-warm without altering image bytes via:
  ```bash
  uv run --no-project --python "$MOPD_PYTHON" python jobs/mopd/cache_images.py --workers 32
  ```

## Training & Resume

Default single-node recipes use 8 GPUs: 4 student GPUs (FSDP2 + rollout TP1) and 1 TP1 GPU per teacher.

```bash
bash jobs/mopd/train.sh --dry-run          # prints backend arguments without loading models
bash jobs/mopd/train.sh --preflight-only   # checks models, vocabularies, vision processors, and parquet
bash jobs/mopd/train.sh --cfg              # resolves full Hydra config without starting Ray
bash jobs/mopd/train.sh                    # 4B default
```

Per-size convenience wrappers preserve per-size memory and compilation controls:
- `jobs/mopd/train_08b.sh` (16,384 actor tokens/GPU, `torch.compile` enabled, offloading off)
- `jobs/mopd/train_2b.sh` (16,384 actor tokens/GPU, `torch.compile` enabled, offloading off)
- `jobs/mopd/train.sh` (4B default: 8,192 actor tokens/GPU, optimizer offload on)
- `jobs/mopd/train_9b.sh` (8,192 actor tokens/GPU, param/optimizer/policy offload on)

Key controls:
- `TRAIN_BATCH_SIZE`, `PPO_MINI_BATCH_SIZE`, `ACTOR_LR`, `MAX_PROMPT_LENGTH`, `MAX_RESPONSE_LENGTH`, `TOTAL_EPOCHS`, `SAVE_FREQ`, `TEACHER_GPU_MEM_UTIL`, `ROLLOUT_GPU_MEM_UTIL`. Extra Hydra overrides can be appended directly.
- `SAMTOK_MOPD_STUDENT_SEG_PROMPT` / `SAMTOK_MOPD_TEACHER_SEG_PROMPT`: supports `v2/v2` (default), `old/v2`, and `old/old`.
- `MOPD_GDN_PREFILL_BACKEND`: defaults to `triton` (`auto` uses vLLM's default).
- `MOPD_LOGGERS='[console,wandb]'` and `WANDB_MODE=online` enable Weights & Biases logging.
- Auto-resume verifies model, optimizer, extra-state, and dataloader files in `CKPTS_DIR`, falling back to the newest complete checkpoint or failing fast if state is corrupt. Set `SAMTOK_MOPD_RESUME_MODE=disable` for a fresh run.

### Multi-Node Ray

Start a Ray cluster with the same repository checkout, Python environment, and shared paths across nodes, then pass `MOPD_RAY_ADDRESS`:

```bash
MOPD_RAY_ADDRESS="<head-ip>:6379" NNODES=1 NGPUS_PER_NODE=8 FSDP_SIZE=8 \
  TEACHER_NNODES=1 TEACHER_POOL_GPUS=8 TEACHER_TP=2 \
  bash jobs/mopd/train.sh --dry-run
```

The teacher pool must hold exactly four TP-sized teacher replicas (`TEACHER_NNODES * TEACHER_POOL_GPUS == 4 * TEACHER_TP`).

## Export, Inference & Offline Evaluation

Install the optional mask-scoring dependency when running inference and evaluation:

```bash
uv pip install --python "$MOPD_PYTHON" --group pyproject.toml:mopd-eval
```

Export an FSDP checkpoint, run inference (supports both Hugging Face repo IDs and local directories), and evaluate:

```bash
bash jobs/mopd/export.sh "$CKPTS_DIR/global_step_100" "$OUT_DIR/student_hf"

uv run --no-project --python "$MOPD_PYTHON" python jobs/mopd/infer.py \
  --model "$OUT_DIR/student_hf" \
  --input "$DATA_DIR/eval.jsonl" --output "$OUT_DIR/predictions.jsonl" \
  --decode-masks --codec MSALabPKU/SAMTok-v2-Tokenizer

uv run --no-project --python "$MOPD_PYTHON" python jobs/mopd/evaluate.py \
  --predictions "$OUT_DIR/predictions.jsonl" \
  --references "$DATA_DIR/references.jsonl" --output "$OUT_DIR/metrics.json"
```

Built-in offline diagnostic metrics:
- `res` / `gres` / `mrrs`: union-mask cIoU, gIoU, P@0.5, no-object accuracy
- `vqa` / `region_caption`: normalized exact match
- `dgc`: greedy lexical grounding precision, recall, and matched mIoU

Pass `--scorer package.module:function` to plug in an external benchmark evaluator.

## CPU Unit Tests

```bash
UV_PROJECT_ENVIRONMENT=/tmp/samtokv2-tests uv sync --project tests
UV_PROJECT_ENVIRONMENT=/tmp/samtokv2-tests PYTHONPATH=. \
  uv run --project tests python -m unittest discover -s tests -v
```
