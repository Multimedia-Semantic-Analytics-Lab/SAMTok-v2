# Supervised Fine-Tuning (Stages 1 and 2)

SAMTok-v2 uses [ms-swift](https://github.com/modelscope/ms-swift) for all supervised stages: Megatron-SWIFT for Stage 1 mid-training and ms-swift LoRA for Stage 2.

| Stage | Starts from | Data | Feeds into |
|---|---|---|---|
| **Stage 1: Mid-training** | Base Qwen3.5 / Qwen3.8 (+4,098 mask tokens) | ~12.3M DenseWorld-v2 + COCO DGC + VQA | Stage 2a; also serves as DGC Expert |
| **Stage 2a: Joint SFT** | Stage 1 checkpoint | ~3.4M multi-task mixture | Stage 2b Cold-start SFT |
| **Stage 2a: Expert-SFT** | Stage 1 checkpoint | ~3.4M mixture (v2 segmentation prompts) | RES Expert RL ([rl.md](rl.md)) |
| **Stage 2b: Cold-start SFT** | Merged Joint SFT checkpoint | ~80K expert responses (~20K per expert) | MOPD ([mopd.md](mopd.md)) |

All stages read images from keyed TFRecord pools ([conventions.md](conventions.md)), capped at 2,048 visual tokens (`IMAGE_MAX_TOKEN_NUM=2048`). Multi-node runs take `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, and `NPROC`.

## Stage 1: Mid-Training (Megatron-SWIFT)

```bash
uv sync --project envs/megatron    # see envs/megatron/README.md
```

Build the training JSONL (DenseWorld-v2 SA-1B + COCO dense grounded captions + Honey-Data-1M VQA replay; evaluation images in `datalib/exclusions/` are excluded automatically) and launch training:

```bash
python -m torch.distributed.run --nproc-per-node=8 jobs/data/build_dgc.py \
    --tokenizer MSALabPKU/SAMTok-v2-Tokenizer \
    --images "data/sa1b/images/*.tfrecord" --annotations "data/sa1b/annotations/*.tfrecord" --out data/sa1b_dgc
python -m torch.distributed.run --nproc-per-node=8 jobs/data/build_dgc.py \
    --tokenizer MSALabPKU/SAMTok-v2-Tokenizer \
    --images "data/coco/images/*.tfrecord" --annotations "data/coco/annotations/*.tfrecord" \
    --image-key 'coco_{id}.jpg' --out data/coco_dgc
python jobs/data/build_honey.py --parquet "data/Honey-Data-1M/*.parquet" --out data/honey --workers 32
cat data/sa1b_dgc/parts/*.jsonl data/coco_dgc/parts/*.jsonl data/honey/parts/*.jsonl > data/stage1.jsonl

BASE_MODEL=Qwen/Qwen3.5-4B TRAIN_DATA=data/stage1.jsonl \
IMAGE_GLOBS="data/sa1b/images/*.tfrecord data/coco/images/*.tfrecord data/honey/images/*.tfrecord" \
OUT=runs/stage1_4b SIZE=4b bash jobs/sft/stage1.sh    # --dry-run to preview
```

`stage1.sh` adds the 4,098 mask tokens, converts to Megatron format, trains the language model (vision encoder and projector frozen, packed to 5,120 tokens, AdamW cosine to 0 with 500 warmup steps, bf16), and exports the Hugging Face checkpoint to `$OUT/hf_export/iter_<N>/`. Set `CACHE_DATA=1` (or `jobs/sft/export_cached_dataset.sh`) to pre-tokenize once for multi-node runs.

| `SIZE` | GPUs | TP / PP / EP | Batch (per GPU / global) | Steps | lr | Original vocab rows |
|---|---|---|---|---|---|---|
| `0.8b`, `2b` | 32 | 1 / 1 / 1 | 2 / 256 | 22,870 | 1e-5 | frozen |
| `4b` | 64 | 1 / 1 / 1 | 2 / 256 | 22,870 | 1e-5 | trained (tied) |
| `9b` | 64 | 1 / 1 / 1 | 2 / 256 | 22,870 | 1e-5 | frozen |
| `27b` | 64 | 1 / 4 / 1 | 2 / 256 | 22,870 | 1e-5 | frozen |
| `35b-a3b` | 64 | 1 / 1 / 8 | 4 / 512 | 11,435 | 5e-5 | frozen |

For `35b-a3b`, expert-specialized fine-tuning (ESFT) freezes routers and trains only the 468 experts in `jobs/sft/esft_profile_35b_a3b.json` (`jobs/sft/select_experts.py` generates profiles for custom data).

## Stage 2: Joint SFT, Expert-SFT, and Cold-Start SFT

```bash
uv sync --project envs/swift    # see envs/swift/README.md
```

### Stage 2a: Joint SFT and Expert-SFT

Pass space-separated JSONL sources in `TRAIN_DATA` (`<file>#<rows>` up-samples or caps a source; optional pre-tokenization via `jobs/sft/stage2_cache.sh`):

```bash
STAGE1_MODEL=runs/stage1_4b/hf_export/iter_0022870 \
TRAIN_DATA="data/gres.jsonl#837376 data/mrrs.jsonl data/res.jsonl#534576 data/regc.jsonl#150000 \
            data/regc_crop.jsonl data/honey.jsonl#200000 data/coco_dgc.jsonl data/sa1b_dgc.jsonl#200000" \
IMAGE_GLOBS="data/images/coco/*.tfrecord data/images/sa1b/*.tfrecord data/images/honey/*.tfrecord" \
OUT=runs/joint_4b SIZE=4b bash jobs/sft/stage2_joint.sh    # --dry-run to preview
```

Joint SFT and Expert-SFT use the same launcher and hyperparameters, differing only in segmentation prompt format (`std` vs `v2`): RES (~262K × 2), GRES (~207K × 4), MRRS (~1.01M), whole-image REGC (150K), zoom-in REGC (411K), VQA (200K), COCO DGC (106K), SA-1B DGC (200K).

### Stage 2b: Cold-Start SFT

```bash
JOINT_MODEL=runs/joint_4b/merged TRAIN_DATA=data/coldstart_80k.jsonl \
IMAGE_GLOBS="data/images/coco/*.tfrecord ..." \
OUT=runs/coldstart_4b SIZE=4b bash jobs/sft/stage2_coldstart.sh
```

Cold-start SFT trains on ~80K expert responses using the `samtok_coldstart` template (adaptive `<think>` on segmentation prompts, nothink on others) with loss on the final answer only.

### Stage 2 Hyperparameters

Launchers set all defaults per `SIZE` and automatically adjust gradient accumulation to keep global batch size 64 for any GPU count. After training, node 0 merges the LoRA adapter (and trained mask-token rows) into `$OUT/merged/` (`--merge-only` re-runs merging).

| | Joint SFT / Expert-SFT | Cold-start SFT |
|---|---|---|
| LoRA (all LM linears) | r = 256, α = 512, dropout 0.05 | r = 128, α = 256, dropout 0.05 |
| Mask-token vocab rows | 4,098 new rows trained (no WD); original rows frozen | all vocabulary frozen |
| Optimizer & schedule | AdamW, lr 2e-5, WD 0.1, β₂ 0.95, cosine, 5% warmup, 1 epoch | AdamW, lr 1e-5, WD 0.1, β₂ 0.95, cosine, 5% warmup, 1 epoch |
| Batch & sequence length | 64 packed sequences, max 8,192 tokens | 64 unpacked conversations, max 12,288 tokens |
| Loss & template | all assistant turns, `qwen3_5` | final answer only, `samtok_coldstart` |
| DeepSpeed | DDP (27B: ZeRO-3) | ZeRO-2 (4B: DDP; 27B: ZeRO-3) |
