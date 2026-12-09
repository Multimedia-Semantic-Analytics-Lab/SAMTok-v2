#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Stage 1 mid-training on Megatron-SWIFT (`megatron sft`):
#   1. add the 4,098 norm-matched mask tokens to $BASE_MODEL -> $MT_MODEL (skipped if $MT_MODEL exists);
#   2. convert $MT_MODEL from HF to Megatron dist-ckpt -> $MCORE_MODEL (`swift export --to_mcore`, skipped if present);
#   3. optionally pre-compute offline packing length caches (`CACHE_DATA=1`, `swift export --to_cached_dataset`);
#   4. full LM mid-training with frozen vision encoder + aligner, packed 5,120-token sequences, TE fused CE,
#      full activation recompute, cosine decay to 0 with 500 warmup steps, AdamW (beta2=0.95, wd=0.1);
#      trains only the 4,098 new vocabulary rows on untied backbones (0.8b/2b/9b/27b/35b-a3b) and uses
#      468-expert ESFT on 35b-a3b;
#   5. export a chosen Megatron checkpoint to Hugging Face format (`EXPORT_ITER=latest|<N>|none`).
#
# Output layout under $OUT:
#   $OUT/base_mt2048x2/                     HF checkpoint with 4,098 mask tokens (when MT_MODEL is unset)
#   $OUT/base_mcore/                        initial Megatron dist-ckpt (when MCORE_MODEL is unset)
#   $OUT/cached_dataset/<stem>/train/       optional offline Arrow length caches (when CACHE_DATA=1)
#   $OUT/mcore_ckpt/checkpoint-<N>/         Megatron checkpoints (`iter_<07d>/`, tracker, `args.json`)
#   $OUT/tensorboard/                       TensorBoard scalar logs
#   $OUT/hf_export/iter_<07d>/              exported Hugging Face checkpoint (DGC Expert for Stage 2b)
#
# Required: OUT, either BASE_MODEL or MT_MODEL, and either TRAIN_DATA (space-separated JSONL path(s)) or
#           CACHED_DATASET (space-separated `<dir>/train[#N]` entries). Set IMAGE_GLOBS for keyed TFRecord pools.
# Optional: SIZE (0.8b|2b|4b|9b|27b|35b-a3b; default 4b), PY, MT_MODEL, MCORE_MODEL, CACHE_DATA (0|1),
#           MODEL_TYPE, MBS, GBS, TP, PP, EP, MAX_LENGTH (5120), TRAIN_ITERS, WARMUP_ITERS (500), LR,
#           SAVE_STEPS, SAVE_TOTAL_LIMIT (2), LOGGING_STEPS (10), SHARDED_VOCAB (0|1), ESFT (0|1),
#           ESFT_PROFILE, NEW_VOCAB_REINIT (0|1), DATASET_NUM_PROC (32), DL_WORKERS (4), SEED (42),
#           RESUME (0|1), EXPORT_ITER (latest|<N>|none), VERIFY_EXPORT (1|0),
#           NPROC (8), NNODES (1), NODE_RANK (0), MASTER_ADDR (127.0.0.1), MASTER_PORT (29500), DIST_ARGS.
# Pass `--dry-run` to print every command without executing. Remaining arguments are appended to `megatron sft`.
#
#   BASE_MODEL=Qwen/Qwen3.5-9B TRAIN_DATA=data/stage1.jsonl \
#     IMAGE_GLOBS='data/sa1b/*.tfrecord data/coco/*.tfrecord data/honey/images/*.tfrecord' \
#     OUT=runs/stage1_9b SIZE=9b bash jobs/sft/stage1.sh
set -euo pipefail

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--dry-run" ]; then
    DRY_RUN=1
  else
    EXTRA_ARGS+=("$arg")
  fi
done

REPO=$(cd "$(dirname "$0")/../.." && pwd)
if [ -z "${PY:-}" ]; then
  if [ -x "$REPO/envs/megatron/.venv/bin/python" ]; then
    PY="$REPO/envs/megatron/.venv/bin/python"
  else
    PY="${SAMTOKV2_MEGATRON_PYTHON:-/tmp/megatron_env/bin/python}"
  fi
fi

: "${OUT:?OUT must be set}"
if [ -z "${BASE_MODEL:-}" ] && [ -z "${MT_MODEL:-}" ]; then
  echo "FATAL: set BASE_MODEL or MT_MODEL" >&2
  exit 2
fi
if [ -z "${TRAIN_DATA:-}" ] && [ -z "${CACHED_DATASET:-}" ]; then
  echo "FATAL: set TRAIN_DATA or CACHED_DATASET" >&2
  exit 2
fi

SIZE=${SIZE:-4b}
case "$SIZE" in
  0.8b|08b)
    _MODEL_TYPE=qwen3_5; _ARCH=dense; _MBS=2; _GBS=256; _TP=1; _PP=1; _EP=1
    _ITERS=22870; _LR=1e-5; _SAVE=1000; _SHARDED=1; _ESFT=0 ;;
  2b)
    _MODEL_TYPE=qwen3_5; _ARCH=dense; _MBS=2; _GBS=256; _TP=1; _PP=1; _EP=1
    _ITERS=22870; _LR=1e-5; _SAVE=1000; _SHARDED=1; _ESFT=0 ;;
  4b)
    # Qwen3.5-4B has tied word embeddings; the released run trained the full tied vocab table.
    _MODEL_TYPE=qwen3_5; _ARCH=dense; _MBS=2; _GBS=256; _TP=1; _PP=1; _EP=1
    _ITERS=22870; _LR=1e-5; _SAVE=1000; _SHARDED=0; _ESFT=0 ;;
  9b)
    _MODEL_TYPE=qwen3_5; _ARCH=dense; _MBS=2; _GBS=256; _TP=1; _PP=1; _EP=1
    _ITERS=22870; _LR=1e-5; _SAVE=1000; _SHARDED=1; _ESFT=0 ;;
  27b)
    _MODEL_TYPE=qwen3_5; _ARCH=dense; _MBS=2; _GBS=256; _TP=1; _PP=4; _EP=1
    _ITERS=22870; _LR=1e-5; _SAVE=2000; _SHARDED=1; _ESFT=0 ;;
  35b-a3b|35b)
    _MODEL_TYPE=qwen3_5_moe; _ARCH=moe; _MBS=4; _GBS=512; _TP=1; _PP=1; _EP=8
    _ITERS=11435; _LR=5e-5; _SAVE=1000; _SHARDED=1; _ESFT=1 ;;
  *)
    echo "FATAL: unsupported SIZE=$SIZE (expected 0.8b|2b|4b|9b|27b|35b-a3b)" >&2
    exit 2 ;;
esac

MODEL_TYPE=${MODEL_TYPE:-$_MODEL_TYPE}
ARCH=${ARCH:-$_ARCH}
MBS=${MBS:-$_MBS}
GBS=${GBS:-$_GBS}
TP=${TP:-$_TP}
PP=${PP:-$_PP}
EP=${EP:-$_EP}
MAX_LENGTH=${MAX_LENGTH:-5120}
TRAIN_ITERS=${TRAIN_ITERS:-$_ITERS}
WARMUP_ITERS=${WARMUP_ITERS:-500}
LR=${LR:-$_LR}
SAVE_STEPS=${SAVE_STEPS:-$_SAVE}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-2}
LOGGING_STEPS=${LOGGING_STEPS:-10}
SHARDED_VOCAB=${SHARDED_VOCAB:-$_SHARDED}
ESFT=${ESFT:-$_ESFT}
ESFT_PROFILE=${ESFT_PROFILE:-$REPO/jobs/sft/esft_profile_35b_a3b.json}
NEW_VOCAB_REINIT=${NEW_VOCAB_REINIT:-0}
CACHE_DATA=${CACHE_DATA:-0}
DATASET_NUM_PROC=${DATASET_NUM_PROC:-32}
DL_WORKERS=${DL_WORKERS:-4}
SEED=${SEED:-42}
RESUME=${RESUME:-0}
EXPORT_ITER=${EXPORT_ITER:-latest}
VERIFY_EXPORT=${VERIFY_EXPORT:-1}
THREAD_COUNT=${THREAD_COUNT:-8}

NPROC=${NPROC:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

MT_MODEL=${MT_MODEL:-$OUT/base_mt2048x2}
MCORE_MODEL=${MCORE_MODEL:-$OUT/base_mcore}
CKPT_DIR="$OUT/mcore_ckpt"
TB_DIR="$OUT/tensorboard"
HF_EXPORT_DIR="$OUT/hf_export"

run_cmd() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '+ '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

# Avoid ELOOP inside transformer_engine's recursive CUDA_HOME scan when the image has a self-referential link.
if [ "$DRY_RUN" = 0 ]; then
  _cuda_real=$(readlink -f "${CUDA_HOME:-/usr/local/cuda}" 2>/dev/null || true)
  if [ -n "$_cuda_real" ] && [ -L "$_cuda_real/$(basename "$_cuda_real")" ]; then
    _cuda_mirror="/tmp/samtok_cuda_home_noloop_$$"
    mkdir -p "$_cuda_mirror"
    for _e in "$_cuda_real"/* "$_cuda_real"/.[!.]*; do
      [ -e "$_e" ] || continue
      [ "$(basename "$_e")" = "$(basename "$_cuda_real")" ] && continue
      ln -sfn "$_e" "$_cuda_mirror/$(basename "$_e")"
    done
    export CUDA_HOME="$_cuda_mirror" CUDA_PATH="$_cuda_mirror"
    trap 'rm -rf "$_cuda_mirror"' EXIT
  fi
fi

# Convert space- or comma-separated IMAGE_GLOBS into comma-separated SAMTOK_IMAGE_GLOBS without expanding globs.
if [ -n "${IMAGE_GLOBS:-}" ]; then
  SAMTOK_IMAGE_GLOBS=$(printf '%s' "$IMAGE_GLOBS" | tr ' \t\n' ',' | sed -e 's/,\+/,/g' -e 's/^,//' -e 's/,$//')
  export SAMTOK_IMAGE_GLOBS
fi

export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-2048}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SAMTOK_NEW_VOCAB_MCORE="$SHARDED_VOCAB"
export SAMTOK_NEW_VOCAB_REINIT="$NEW_VOCAB_REINIT"

cd "$REPO"
[ "$DRY_RUN" = 1 ] || mkdir -p "$OUT" "$CKPT_DIR" "$TB_DIR"

# Step 1: add 4,098 norm-matched mask tokens if MT_MODEL does not already exist (and is not a Hub repo ID).
if [ -n "${BASE_MODEL:-}" ] && [ ! -f "$MT_MODEL/config.json" ]; then
  run_cmd "$PY" jobs/sft/add_mask_tokens.py --src "$BASE_MODEL" --dst "$MT_MODEL"
fi

# Step 2: HF -> Megatron dist-ckpt conversion.
if [ ! -f "$MCORE_MODEL/latest_checkpointed_iteration.txt" ]; then
  if [ "$DRY_RUN" = 1 ]; then
    run_cmd env MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 WORLD_SIZE=1 RANK=0 \
      "$PY" -m swift.cli.export --model "$MT_MODEL" --model_type "$MODEL_TYPE" \
      --to_mcore true --thread_count "$THREAD_COUNT" --output_dir "$MCORE_MODEL"
  else
    _conv_port=$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    MASTER_ADDR=127.0.0.1 MASTER_PORT="$_conv_port" WORLD_SIZE=1 RANK=0 \
      "$PY" -m swift.cli.export --model "$MT_MODEL" --model_type "$MODEL_TYPE" \
      --to_mcore true --thread_count "$THREAD_COUNT" --output_dir "$MCORE_MODEL"
  fi
fi

# Step 3: optional offline cached-dataset export (pre-computes lengths once on CPU).
DATA_ARGS=()
if [ -n "${CACHED_DATASET:-}" ]; then
  read -r -a _CACHES <<<"$CACHED_DATASET"
  DATA_ARGS=(--cached_dataset "${_CACHES[@]}")
elif [ "$CACHE_DATA" = 1 ]; then
  CACHE_OUT="$OUT/cached_dataset"
  CACHE_CMD=(env PY="$PY" MODEL="$MT_MODEL" MODEL_TYPE="$MODEL_TYPE" SLICES="$TRAIN_DATA" OUT="$CACHE_OUT" bash jobs/sft/export_cached_dataset.sh)
  [ "$DRY_RUN" = 1 ] && CACHE_CMD+=(--dry-run)
  "${CACHE_CMD[@]}"
  _CACHES=()
  set -f
  for _s in $TRAIN_DATA; do
    _stem=$(basename "$_s"); _stem=${_stem%.jsonl}; _stem=${_stem%.json}
    _CACHES+=("$CACHE_OUT/$_stem/train")
  done
  set +f
  DATA_ARGS=(--cached_dataset "${_CACHES[@]}")
else
  set -f
  _RAW=()
  for _s in $TRAIN_DATA; do _RAW+=("$_s"); done
  set +f
  DATA_ARGS=(--dataset "${_RAW[@]}")
fi

# Step 4: Megatron-SWIFT training.
PLUGINS=()
if [ -n "${SAMTOK_IMAGE_GLOBS:-}" ]; then
  PLUGINS+=("$REPO/modeling/swift/keyed_images.py")
fi
if [ "$SHARDED_VOCAB" = 1 ] || [ "$NEW_VOCAB_REINIT" = 1 ]; then
  PLUGINS+=("$REPO/modeling/swift/new_vocab_rows_mcore.py")
fi
if [ "$ESFT" = 1 ]; then
  export SAMTOK_ESFT_PROFILE="$ESFT_PROFILE"
  export SAMTOK_ESFT_FREEZE_ROUTER="${SAMTOK_ESFT_FREEZE_ROUTER:-1}"
  export SAMTOK_ESFT_FORCE_LOCAL0="${SAMTOK_ESFT_FORCE_LOCAL0:-1}"
  export SAMTOK_ESFT_TRAIN_SHARED="${SAMTOK_ESFT_TRAIN_SHARED:-1}"
  export SAMTOK_ESFT_WGRAD_SUBSET="${SAMTOK_ESFT_WGRAD_SUBSET:-1}"
  PLUGINS+=("$REPO/modeling/swift/esft_mcore.py")
fi

MOE_ARGS=(--expert_model_parallel_size "$EP")
if [ "$ARCH" = moe ]; then
  MOE_ARGS+=(--moe_grouped_gemm true --moe_shared_expert_overlap true --moe_permute_fusion true)
fi

LOAD_MODEL="$MCORE_MODEL"
RESUME_ARGS=(--finetune true)
if [ "$RESUME" = 1 ] && [ "$DRY_RUN" = 0 ]; then
  _latest=$(find "$CKPT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -n 1 || true)
  if [ -n "$_latest" ] && [ -f "$_latest/latest_checkpointed_iteration.txt" ]; then
    LOAD_MODEL="$_latest"
    RESUME_ARGS=(--finetune false)
    echo "[stage1] resuming from $LOAD_MODEL"
  fi
fi

if [ -n "${DIST_ARGS:-}" ]; then
  read -r -a _DIST <<<"$DIST_ARGS"
elif [ "$NNODES" -gt 1 ]; then
  _DIST=(--nproc_per_node "$NPROC" --nnodes "$NNODES" --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")
else
  _DIST=(--standalone --nproc_per_node "$NPROC")
fi

TRAIN_CMD=(
  "$PY" -m torch.distributed.run "${_DIST[@]}"
  -m swift.cli._megatron.sft
  --mcore_model "$LOAD_MODEL" "${RESUME_ARGS[@]}"
  --model "$MT_MODEL"
  --model_type "$MODEL_TYPE"
  "${DATA_ARGS[@]}"
  --tuner_type full
  --freeze_llm false --freeze_vit true --freeze_aligner true
  --tensor_model_parallel_size "$TP"
  --pipeline_model_parallel_size "$PP"
  "${MOE_ARGS[@]}"
  --sequence_parallel true
  --recompute_granularity full --recompute_method uniform --recompute_num_layers 1
  --cross_entropy_loss_fusion true --cross_entropy_fusion_impl te
  --packing true --max_length "$MAX_LENGTH"
  --micro_batch_size "$MBS" --global_batch_size "$GBS"
  --train_iters "$TRAIN_ITERS" --lr "$LR" --min_lr 0 --lr_decay_style cosine --lr_warmup_iters "$WARMUP_ITERS"
  --weight_decay 0.1 --clip_grad 1.0 --adam_beta1 0.9 --adam_beta2 0.95
  --bf16 true --use_distributed_optimizer true
  --seed "$SEED" --data_seed "$SEED"
  --dataset_num_proc "$DATASET_NUM_PROC"
  --dataloader_num_workers "$DL_WORKERS" --dataloader_prefetch_factor 4
  --output_dir "$CKPT_DIR" --tensorboard_dir "$TB_DIR" --add_version false
  --save_steps "$SAVE_STEPS" --save_total_limit "$SAVE_TOTAL_LIMIT" --save_safetensors false --no_save_rng true
  --logging_steps "$LOGGING_STEPS"
)
if [ ${#PLUGINS[@]} -gt 0 ]; then
  TRAIN_CMD+=(--custom_register_path "${PLUGINS[@]}")
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  TRAIN_CMD+=("${EXTRA_ARGS[@]}")
fi

run_cmd "${TRAIN_CMD[@]}"

# Step 5: mcore -> HF export + verification (master node only in multi-node runs).
if [ "$EXPORT_ITER" != "none" ] && [ "$NODE_RANK" = 0 ]; then
  EXP_CMD=(
    "$PY" jobs/sft/export_hf.py
    --ckpt "$CKPT_DIR"
    --iter "$EXPORT_ITER"
    --model "$MT_MODEL"
    --model-type "$MODEL_TYPE"
    --out "$HF_EXPORT_DIR"
    --thread-count "$THREAD_COUNT"
  )
  if [ "$VERIFY_EXPORT" = 1 ]; then
    EXP_CMD+=(--verify-base "$MT_MODEL")
    if [ "$SHARDED_VOCAB" != 1 ]; then
      EXP_CMD+=(--allow-old-vocab-change)
    fi
  fi
  [ "$DRY_RUN" = 1 ] && EXP_CMD+=(--dry-run)
  run_cmd "${EXP_CMD[@]}"
fi
