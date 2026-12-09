#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Pre-compute ms-swift cached Arrow datasets (tokenized lengths) on CPU for Megatron-SWIFT packed training.
# Uses header-only smart_resize arithmetic (modeling/swift/metadata_only_cache.py) by default so lengths are
# bit-identical to full encode without decoding or resizing JPEGs.
#
# Required: MODEL (HF checkpoint with mask tokens), SLICES (space-separated JSONL paths), OUT.
# Optional: IMAGE_GLOBS (space- or comma-separated keyed TFRecord globs), MODEL_TYPE (qwen3_5),
#           MAX_LENGTH (8192), NUM_PROC (min(nproc, 24)), METADATA_ONLY (1), PY, --dry-run.
#
#   MODEL=runs/stage1_4b/base_mt2048x2 SLICES='data/sa1b.jsonl data/coco.jsonl data/honey.jsonl' \
#     IMAGE_GLOBS='data/sa1b/*.tfrecord data/coco/*.tfrecord data/honey/images/*.tfrecord' \
#     OUT=data/stage1_cached bash jobs/sft/export_cached_dataset.sh
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  if [ "$arg" = "--dry-run" ]; then DRY_RUN=1; fi
done

REPO=$(cd "$(dirname "$0")/../.." && pwd)
if [ -z "${PY:-}" ]; then
  if [ -x "$REPO/envs/megatron/.venv/bin/python" ]; then
    PY="$REPO/envs/megatron/.venv/bin/python"
  else
    PY="${SAMTOKV2_MEGATRON_PYTHON:-/tmp/megatron_env/bin/python}"
  fi
fi

: "${MODEL:?MODEL must be set (HF checkpoint with mask tokens)}"
: "${SLICES:?SLICES must be set (space-separated JSONL files)}"
: "${OUT:?OUT must be set (output directory for cached Arrow datasets)}"

MODEL_TYPE=${MODEL_TYPE:-qwen3_5}
MAX_LENGTH=${MAX_LENGTH:-8192}
METADATA_ONLY=${METADATA_ONLY:-1}
CORES=$(nproc 2>/dev/null || echo 8)
NUM_PROC=${NUM_PROC:-$(( CORES < 24 ? CORES : 24 ))}

# Convert space- or comma-separated IMAGE_GLOBS into comma-separated SAMTOK_IMAGE_GLOBS without expanding globs.
if [ -n "${IMAGE_GLOBS:-}" ]; then
  SAMTOK_IMAGE_GLOBS=$(printf '%s' "$IMAGE_GLOBS" | tr ' \t\n' ',' | sed -e 's/,\+/,/g' -e 's/^,//' -e 's/,$//')
  export SAMTOK_IMAGE_GLOBS
fi

# Template image/video token budgets MUST match stage1.sh at train time.
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-2048}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-16}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

PLUGINS=()
if [ -n "${SAMTOK_IMAGE_GLOBS:-}" ]; then
  PLUGINS+=("$REPO/modeling/swift/keyed_images.py")
fi
if [ "$METADATA_ONLY" = 1 ]; then
  export SAMTOK_METADATA_ONLY_CACHE=1
  PLUGINS+=("$REPO/modeling/swift/metadata_only_cache.py")
fi

run_cmd() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '+ '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

[ "$DRY_RUN" = 1 ] || mkdir -p "$OUT"

set -f
for SLICE in $SLICES; do
  set +f
  STEM=$(basename "$SLICE")
  STEM=${STEM%.jsonl}
  STEM=${STEM%.json}
  DEST="$OUT/$STEM"
  if [ "$DRY_RUN" = 0 ] && [ -f "$DEST/train/dataset_info.json" ]; then
    echo "[export_cached_dataset] skip existing: $DEST/train"
    set -f
    continue
  fi
  CMD=(
    "$PY" -m swift.cli.export
    --model "$MODEL"
    --model_type "$MODEL_TYPE"
    --dataset "$SLICE"
    --max_length "$MAX_LENGTH"
    --dataset_num_proc "$NUM_PROC"
    --split_dataset_ratio 0
    --to_cached_dataset true
    --exist_ok true
    --output_dir "$DEST"
  )
  if [ ${#PLUGINS[@]} -gt 0 ]; then
    CMD+=(--custom_register_path "${PLUGINS[@]}")
  fi
  run_cmd "${CMD[@]}"
  if [ "$DRY_RUN" = 0 ]; then
    GOT=$("$PY" -c "from datasets import load_from_disk; print(len(load_from_disk('$DEST/train')))")
    echo "[export_cached_dataset] $STEM -> $DEST/train ($GOT rows)"
  fi
  set -f
done
set +f
