#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Stage 2a — Joint SFT / Expert-SFT starting from a Stage-1 Mid-Training HF checkpoint.
#
# Paper recipe (Appendix A):
#   - ~3.4M multi-task mixture (RES x2, GRES x4, MRRS, REGC whole+crop, VQA, COCO/SA-1B DGC)
#   - Packed 8,192 tokens, global batch 64, lr 2e-5, 5% warmup, cosine decay, 1 epoch, vision frozen.
#   - Runs packed Megatron-Bridge SFT (`modeling/sft.py`) using the repository's `tfd-utils` dataloader.
#
# Usage:
#   STAGE1_MODEL="$OUT_DIR/stage1_4b/checkpoints/iter_23000/hf" \
#   TRAIN_DATA="$DATA_DIR/stage2_joint.jsonl" \
#   IMAGE_GLOBS="$DATA_DIR/images/*.tfrecord" \
#   OUT="$OUT_DIR/stage2a_joint_4b" SIZE=4b \
#       bash jobs/sft/stage2_joint.sh [--dry-run] [extra args...]
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${SAMTOKV2_ENV_ROOT:-/tmp/samtokv2_envs}/sft/bin/python

MODE=train
if [[ ${1:-} == --help ]]; then
    echo "Usage: STAGE1_MODEL=<hf_dir> TRAIN_DATA=<jsonl> IMAGE_GLOBS='<glob>' OUT=<dir> $0 [--dry-run] [extra args]"
    exit 0
fi
if [[ ${1:-} == --dry-run ]]; then
    MODE=dry-run
    shift
fi

SIZE=${SIZE:-4b}
STAGE1_MODEL=${STAGE1_MODEL:-${REPO}/workspace/models/stage1_${SIZE}}
TRAIN_DATA=${TRAIN_DATA:-${REPO}/workspace/data/stage2_joint.jsonl}
IMAGE_GLOBS=${IMAGE_GLOBS:-${REPO}/workspace/data/images/*.tfrecord}
OUT=${OUT:-${REPO}/workspace/sft/stage2a_joint_${SIZE}}
SEQ=${SEQ:-8192}
GBS=${GBS:-64}
MBS=${MBS:-1}
LR=${LR:-2e-5}
NPROC=${NPROC:-8}
cd "$REPO"

GLOB_ARGS=()
set -f
for g in $IMAGE_GLOBS; do GLOB_ARGS+=(--image-tfrecord-glob "$g"); done
set +f

if [[ ${MODE} == dry-run ]]; then
    TRAIN_ITERS=${TRAIN_ITERS:-1000}
    WARMUP_ITERS=${WARMUP_ITERS:-$(( TRAIN_ITERS / 20 ))}
    CMD=("$PY" -m torch.distributed.run ${DIST_ARGS:---standalone} --nproc-per-node="$NPROC" -m modeling.sft
        --hf-path "$STAGE1_MODEL" --train-data "$TRAIN_DATA" "${GLOB_ARGS[@]}" --out "$OUT" --size "$SIZE"
        --freeze-vision --seq-length "$SEQ" --global-batch-size "$GBS" --micro-batch-size "$MBS"
        --lr "$LR" --warmup-iters "$WARMUP_ITERS" --train-iters "$TRAIN_ITERS" --save-interval "${SAVE_INTERVAL:-1000}" "$@")
    printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi

if [ ! -f "$TRAIN_DATA.index.npz" ]; then
    "$PY" jobs/data/measure_lengths.py --data "$TRAIN_DATA" --processor "$STAGE1_MODEL" "${GLOB_ARGS[@]}"
fi
PACKS=$("$PY" -c "import numpy as np, sys; sys.path.insert(0, '.'); from datalib.sft_data import pack_indices; \
print(len(pack_indices(np.load('$TRAIN_DATA.index.npz')['lengths'], $SEQ, 1234)))")
TRAIN_ITERS=${TRAIN_ITERS:-$(( (PACKS + GBS - 1) / GBS ))}
WARMUP_ITERS=${WARMUP_ITERS:-$(( TRAIN_ITERS / 20 ))}
echo "stage-2a (${SIZE}): $PACKS packs of <= $SEQ tokens, $TRAIN_ITERS iters (warmup $WARMUP_ITERS) at GBS $GBS"

exec "$PY" -m torch.distributed.run ${DIST_ARGS:---standalone} --nproc-per-node="$NPROC" -m modeling.sft \
    --hf-path "$STAGE1_MODEL" --train-data "$TRAIN_DATA" "${GLOB_ARGS[@]}" --out "$OUT" --size "$SIZE" \
    --freeze-vision --seq-length "$SEQ" --global-batch-size "$GBS" --micro-batch-size "$MBS" \
    --lr "$LR" --warmup-iters "$WARMUP_ITERS" --train-iters "$TRAIN_ITERS" --save-interval "${SAVE_INTERVAL:-1000}" "$@"
