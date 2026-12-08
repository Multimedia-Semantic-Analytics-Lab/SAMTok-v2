#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Stage 2b — Cold-start SFT on ~80K expert-generated responses (~20K per expert), initializing MOPD.
#
# Paper recipe (Appendix A):
#   - Starts from the Stage-2a Joint SFT checkpoint
#   - ~80K expert responses (~20K RES/GRES/MRRS + ~20K REGC + ~20K DGC + ~20K VQA)
#   - LoRA r=128 / alpha=256, lr 1e-5, cosine schedule with 5% warmup, global batch 64,
#     max sequence length 12,288 without packing, 1 epoch; merge LoRA weights before MOPD.
#   - Runs Megatron-Bridge SFT (`modeling/sft.py`) using the repository's `tfd-utils` dataloader.
#
# Usage:
#   JOINT_MODEL="$OUT_DIR/stage2a_joint_4b/hf" \
#   TRAIN_DATA="$DATA_DIR/coldstart_80k.jsonl" \
#   IMAGE_GLOBS="$DATA_DIR/images/*.tfrecord" \
#   OUT="$OUT_DIR/stage2b_coldstart_4b" SIZE=4b \
#       bash jobs/sft/stage2_coldstart.sh [--dry-run] [extra args...]
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${SAMTOKV2_ENV_ROOT:-/tmp/samtokv2_envs}/sft/bin/python

MODE=train
if [[ ${1:-} == --help ]]; then
    echo "Usage: JOINT_MODEL=<hf_dir> TRAIN_DATA=<jsonl> IMAGE_GLOBS='<glob>' OUT=<dir> $0 [--dry-run] [extra args]"
    exit 0
fi
if [[ ${1:-} == --dry-run ]]; then
    MODE=dry-run
    shift
fi

SIZE=${SIZE:-4b}
JOINT_MODEL=${JOINT_MODEL:-${REPO}/workspace/models/joint_sft_${SIZE}}
TRAIN_DATA=${TRAIN_DATA:-${REPO}/workspace/data/coldstart_80k.jsonl}
IMAGE_GLOBS=${IMAGE_GLOBS:-${REPO}/workspace/data/images/*.tfrecord}
OUT=${OUT:-${REPO}/workspace/sft/stage2b_coldstart_${SIZE}}
SEQ=${SEQ:-12288}
GBS=${GBS:-64}
MBS=${MBS:-1}
LR=${LR:-1e-5}
NPROC=${NPROC:-8}
cd "$REPO"

GLOB_ARGS=()
set -f
for g in $IMAGE_GLOBS; do GLOB_ARGS+=(--image-tfrecord-glob "$g"); done
set +f

if [[ ${MODE} == dry-run ]]; then
    TRAIN_ITERS=${TRAIN_ITERS:-1250}
    WARMUP_ITERS=${WARMUP_ITERS:-$(( TRAIN_ITERS / 20 ))}
    CMD=("$PY" -m torch.distributed.run ${DIST_ARGS:---standalone} --nproc-per-node="$NPROC" -m modeling.sft
        --hf-path "$JOINT_MODEL" --train-data "$TRAIN_DATA" "${GLOB_ARGS[@]}" --out "$OUT" --size "$SIZE"
        --freeze-vision --seq-length "$SEQ" --global-batch-size "$GBS" --micro-batch-size "$MBS"
        --lr "$LR" --warmup-iters "$WARMUP_ITERS" --train-iters "$TRAIN_ITERS" --save-interval "${SAVE_INTERVAL:-500}" "$@")
    printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi

if [ ! -f "$TRAIN_DATA.index.npz" ]; then
    "$PY" jobs/data/measure_lengths.py --data "$TRAIN_DATA" --processor "$JOINT_MODEL" "${GLOB_ARGS[@]}"
fi
PACKS=$("$PY" -c "import numpy as np, sys; sys.path.insert(0, '.'); from datalib.sft_data import pack_indices; \
print(len(pack_indices(np.load('$TRAIN_DATA.index.npz')['lengths'], $SEQ, 1234)))")
TRAIN_ITERS=${TRAIN_ITERS:-$(( (PACKS + GBS - 1) / GBS ))}
WARMUP_ITERS=${WARMUP_ITERS:-$(( TRAIN_ITERS / 20 ))}
echo "stage-2b cold-start (${SIZE}): $PACKS packs of <= $SEQ tokens, $TRAIN_ITERS iters (warmup $WARMUP_ITERS) at GBS $GBS"

exec "$PY" -m torch.distributed.run ${DIST_ARGS:---standalone} --nproc-per-node="$NPROC" -m modeling.sft \
    --hf-path "$JOINT_MODEL" --train-data "$TRAIN_DATA" "${GLOB_ARGS[@]}" --out "$OUT" --size "$SIZE" \
    --freeze-vision --seq-length "$SEQ" --global-batch-size "$GBS" --micro-batch-size "$MBS" \
    --lr "$LR" --warmup-iters "$WARMUP_ITERS" --train-iters "$TRAIN_ITERS" --save-interval "${SAVE_INTERVAL:-500}" "$@"
