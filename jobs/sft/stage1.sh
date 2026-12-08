#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Stage-1 SFT: teach a Qwen3.5-VL model the mask tokens on grounded dense captions.
#   1. add the 4,098 mask tokens to the base checkpoint (skipped if $MT_MODEL exists);
#   2. measure record lengths into <TRAIN_DATA>.index.npz (skipped if it exists);
#   3. full fine-tune of the language model (vision encoder and merger frozen) on packs of up to 5,120 tokens,
#      global batch 256 packs, lr 1e-5 with 500 warmup iterations, one epoch by default.
#
# Required: BASE_MODEL (HF checkpoint), TRAIN_DATA (JSONL of {messages, images}), IMAGE_GLOBS (space-separated
# globs of keyed image TFRecords), OUT. Optional: SIZE (default 4b), MT_MODEL, TRAIN_ITERS, GBS (256),
# MBS (packs per forward, default 1), NPROC (GPUs per node, default 8), DIST_ARGS (torch.distributed.run
# arguments for multi-node runs). Extra arguments are passed to modeling/sft.py.
#
#   BASE_MODEL=Qwen/Qwen3.5-4B TRAIN_DATA=data/stage1.jsonl IMAGE_GLOBS='data/sa1b/*.tfrecord' OUT=runs/stage1_4b \
#     bash jobs/sft/stage1.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${SAMTOKV2_ENV_ROOT:-/tmp/samtokv2_envs}/sft/bin/python
SIZE=${SIZE:-4b}
MT_MODEL=${MT_MODEL:-$OUT/base_mt2048x2}
SEQ=5120
GBS=${GBS:-256}
MBS=${MBS:-1}
NPROC=${NPROC:-8}
cd "$REPO"

GLOB_ARGS=()
set -f  # pass the globs through unexpanded: tfd-utils resolves them (and finds their shared index)
for g in $IMAGE_GLOBS; do GLOB_ARGS+=(--image-tfrecord-glob "$g"); done
set +f

if [ ! -f "$MT_MODEL/config.json" ]; then
  "$PY" jobs/sft/add_mask_tokens.py --src "$BASE_MODEL" --dst "$MT_MODEL"
fi
if [ ! -f "$TRAIN_DATA.index.npz" ]; then
  "$PY" jobs/data/measure_lengths.py --data "$TRAIN_DATA" --processor "$MT_MODEL" "${GLOB_ARGS[@]}"
fi
PACKS=$("$PY" -c "import numpy as np, sys; sys.path.insert(0, '.'); from datalib.sft_data import pack_indices; \
print(len(pack_indices(np.load('$TRAIN_DATA.index.npz')['lengths'], $SEQ, 1234)))")
TRAIN_ITERS=${TRAIN_ITERS:-$(( (PACKS + GBS - 1) / GBS ))}
echo "stage-1: $PACKS packs of <= $SEQ tokens, $TRAIN_ITERS iterations at global batch $GBS packs"

"$PY" -m torch.distributed.run ${DIST_ARGS:---standalone} --nproc-per-node="$NPROC" -m modeling.sft \
  --hf-path "$MT_MODEL" --train-data "$TRAIN_DATA" "${GLOB_ARGS[@]}" --out "$OUT" --size "$SIZE" \
  --freeze-vision --seq-length "$SEQ" --global-batch-size "$GBS" --micro-batch-size "$MBS" \
  --lr 1e-5 --warmup-iters 500 --train-iters "$TRAIN_ITERS" --save-interval 1000 "$@"
