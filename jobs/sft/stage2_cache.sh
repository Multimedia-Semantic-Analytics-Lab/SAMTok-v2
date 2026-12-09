#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Measure the token length of every row of a Joint SFT / Expert-SFT source once, ahead of training
# (`swift export --to_cached_dataset`), so that the training job packs the rows without tokenizing them first. The
# released runs trained from such caches, one per source, with per-source row counts given as `<cache>/train#<rows>`
# in CACHED_DATA of jobs/sft/stage2_joint.sh. A cache keeps the messages and image keys (training still reads the
# image pools) and their lengths: rebuild it whenever the tokenizer, the chat template or IMAGE_MAX_TOKEN_NUM changes.
#
# Required: MODEL (the Stage 1 checkpoint that will be trained), TRAIN_DATA (JSONL), IMAGE_GLOBS (space-separated)
# or SAMTOK_IMAGE_GLOBS (comma-separated), OUT (cache directory; the cache is $OUT/train).
# Optional: SEQ (8192), NUM_PROC (64), PY. Extra arguments go to `swift export`. --dry-run prints the command.
#
#   MODEL=runs/stage1_4b/hf_export/iter_0022870 TRAIN_DATA=data/gres.jsonl IMAGE_GLOBS='data/images/coco/*.tfrecord' \
#   OUT=data/cache/gres bash jobs/sft/stage2_cache.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
: "${MODEL:?set MODEL}" "${TRAIN_DATA:?set TRAIN_DATA}" "${OUT:?set OUT}"
PY=${PY:-$REPO/envs/swift/.venv/bin/python}
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then
    DRY_RUN=1
    shift
fi
if [[ -z ${SAMTOK_IMAGE_GLOBS:-} && -n ${IMAGE_GLOBS:-} ]]; then
    set -f
    _globs=($IMAGE_GLOBS)
    set +f
    SAMTOK_IMAGE_GLOBS=$(IFS=,; echo "${_globs[*]}")
fi
export SAMTOK_IMAGE_GLOBS=${SAMTOK_IMAGE_GLOBS:-}
export IMAGE_MAX_TOKEN_NUM=${IMAGE_MAX_TOKEN_NUM:-2048}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

CMD=("$PY" -m swift.cli.export --to_cached_dataset true
    --model "$MODEL" --model_type qwen3_5 --template qwen3_5 --dataset "$TRAIN_DATA"
    --custom_register_path "$REPO/modeling/swift/keyed_images.py"
    --max_length "${SEQ:-8192}" --truncation_strategy delete --split_dataset_ratio 0
    --dataset_num_proc "${NUM_PROC:-64}" --output_dir "$OUT" "$@")
if (( DRY_RUN )); then
    printf '%q ' "${CMD[@]}"
    printf '\n'
else
    "${CMD[@]}"
fi
