#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
# Multi-GPU launcher for the SAMTok-v2 paper benchmark evaluation suite.
#
# Usage:
#   MODEL=MSALabPKU/SAMTok-v2-4B \
#   EVAL_DATA_ROOT=/path/to/eval_data \
#   COCO_TRAIN_DIR=/path/to/coco2014/train2014 \
#   OUT_DIR=./eval_out/samtok_v2_4b \
#   bash jobs/eval/run_all.sh [--dry-run]
#
# Optional environment variables:
#   CODEC          Object tokenizer HF ID or local dir (default: MSALabPKU/SAMTok-v2-Tokenizer)
#   GPUS           Comma-separated GPU IDs (default: 0,1,2,3,4,5,6,7)
#   BATCH          Per-GPU batch size (default: 8)
#   PROTOCOL       Segmentation prompt protocol: v2 (default) or std
#   PHASES         Space-separated phases (default: "res reres gres mrrs dgc regc")
#   REGC_SETTING   zoom (default, paper) or full
#   DGC_USE_JUDGE  Set to 1 to score DGC-Bench with OPENAI_API_KEY / OPENAI_BASE_URL
#   DGC_JUDGE_MODEL  OpenAI-compatible judge model for DGC-Bench
#   REGC_JUDGE_MODEL OpenAI-compatible judge model for DLC-Bench (default: meta-llama/Llama-3.1-8B-Instruct)

set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,23p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-MSALabPKU/SAMTok-v2-4B}"
CODEC="${CODEC:-MSALabPKU/SAMTok-v2-Tokenizer}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
BATCH="${BATCH:-8}"
PROTOCOL="${PROTOCOL:-v2}"
PHASES="${PHASES:-res reres gres mrrs dgc regc}"
REGC_SETTING="${REGC_SETTING:-zoom}"
REGC_JUDGE_MODEL="${REGC_JUDGE_MODEL:-${EVAL_JUDGE_MODEL:-meta-llama/Llama-3.1-8B-Instruct}}"
EVAL_DATA_ROOT="${EVAL_DATA_ROOT:-./eval_data}"
COCO_TRAIN_DIR="${COCO_TRAIN_DIR:-${EVAL_DATA_ROOT}/coco2014/train2014}"
OUT_DIR="${OUT_DIR:-./eval_out}"

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
NSHARD="${#GPU_LIST[@]}"

run_sharded() {
  local script="$1"
  shift
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] (${NSHARD} shards on GPUs=${GPUS}) ${PYTHON} ${script} $* --shard 0/${NSHARD} --batch ${BATCH}"
    return 0
  fi
  local pids=()
  for i in "${!GPU_LIST[@]}"; do
    local gpu="${GPU_LIST[$i]}"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$script" "$@" --shard "${i}/${NSHARD}" --batch "$BATCH" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
}

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
    return 0
  fi
  "$@"
}

for phase in $PHASES; do
  case "$phase" in
    res)
      run_sharded "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task res --mode infer --model "$MODEL" --codec "$CODEC" --protocol "$PROTOCOL" \
        --data-dir "${EVAL_DATA_ROOT}/refcoco" --image-dir "$COCO_TRAIN_DIR" --out-dir "${OUT_DIR}/res"
      run_cmd "$PYTHON" "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task res --mode score --out-dir "${OUT_DIR}/res"
      ;;
    reres)
      RERES_SOURCE="${RERES_SOURCE:-${EVAL_DATA_ROOT}/rerefer}"
      run_sharded "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task reres --mode infer --model "$MODEL" --codec "$CODEC" --protocol "$PROTOCOL" \
        --data-dir "$RERES_SOURCE" --out-dir "${OUT_DIR}/reres"
      run_cmd "$PYTHON" "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task reres --mode score --out-dir "${OUT_DIR}/reres"
      ;;
    gres)
      run_sharded "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task gres --mode infer --model "$MODEL" --codec "$CODEC" --protocol "$PROTOCOL" \
        --data-dir "${EVAL_DATA_ROOT}/grefcoco" --image-dir "$COCO_TRAIN_DIR" --out-dir "${OUT_DIR}/gres"
      run_cmd "$PYTHON" "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task gres --mode score --out-dir "${OUT_DIR}/gres"
      ;;
    mrrs)
      run_sharded "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task mrrs --mode infer --model "$MODEL" --codec "$CODEC" --protocol "$PROTOCOL" \
        --data-dir "${EVAL_DATA_ROOT}/mrrs" --image-dir "$COCO_TRAIN_DIR" --out-dir "${OUT_DIR}/mrrs"
      run_cmd "$PYTHON" "${REPO_ROOT}/jobs/eval/eval_seg.py" \
        --task mrrs --mode score --out-dir "${OUT_DIR}/mrrs"
      ;;
    dgc)
      DGC_SOURCE="${DGC_SOURCE:-${EVAL_DATA_ROOT}/dgc}"
      run_sharded "${REPO_ROOT}/jobs/eval/eval_dgc.py" \
        --mode infer --model "$MODEL" --codec "$CODEC" \
        --data-dir "$DGC_SOURCE" --out-dir "${OUT_DIR}/dgc"
      DGC_SCORE_ARGS=(--mode score --data-dir "$DGC_SOURCE" --out-dir "${OUT_DIR}/dgc")
      if [[ "${DGC_USE_JUDGE:-0}" -eq 1 ]]; then
        DGC_SCORE_ARGS+=(--use-judge)
        if [[ -n "${DGC_JUDGE_MODEL:-}" ]]; then
          DGC_SCORE_ARGS+=(--judge-model "$DGC_JUDGE_MODEL")
        fi
      fi
      run_cmd "$PYTHON" "${REPO_ROOT}/jobs/eval/eval_dgc.py" "${DGC_SCORE_ARGS[@]}"
      ;;
    regc)
      run_sharded "${REPO_ROOT}/jobs/eval/eval_regc.py" \
        --mode infer --setting "$REGC_SETTING" --model "$MODEL" --codec "$CODEC" \
        --data-dir "${EVAL_DATA_ROOT}/DLC-Bench" --out-dir "${OUT_DIR}/regc_${REGC_SETTING}"
      if [[ -n "${OPENAI_API_KEY:-}" || "$DRY_RUN" -eq 1 ]]; then
        REGC_SCORE_ARGS=(--mode score --data-dir "${EVAL_DATA_ROOT}/DLC-Bench" --out-dir "${OUT_DIR}/regc_${REGC_SETTING}")
        if [[ -n "${REGC_JUDGE_MODEL:-}" ]]; then
          REGC_SCORE_ARGS+=(--judge-model "$REGC_JUDGE_MODEL")
        fi
        run_cmd "$PYTHON" "${REPO_ROOT}/jobs/eval/eval_regc.py" "${REGC_SCORE_ARGS[@]}"
      else
        echo "[regc] OPENAI_API_KEY not set; skipping LLM judge scoring"
      fi
      ;;
    *)
      echo "Unknown phase: $phase (expected: res reres gres mrrs dgc regc)" >&2
      exit 2
      ;;
  esac
done
