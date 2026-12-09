# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Shared plumbing of the ms-swift Stage 2 launchers (sourced by stage2_joint.sh and stage2_coldstart.sh).
# Expects REPO, START_MODEL and the recipe variables; defines PY, LAUNCH, GRAD_ACCUM, IMAGE_ARGS and run_or_print.

PY=${PY:-$REPO/envs/swift/.venv/bin/python}
NPROC=${NPROC:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_PORT=${MASTER_PORT:-29500}
GBS=${GBS:-64}
DRY_RUN=0
MERGE_ONLY=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run) DRY_RUN=1; shift ;;
        --merge-only) MERGE_ONLY=1; shift ;;
        *) break ;;
    esac
done
EXTRA_ARGS=("$@")

# Keyed TFRecord image pools for modeling/swift/keyed_images.py: IMAGE_GLOBS is space-separated, SAMTOK_IMAGE_GLOBS
# comma-separated.
if [[ -z ${SAMTOK_IMAGE_GLOBS:-} && -n ${IMAGE_GLOBS:-} ]]; then
    set -f
    _globs=($IMAGE_GLOBS)
    set +f
    SAMTOK_IMAGE_GLOBS=$(IFS=,; echo "${_globs[*]}")
fi
export SAMTOK_IMAGE_GLOBS=${SAMTOK_IMAGE_GLOBS:-}
# At most 2,048 visual tokens per image (2,097,152 pixels for Qwen3.5's 32x32 pixels per token).
export IMAGE_MAX_TOKEN_NUM=${IMAGE_MAX_TOKEN_NUM:-2048}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
# TensorBoard events in $OUT/tensorboard.
export TENSORBOARD_LOGGING_DIR=${TENSORBOARD_LOGGING_DIR:-$OUT/tensorboard}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

WORLD=$(( NNODES * NPROC ))
if (( GBS % (WORLD * MBS) != 0 )); then
    echo "GBS=$GBS is not a multiple of GPUs ($WORLD) x MBS ($MBS); set GRAD_ACCUM explicitly" >&2
    [[ -n ${GRAD_ACCUM:-} ]] || exit 2
fi
GRAD_ACCUM=${GRAD_ACCUM:-$(( GBS / (WORLD * MBS) ))}

if [[ -z ${DIST_ARGS:-} ]]; then
    if (( NNODES > 1 )); then
        : "${MASTER_ADDR:?set MASTER_ADDR (address of node 0) for a multi-node run}"
        DIST_ARGS="--nnodes=$NNODES --node-rank=$NODE_RANK --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT"
    else
        DIST_ARGS="--standalone"
    fi
fi
read -r -a _dist <<<"$DIST_ARGS"
LAUNCH=("$PY" -m torch.distributed.run "${_dist[@]}" --nproc-per-node="$NPROC" -m swift.cli.sft)

OPTIONAL_ARGS=()
[[ -n ${DEEPSPEED:-} ]] && OPTIONAL_ARGS+=(--deepspeed "$DEEPSPEED")
[[ -n ${GC_KWARGS:-} ]] && OPTIONAL_ARGS+=(--gradient_checkpointing_kwargs "$GC_KWARGS")
[[ -n ${MAX_STEPS:-} ]] && OPTIONAL_ARGS+=(--max_steps "$MAX_STEPS")
[[ -n ${RESUME:-} ]] && OPTIONAL_ARGS+=(--resume_from_checkpoint "$RESUME")

run_or_print() {
    if (( DRY_RUN )); then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

last_checkpoint() {
    local dir best=-1 path
    for dir in "$1"/checkpoint-*; do
        [[ -d $dir && ${dir##*-} =~ ^[0-9]+$ ]] || continue
        (( ${dir##*-} > best )) && { best=${dir##*-}; path=$dir; }
    done
    echo "${path:-}"
}

train_and_merge() {
    # $@: the swift sft arguments. Trains into $OUT/train, then node 0 merges the last checkpoint into $OUT/merged.
    if (( ! MERGE_ONLY )); then
        if (( DRY_RUN )); then
            printf 'SAMTOK_IMAGE_GLOBS=%q IMAGE_MAX_TOKEN_NUM=%q ' "$SAMTOK_IMAGE_GLOBS" "$IMAGE_MAX_TOKEN_NUM"
            run_or_print "${LAUNCH[@]}" "$@"
        else
            mkdir -p "$OUT/logs"
            "${LAUNCH[@]}" "$@" 2>&1 | tee -a "$OUT/logs/train_node${NODE_RANK}.log"
        fi
    fi
    (( NODE_RANK == 0 )) || return 0
    local ckpt
    ckpt=$(last_checkpoint "$OUT/train")
    if (( DRY_RUN )); then
        ckpt=${ckpt:-$OUT/train/checkpoint-<last>}
    elif [[ -z $ckpt ]]; then
        echo "no checkpoint under $OUT/train" >&2
        return 1
    fi
    run_or_print "$PY" "$REPO/jobs/sft/merge_lora.py" --base "$START_MODEL" --checkpoint "$ckpt" \
        --out "$OUT/merged" --device "${MERGE_DEVICE:-cpu}"
}
