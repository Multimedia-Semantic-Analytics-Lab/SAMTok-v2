#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# 0.8B four-teacher MOPD recipe.
set -euo pipefail
JOB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MOPD_RECIPE=08b
export PROJECT_NAME=${PROJECT_NAME:-samtokv2_mopd}
export WANDB_MODE=${WANDB_MODE:-offline}
export MOPD_LOGGERS=${MOPD_LOGGERS:-'[console]'}
export SAMTOK_MOPD_DATA_MIX=${SAMTOK_MOPD_DATA_MIX:-original}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-samtokv2_08b_mopd}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}
export ACTOR_USE_TORCH_COMPILE=${ACTOR_USE_TORCH_COMPILE:-True}
export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-False}
export ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-False}
export ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY:-False}
export ROLLOUT_FREE_CACHE_ENGINE=${ROLLOUT_FREE_CACHE_ENGINE:-False}
exec bash "${JOB_ROOT}/train.sh" "$@"
