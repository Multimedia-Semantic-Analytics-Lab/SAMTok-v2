#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# 9B four-teacher MOPD recipe.
set -euo pipefail
JOB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MOPD_RECIPE=9b
export PROJECT_NAME=${PROJECT_NAME:-samtokv2_mopd}
export WANDB_MODE=${WANDB_MODE:-offline}
export MOPD_LOGGERS=${MOPD_LOGGERS:-'[console]'}
export SAMTOK_MOPD_DATA_MIX=${SAMTOK_MOPD_DATA_MIX:-original}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-samtokv2_9b_mopd}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
export ACTOR_USE_TORCH_COMPILE=${ACTOR_USE_TORCH_COMPILE:-False}
export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-True}
export ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-True}
export ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY:-True}
export ROLLOUT_FREE_CACHE_ENGINE=${ROLLOUT_FREE_CACHE_ENGINE:-True}
exec bash "${JOB_ROOT}/train.sh" "$@"
