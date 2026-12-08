#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Export one complete verl global_step_N directory to Hugging Face format.
set -euo pipefail
JOB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${JOB_ROOT}/env.sh"
if [[ $# != 2 ]]; then
    echo "Usage: $0 CHECKPOINT_STEP OUTPUT_MODEL" >&2
    exit 2
fi
[[ -d $1/actor ]] || { echo "Expected a global_step_N directory containing actor/" >&2; exit 1; }
[[ ! -e $2 ]] || { echo "Output already exists: $2" >&2; exit 1; }
exec uv run --no-project --python "${MOPD_PYTHON}" python -m verl.model_merger merge \
    --backend fsdp --local_dir "$1/actor" --target_dir "$2"
