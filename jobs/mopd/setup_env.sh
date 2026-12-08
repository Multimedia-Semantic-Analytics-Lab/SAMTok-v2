#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Install the pinned MOPD runtime independently of the root NeMo-RL / SFT environment.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MOPD_VENV=${MOPD_VENV:-/tmp/samtok-mopd-venv}
if [[ ${1:-} == --help ]]; then
    echo 'Usage: MOPD_VENV=/tmp/samtok-mopd-venv bash jobs/mopd/setup_env.sh'
    exit 0
fi
git -C "${REPO}" submodule update --init third_parts/verl third_parts/sam2
if ! git -C "${REPO}/third_parts/verl" apply --reverse --check "${REPO}/third_parts/verl.patch" 2>/dev/null; then
    git -C "${REPO}/third_parts/verl" apply --check "${REPO}/third_parts/verl.patch"
    git -C "${REPO}/third_parts/verl" apply "${REPO}/third_parts/verl.patch"
fi
UV_PROJECT_ENVIRONMENT="${MOPD_VENV}" uv sync --project "${REPO}/envs/mopd" --python 3.12
if [[ ! -e ${REPO}/envs/mopd/.venv && ! -L ${REPO}/envs/mopd/.venv ]]; then
    ln -s "${MOPD_VENV}" "${REPO}/envs/mopd/.venv"
fi
printf 'MOPD_PYTHON=%s/bin/python\n' "${MOPD_VENV}"
