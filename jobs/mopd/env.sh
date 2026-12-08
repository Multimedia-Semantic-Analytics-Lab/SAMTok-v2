#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Shared Bash environment for MOPD jobs; explicit exported values override template defaults.
MOPD_JOB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -n ${MOPD_ENV_FILE:-} ]]; then
    [[ -f ${MOPD_ENV_FILE} ]] || { echo "Missing MOPD_ENV_FILE: ${MOPD_ENV_FILE}" >&2; return 1; }
    source "${MOPD_ENV_FILE}"
elif [[ -f ${MOPD_JOB_ROOT}/paths.local.env ]]; then
    source "${MOPD_JOB_ROOT}/paths.local.env"
fi
source "${MOPD_JOB_ROOT}/env.example.sh"
if [[ -n ${MOPD_CUDA_COMPAT_DIR} ]]; then
    export LD_LIBRARY_PATH="${MOPD_CUDA_COMPAT_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export PATH="$(dirname "${MOPD_PYTHON}"):${PATH}"
export PYTHONPATH="${VERL_ROOT}:${MOPD_REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_IMAGE_SCHEME_MODULES=datalib.mopd_images
