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
uv run --no-project --python "${MOPD_PYTHON}" python -m verl.model_merger merge \
    --backend fsdp --local_dir "$1/actor" --target_dir "$2"

missing=()
for asset in config.json chat_template.jinja generation_config.json; do
    [[ -f "$2/${asset}" ]] || missing+=("${asset}")
done
if [[ ! -f "$2/processor_config.json" && ! -f "$2/preprocessor_config.json" ]]; then
    missing+=("processor_config.json (or preprocessor_config.json)")
fi
if (( ${#missing[@]} > 0 )); then
    echo "Exported directory $2 is missing required HF asset(s): ${missing[*]}" >&2
    exit 1
fi
if [[ -f "$2/tokenizer_config.json" ]]; then
    uv run --no-project --python "${MOPD_PYTHON}" python - "$2" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
gen = json.loads((out / "generation_config.json").read_text())
eos = gen.get("eos_token_id")
eos = [eos] if isinstance(eos, int) else list(eos or [])
tok_cfg = json.loads((out / "tokenizer_config.json").read_text())
added = tok_cfg.get("added_tokens_decoder", {})
im_end = [int(k) for k, v in added.items() if isinstance(v, dict) and v.get("content") == "<|im_end|>"]
if im_end and im_end[0] not in eos:
    raise SystemExit(f"generation_config.json eos_token_id={eos} does not include <|im_end|> ({im_end[0]})")
PY
fi
