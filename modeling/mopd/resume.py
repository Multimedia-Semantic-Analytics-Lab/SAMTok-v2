# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Resolve same-experiment FSDP resume before allocating GPU workers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


def checkpoint_error(path: Path, world_size: int) -> str | None:
    """Check saved training components without loading large tensor shards."""
    try:
        config = json.loads((path / "actor/fsdp_config.json").read_text())
        if config["world_size"] != world_size:
            return f"world_size={config['world_size']}, expected {world_size}"
        required = [path / "data.pt", path / "actor/huggingface/config.json"]
        for rank in range(world_size):
            for component in ("model", "optim", "extra_state"):
                required.append(path / f"actor/{component}_world_size_{world_size}_rank_{rank}.pt")
        for file in required:
            if not file.is_file() or file.stat().st_size == 0:
                return f"missing or empty {file.relative_to(path)}"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return str(exc)
    return None


def resolve(directory: Path, mode: str, explicit: str | None, world_size: int) -> tuple[str, Path | None]:
    directory = directory.resolve()
    if mode == "disable":
        return mode, None
    if mode not in ("auto", "resume_path"):
        raise ValueError(f"Unsupported resume mode: {mode}")
    if explicit:
        path = Path(explicit).resolve()
        if path.parent != directory or not re.fullmatch(r"global_step_\d+", path.name):
            raise ValueError("Resume path must be a global_step_N within the selected experiment directory")
        error = checkpoint_error(path, world_size)
        if error:
            raise ValueError(f"Cannot resume {path}: {error}")
        return "resume_path", path
    if mode == "resume_path":
        raise ValueError("resume_path requires trainer.resume_from_path")

    tracker = directory / "latest_checkpointed_iteration.txt"
    candidates = [(int(p.name.removeprefix("global_step_")), p)
                  for p in directory.glob("global_step_*")
                  if p.is_dir() and re.fullmatch(r"global_step_\d+", p.name)]
    # Honor a valid tracker: newer untracked directories may still be saving.
    if tracker.exists():
        try:
            step = int(tracker.read_text().strip())
            path = directory / f"global_step_{step}"
            error = checkpoint_error(path, world_size)
            if error is None:
                return "resume_path", path
            print(f"[resume] Tracker step {step} unavailable: {error}; checking older checkpoints", file=sys.stderr)
            candidates = [(n, p) for n, p in candidates if n < step]
        except (OSError, ValueError) as exc:
            print(f"[resume] Invalid tracker: {exc}; checking saved checkpoints", file=sys.stderr)
    for _, path in sorted(candidates, reverse=True):
        error = checkpoint_error(path, world_size)
        if error is None:
            return "resume_path", path
        print(f"[resume] Skipping {path.name}: {error}", file=sys.stderr)
    if tracker.exists() or list(directory.glob("global_step_*")):
        raise ValueError(f"Existing training state but no complete checkpoint in {directory}; refusing to start from scratch")
    return "auto", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    directory, mode, explicit = args.directory, args.mode, None
    for override in args.overrides:
        key, sep, value = override.lstrip("+").partition("=")
        if not sep:
            continue
        value = value.strip("\"'")
        if key == "trainer.default_local_dir":
            directory = value
        elif key == "trainer.resume_mode":
            mode = value
        elif key == "trainer.resume_from_path":
            explicit = None if value in ("null", "None", "") else value
    try:
        mode, path = resolve(Path(directory), mode, explicit, args.world_size)
    except ValueError as exc:
        parser.exit(2, f"[resume] ERROR: {exc}\n")
    print(f"[resume] {mode}: {path or directory}", file=sys.stderr)
    if path is None and mode == "auto":
        print("[resume] No saved training state; starting from configured student", file=sys.stderr)
    print(f"trainer.resume_mode={mode}")
    print(f"trainer.resume_from_path={json.dumps(str(path)) if path else 'null'}")


if __name__ == "__main__":
    main()
