# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Export a Megatron-SWIFT checkpoint to Hugging Face format and optionally verify weight invariants.

    python jobs/sft/export_hf.py --ckpt runs/stage1_4b/mcore_ckpt --iter latest \\
        --model runs/stage1_4b/base_mt2048x2 --model-type qwen3_5 \\
        --out runs/stage1_4b/hf_export --verify-base runs/stage1_4b/base_mt2048x2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

from safetensors import safe_open


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_checkpoint(ckpt: Path, iteration: str) -> tuple[Path, int]:
    """Return ``(mcore_ckpt_dir, iter_num)`` from either a run dir or a direct ``checkpoint-<N>`` dir."""
    tracker = ckpt / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        return ckpt, int(tracker.read_text().strip())

    ckpts: list[tuple[int, Path]] = []
    for p in ckpt.iterdir():
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if m and p.is_dir() and (p / "latest_checkpointed_iteration.txt").is_file():
            ckpts.append((int(m.group(1)), p))
    if not ckpts:
        raise FileNotFoundError(f"no Megatron checkpoints found under {ckpt}")
    ckpts.sort()
    if iteration == "latest":
        it, path = ckpts[-1]
        return path, it
    want = int(iteration)
    for it, path in ckpts:
        if it == want:
            return path, it
    avail = [it for it, _ in ckpts]
    raise FileNotFoundError(f"checkpoint-{want} not found under {ckpt} (available: {avail})")


def resolve_local_hf_dir(model_ref: str) -> Path:
    p = Path(model_ref)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_ref, local_files_only=True))


def _weight_map(model_dir: Path) -> dict[str, str]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        return json.loads(idx.read_text())["weight_map"]
    with safe_open(model_dir / "model.safetensors", framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}  # noqa: SIM118


def _load_tensor(model_dir: Path, wmap: dict[str, str], key: str):
    with safe_open(model_dir / wmap[key], framework="pt") as f:
        return f.get_tensor(key)


def verify_export(
    exported_dir: Path,
    base_dir: Path,
    new_vocab_rows: int = 4098,
    expect_frozen_old_vocab: bool = True,
    expect_frozen_vision: bool = True,
) -> None:
    out_map = _weight_map(exported_dir)
    base_map = _weight_map(base_dir)

    emb_keys = [k for k in out_map if k.endswith("embed_tokens.weight")]
    if not emb_keys:
        raise RuntimeError(f"embed_tokens.weight not found in {exported_dir}")
    ek = emb_keys[0]
    e_out = _load_tensor(exported_dir, out_map, ek).float()
    e_base = _load_tensor(base_dir, base_map, ek).float()
    old = e_out.shape[0] - new_vocab_rows
    if old <= 0:
        raise RuntimeError(f"unexpected embedding shape {tuple(e_out.shape)} for new_vocab_rows={new_vocab_rows}")

    e_old_diff = (e_out[:old] - e_base[:old]).abs().max().item()
    e_new_diff = (e_out[old:] - e_base[old:]).abs().max().item()
    print(
        f"[verify] embed {tuple(e_out.shape)} | old rows max|diff|={e_old_diff:.3e} | "
        f"new rows max|diff|={e_new_diff:.3e}",
        flush=True,
    )
    ok = e_new_diff > 0.0 and (not expect_frozen_old_vocab or e_old_diff == 0.0)

    lm_keys = [k for k in out_map if k.endswith("lm_head.weight")]
    if lm_keys and lm_keys[0] in base_map:
        lk = lm_keys[0]
        l_out = _load_tensor(exported_dir, out_map, lk).float()
        l_base = _load_tensor(base_dir, base_map, lk).float()
        l_old_diff = (l_out[:old] - l_base[:old]).abs().max().item()
        l_new_diff = (l_out[old:] - l_base[old:]).abs().max().item()
        print(
            f"[verify] lm_head {tuple(l_out.shape)} | old rows max|diff|={l_old_diff:.3e} | "
            f"new rows max|diff|={l_new_diff:.3e}",
            flush=True,
        )
        ok = ok and l_new_diff > 0.0 and (not expect_frozen_old_vocab or l_old_diff == 0.0)

    if expect_frozen_vision:
        vis_keys = sorted(k for k in out_map if ".visual." in k and k in base_map)
        vis_max_diff = 0.0
        for vk in vis_keys:
            d = (_load_tensor(exported_dir, out_map, vk).float() - _load_tensor(base_dir, base_map, vk).float()).abs().max().item()
            vis_max_diff = max(vis_max_diff, d)
        print(f"[verify] vision ({len(vis_keys)} tensors) max|diff|={vis_max_diff:.3e}", flush=True)
        ok = ok and len(vis_keys) > 0 and vis_max_diff == 0.0

    print(f"[verify] VERDICT: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Megatron checkpoint dir or run mcore_ckpt directory")
    ap.add_argument("--iter", default="latest", help="iteration number or 'latest' (default: latest)")
    ap.add_argument("--model", required=True, help="HF base model directory or Hub ID (config/tokenizer)")
    ap.add_argument("--model-type", required=True, help="ms-swift model_type (e.g. qwen3_5 or qwen3_5_moe)")
    ap.add_argument("--out", required=True, help="output root; exports into <out>/iter_<07d> unless --exact-out")
    ap.add_argument("--exact-out", action="store_true", help="write HF checkpoint directly into --out")
    ap.add_argument("--thread-count", type=int, default=8)
    ap.add_argument("--verify-base", default="", help="if set, verify exported weights against this HF base")
    ap.add_argument("--new-vocab-rows", type=int, default=4098)
    ap.add_argument("--allow-old-vocab-change", action="store_true", help="do not require old vocab rows to be unchanged")
    ap.add_argument("--skip-vision-check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        target = args.out if args.exact_out else f"{args.out}/iter_<07d>"
        ckpt_str = f"{args.ckpt}/checkpoint-{args.iter}" if args.iter != "latest" else f"{args.ckpt}/checkpoint-<latest>"
        print(
            f"+ {sys.executable} -m swift.cli.export --mcore_model {ckpt_str} --model {args.model} "
            f"--model_type {args.model_type} --to_hf true --thread_count {args.thread_count} --output_dir {target}"
        )
        return

    mcore_dir, it = resolve_checkpoint(Path(args.ckpt), args.iter)
    out_dir = Path(args.out) if args.exact_out else Path(args.out) / f"iter_{it:07d}"
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(free_port())
    env["WORLD_SIZE"] = "1"
    env["RANK"] = "0"

    cmd = [
        sys.executable,
        "-m",
        "swift.cli.export",
        "--mcore_model",
        str(mcore_dir),
        "--model",
        args.model,
        "--model_type",
        args.model_type,
        "--to_hf",
        "true",
        "--thread_count",
        str(args.thread_count),
        "--output_dir",
        str(out_dir),
    ]
    print(f"[export_hf] iter {it}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)

    if not (out_dir / "config.json").is_file() or not list(out_dir.glob("*.safetensors")):
        raise RuntimeError(f"export produced no HF checkpoint in {out_dir}")

    if args.verify_base:
        verify_export(
            out_dir,
            resolve_local_hf_dir(args.verify_base),
            new_vocab_rows=args.new_vocab_rows,
            expect_frozen_old_vocab=not args.allow_old_vocab_change,
            expect_frozen_vision=not args.skip_vision_check,
        )
    print(f"[export_hf] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
