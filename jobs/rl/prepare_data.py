# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Build fixed-mix per-step RL parquet + codec-server rows for RES / GRES / MRRS Dr. GRPO.

Every consecutive block of ``--batch`` rows forms one RL step (the launcher runs ``data.shuffle=False``).
Default mix matches the paper RES Expert recipe: 32 prompts/step = 8 RES + 6 positive GRES +
6 no-target GRES + 12 MRRS across 96 steps (3,072 prompts).

Input JSONL schemas (one JSON object per line):
  * RES / GRES: ``{"uid", "image", "H", "W", "phrase" (or "prompt"), "rle": <COCO RLE or null>}``
  * MRRS: ``{"uid", "image", "H", "W", "prompt" (or "messages"), "rle": <final-round COCO RLE>,
    "mask_slots": {"0": <COCO RLE>, ...}}``

Images are stored as ``samtok-key://<key>`` (``--image-mode keys``, read via ``tfd-utils``) or
``samtok-file://<relpath>`` (``--image-mode files``). Benchmark images in ``datalib/exclusions/``
are excluded by default.

Writes ``<out>/train.parquet``, ``<out>/rows.jsonl`` (for ``modeling.rl.codec_server``), and
``<out>/manifest.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datalib.mopd import image_uri  # noqa: E402

EXCLUSIONS_DIR = Path(__file__).resolve().parents[2] / "datalib" / "exclusions"
RES_PROMPT_V2 = "Segment one COCO instance: {phrase}"
GRES_PROMPT_V2 = "Segment all matching COCO instances, or say none: {phrase}"
MRRS_SUFFIX = " Always output a mask."


def load_exclusions(extra_paths: list[str], use_default: bool) -> set[str]:
    paths = list(extra_paths)
    if use_default and EXCLUSIONS_DIR.is_dir():
        paths += sorted(glob.glob(str(EXCLUSIONS_DIR / "*.txt")))
    excluded: set[str] = set()
    for p in paths:
        with open(p) as f:
            excluded.update(f.read().split())
    return excluded


def _is_excluded(image_ref: str, excluded: set[str]) -> bool:
    if not excluded:
        return False
    base = os.path.basename(image_ref)
    stem = os.path.splitext(base)[0]
    tail = stem.rsplit("_", 1)[-1]
    return bool({image_ref, base, stem, tail} & excluded)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _make_prompt(row: dict, kind: str) -> list[dict]:
    if "prompt" in row or "messages" in row:
        msgs = list(row.get("prompt", row.get("messages")))
        if msgs and msgs[-1]["role"] == "assistant":
            msgs = msgs[:-1]
        return msgs
    phrase = row["phrase"]
    tmpl = GRES_PROMPT_V2 if kind == "gres" else RES_PROMPT_V2
    return [{"role": "user", "content": "<image>\n" + tmpl.format(phrase=phrase)}]


def build_record(
    row: dict,
    *,
    kind: str,
    no_target: bool,
    step: int,
    index: int,
    image_root: Path | None,
    image_mode: str,
    min_pixels: int = 4096,
    max_pixels: int = 2097152,
) -> tuple[dict, dict]:
    uri = image_uri(row["image"], image_root=image_root, image_mode=image_mode)
    prompt = _make_prompt(row, kind)
    mask_slots = row.get("mask_slots")
    if isinstance(mask_slots, dict):
        mask_slots_str = json.dumps(mask_slots)
    else:
        mask_slots_str = mask_slots or ""
    uid = str(row["uid"])
    data_source = "mrrs" if kind == "mr" else kind
    parquet_row = {
        "data_source": data_source,
        "prompt": prompt,
        "images": [{"image": uri, "min_pixels": min_pixels, "max_pixels": max_pixels}],
        "reward_model": {"style": "rule", "ground_truth": uid},
        "extra_info": {
            "uid": uid,
            "kind": kind,
            "no_target": bool(no_target),
            "mask_slots": mask_slots_str,
            "step": step,
            "index": index,
        },
    }
    codec_row = {
        "uid": uid,
        "image": uri,
        "H": int(row["H"]),
        "W": int(row["W"]),
        "rle": None if no_target else row.get("rle"),
        "kind": kind,
    }
    return parquet_row, codec_row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--res", type=Path, default=None, help="RES prompt JSONL")
    parser.add_argument("--gres-target", type=Path, default=None, help="Positive-target GRES JSONL")
    parser.add_argument("--gres-notarget", type=Path, default=None, help="No-target GRES JSONL")
    parser.add_argument("--mrrs", type=Path, default=None, help="MRRS multi-turn JSONL (with optional mask_slots)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--mix", default="8,6,6,12", help="Per-step counts: RES,GRES_pos,GRES_notarget,MRRS")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--image-mode", choices=["files", "keys"], default="keys")
    parser.add_argument("--min-pixels", type=int, default=4096)
    parser.add_argument("--max-pixels", type=int, default=2097152)
    parser.add_argument("--exclude-keys", action="append", default=[])
    parser.add_argument("--no-default-exclusions", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    mix = [int(x) for x in args.mix.split(",")]
    if len(mix) != 4 or any(x < 0 for x in mix) or sum(mix) != args.batch:
        parser.error(f"--mix must be 4 nonnegative integers summing to --batch ({args.batch}), got {args.mix}")

    excluded = load_exclusions(args.exclude_keys, not args.no_default_exclusions)
    rng = random.Random(args.seed)

    specs = [
        ("res", False, args.res, mix[0]),
        ("gres", False, args.gres_target, mix[1]),
        ("gres", True, args.gres_notarget, mix[2]),
        ("mr", False, args.mrrs, mix[3]),
    ]
    pools: list[tuple[str, bool, int, list[dict]]] = []
    for kind, no_target, path, per_step in specs:
        if per_step == 0:
            continue
        if path is None:
            parser.error(f"Missing source JSONL for kind={kind} (no_target={no_target}) with per-step count {per_step}")
        raw = [r for r in _read_jsonl(path) if not _is_excluded(str(r["image"]), excluded)]
        need = per_step * args.steps
        if len(raw) < need:
            raise ValueError(f"{path}: need {need} rows after exclusions, only {len(raw)} available")
        pools.append((kind, no_target, per_step, rng.sample(raw, need)))

    parquet_rows: list[dict] = []
    codec_rows: list[dict] = []
    for step in range(args.steps):
        block: list[tuple[str, bool, dict]] = []
        for kind, no_target, per_step, pool in pools:
            chunk = pool[step * per_step : (step + 1) * per_step]
            block.extend((kind, no_target, r) for r in chunk)
        rng.shuffle(block)
        for kind, no_target, r in block:
            p_row, c_row = build_record(
                r,
                kind=kind,
                no_target=no_target,
                step=step,
                index=len(parquet_rows),
                image_root=args.image_root,
                image_mode=args.image_mode,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
            )
            parquet_rows.append(p_row)
            codec_rows.append(c_row)

    import pandas as pd

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(parquet_rows).to_parquet(args.out / "train.parquet", index=False)
    with (args.out / "rows.jsonl").open("w") as f:
        for row in codec_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "steps": args.steps,
        "batch": args.batch,
        "mix": {"res": mix[0], "gres_target": mix[1], "gres_notarget": mix[2], "mrrs": mix[3]},
        "total_rows": len(parquet_rows),
        "kind_counts": dict(Counter(r["extra_info"]["kind"] for r in parquet_rows)),
        "no_target_count": sum(1 for r in parquet_rows if r["extra_info"]["no_target"]),
        "seed": args.seed,
        "image_mode": args.image_mode,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
