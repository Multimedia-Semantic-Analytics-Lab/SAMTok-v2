# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate SAMTok-v2 on REGC / DLC-Bench region captioning (Appendix C.3).

Examples:
  # Zoom-in crop inference (paper default: crops every target object)
  python jobs/eval/eval_regc.py --mode infer --setting zoom \\
      --model MSALabPKU/SAMTok-v2-4B --data-dir "$DATA_DIR/DLC-Bench" --out-dir "$OUT_DIR/regc_zoom"

  # Full-image inference
  python jobs/eval/eval_regc.py --mode infer --setting full \\
      --model MSALabPKU/SAMTok-v2-4B --data-dir "$DATA_DIR/DLC-Bench" --out-dir "$OUT_DIR/regc_full"

  # Score with an OpenAI-compatible LLM judge (Appendix C.3 uses Llama-3.1-8B-Instruct)
  OPENAI_API_KEY=... OPENAI_BASE_URL=... \\
  python jobs/eval/eval_regc.py --mode score --data-dir "$DATA_DIR/DLC-Bench" \\
      --out-dir "$OUT_DIR/regc_zoom" --judge-model meta-llama/Llama-3.1-8B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_parts/sam2"))

from modeling.eval.datasets import (  # noqa: E402
    load_dlc_qa,
    load_dlc_samples,
    load_jsonl_records,
    open_shard_writer,
    shard_items,
    write_json,
)
from modeling.eval.judge import OpenAICompatibleJudge  # noqa: E402
from modeling.eval.masks import decode_coco_mask  # noqa: E402
from modeling.eval.metrics import score_dlc  # noqa: E402
from modeling.eval.prompts import build_regc_prompt, clean_caption, crop_region  # noqa: E402
from modeling.eval.runner import DEFAULT_CODEC_ID, DEFAULT_MAX_PIXELS, SamtokEvalRunner  # noqa: E402


def _infer_regc(args: argparse.Namespace, runner: SamtokEvalRunner) -> None:
    samples = shard_items(load_dlc_samples(args.data_dir), args.shard, limit=args.limit)
    fh, done, _ = open_shard_writer(args.out_dir, args.shard)
    todo = [s for s in samples if str(s["id"]) not in done]
    print(
        f"[regc/{args.setting}] shard={args.shard} total={len(samples)} todo={len(todo)}",
        flush=True,
    )
    force_crop = args.setting == "zoom" and not args.adaptive_crop
    with fh:
        for start in range(0, len(todo), args.batch):
            chunk = todo[start : start + args.batch]
            messages_list: list[list[dict[str, Any]]] = []
            meta_list: list[dict[str, Any]] = []
            for s in chunk:
                im = Image.open(s["image"]).convert("RGB")
                w, h = im.size
                mask = decode_coco_mask(s["segmentation"], h, w)
                full_tok = runner.encode_masks(im, [mask])[0]
                rec: dict[str, Any] = {
                    "id": s["id"],
                    "class_name": s["class_name"],
                    "image_name": s["image_name"],
                    "image_size": [w, h],
                    "full_tok": full_tok,
                    "cropped": False,
                }
                crop_img = None
                crop_tok = None
                if args.setting == "zoom":
                    cropped, info = crop_region(im, mask)
                    rec.update(info)
                    if cropped is not None and (info["eligible"] or force_crop):
                        crop_img, crop_mask = cropped
                        crop_tok = runner.encode_masks(crop_img, [crop_mask])[0]
                        rec.update(cropped=True, crop_tok=crop_tok)
                raw_prompt, content = build_regc_prompt(
                    s["id"], im, full_tok, crop=crop_img, crop_tokens=crop_tok
                )
                rec["prompt"] = raw_prompt
                messages_list.append([{"role": "user", "content": content}])
                meta_list.append(rec)

            texts = runner.generate_batch(
                messages_list, max_new_tokens=args.max_new_tokens, is_seg=False
            )
            for rec, raw_text in zip(meta_list, texts):
                rec["pred_caption"] = clean_caption(raw_text)
                rec["raw_text"] = raw_text
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def _score_regc(args: argparse.Namespace) -> dict[str, Any]:
    if not args.judge_model:
        raise ValueError(
            "--judge-model (or EVAL_JUDGE_MODEL) is required to score DLC-Bench "
            "(paper default: meta-llama/Llama-3.1-8B-Instruct)"
        )
    qa = load_dlc_qa(args.data_dir)
    recs = load_jsonl_records(args.out_dir)
    if not recs:
        raise FileNotFoundError(f"No prediction records found under {args.out_dir}")
    preds = {str(r["id"]): str(r["pred_caption"]) for r in recs}
    safe_name = args.judge_model.replace("/", "_")
    cache_path = args.judge_cache or (Path(args.out_dir) / f"judge_cache_{safe_name}.json")
    judge = OpenAICompatibleJudge(args.judge_model, cache_path=cache_path)
    metrics = score_dlc(preds, qa, judge, max_workers=args.judge_workers)
    write_json(Path(args.out_dir) / "metrics.json", metrics)
    write_json(Path(args.out_dir) / f"metrics_{safe_name}.json", metrics)
    print(f"[regc score] {json.dumps(metrics, indent=2)}", flush=True)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["infer", "score", "both"], default="both")
    parser.add_argument("--setting", choices=["zoom", "full"], default="zoom",
                        help="zoom: full image + target crop (paper default); full: full image only")
    parser.add_argument("--adaptive-crop", action="store_true",
                        help="With --setting zoom, only crop objects with bbox area fraction < 0.20")
    parser.add_argument("--model", default=os.environ.get("SAMTOK_MODEL"),
                        help="Hugging Face repo ID (e.g. MSALabPKU/SAMTok-v2-4B) or local checkpoint dir")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--codec", default=os.environ.get("SAMTOK_CODEC", DEFAULT_CODEC_ID))
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH") or None)
    parser.add_argument("--data-dir", required=True, help="DLC-Bench directory (annotations.json, qa.json, images/)")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--judge-model", default=os.environ.get("EVAL_JUDGE_MODEL"),
                        help="OpenAI-compatible judge model name (uses OPENAI_API_KEY / OPENAI_BASE_URL)")
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--judge-cache", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config and DLC-Bench inputs without loading GPU models or calling APIs")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        samples = shard_items(load_dlc_samples(args.data_dir), args.shard, limit=args.limit)
        print(
            json.dumps(
                {
                    "benchmark": "dlc-bench",
                    "mode": args.mode,
                    "setting": args.setting,
                    "adaptive_crop": args.adaptive_crop,
                    "model": args.model,
                    "codec": args.codec,
                    "n_samples": len(samples),
                    "judge_model": args.judge_model,
                    "out_dir": str(args.out_dir),
                },
                indent=2,
            )
        )
        return

    if args.mode in ("infer", "both"):
        if not args.model:
            parser.error("--model (or SAMTOK_MODEL) is required for inference")
        runner = SamtokEvalRunner(
            args.model,
            args.codec,
            adapter_path=args.adapter,
            sam2_checkpoint=args.sam2_checkpoint,
            device=args.device,
            device_map=args.device_map,
            max_pixels=args.max_pixels,
            seg_think="off",
        ).load()
        _infer_regc(args, runner)

    if args.mode == "score" or (args.mode == "both" and args.judge_model):
        _score_regc(args)
    elif args.mode == "both":
        print(
            f"[regc] predictions written to {args.out_dir}; scoring needs an LLM judge: rerun with --mode score "
            "--judge-model meta-llama/Llama-3.1-8B-Instruct (or set EVAL_JUDGE_MODEL)",
            flush=True,
        )


if __name__ == "__main__":
    main()
