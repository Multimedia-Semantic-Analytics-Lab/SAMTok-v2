# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate SAMTok-v2 on RES, Re-RES, GRES, and MRRS (Appendix C.2).

Examples:
  # Official RES (8 splits)
  python jobs/eval/eval_seg.py --task res --model MSALabPKU/SAMTok-v2-4B \\
      --data-dir "$DATA_DIR/refcoco" --image-dir "$DATA_DIR/coco2014/train2014" \\
      --out-dir "$OUT_DIR/res"

  # Re-RES (3 validation splits from tfd-utils TFRecords or Hugging Face MSALabPKU/Re-RES)
  python jobs/eval/eval_seg.py --task reres --model MSALabPKU/SAMTok-v2-4B \\
      --data-dir "$EVAL_DATA_ROOT/rerefer" --out-dir "$OUT_DIR/reres"

  # GRES (val, testA, testB)
  python jobs/eval/eval_seg.py --task gres --model MSALabPKU/SAMTok-v2-4B \\
      --data-dir "$DATA_DIR/grefcoco" --image-dir "$DATA_DIR/coco2014/train2014" \\
      --out-dir "$OUT_DIR/gres"

  # MRRS (15 splits: 3 datasets x rounds 1..5)
  python jobs/eval/eval_seg.py --task mrrs --model MSALabPKU/SAMTok-v2-4B \\
      --data-dir "$DATA_DIR/mrrs" --image-dir "$DATA_DIR/coco2014/train2014" \\
      --out-dir "$OUT_DIR/mrrs"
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
    GRES_SPLITS,
    MRRS_SPLITS,
    RERES_DATASETS,
    RES_SPLITS,
    load_gres_samples,
    load_jsonl_records,
    load_mrrs_samples,
    load_res_samples,
    load_reres_samples,
    open_shard_writer,
    shard_items,
    write_json,
)
from modeling.eval.masks import decode_coco_mask, mask_to_rle, rle_to_mask  # noqa: E402
from modeling.eval.metrics import aggregate_splits, score_gres, score_mrrs, score_res  # noqa: E402
from modeling.eval.runner import DEFAULT_CODEC_ID, DEFAULT_MAX_PIXELS, SamtokEvalRunner  # noqa: E402


def _resolve_splits(task: str, splits_arg: str) -> list[str]:
    if splits_arg != "all":
        return [s.strip() for s in splits_arg.split(",") if s.strip()]
    if task == "res":
        return [f"{ds}_{sp}" for ds, sp in RES_SPLITS]
    if task == "reres":
        return list(RERES_DATASETS)
    if task == "gres":
        return list(GRES_SPLITS)
    return list(MRRS_SPLITS)


def _split_res_name(name: str) -> tuple[str, str]:
    ds, _, sp = name.rpartition("_")
    if not ds or not sp:
        raise ValueError(f"Expected RES split '<dataset>_<split>', got {name!r}")
    return ds, sp


def _infer_res(args: argparse.Namespace, runner: SamtokEvalRunner, splits: list[str]) -> None:
    think = args.seg_think != "off"
    for split_key in splits:
        ds, sp = _split_res_name(split_key)
        samples = shard_items(
            load_res_samples(args.data_dir, ds, sp, image_dir=args.image_dir, protocol=args.protocol),
            args.shard,
            limit=args.limit,
        )
        out_dir = Path(args.out_dir) / f"res_{split_key}"
        fh, done, _ = open_shard_writer(out_dir, args.shard)
        todo = [s for s in samples if str(s["id"]) not in done]
        print(f"[res/{split_key}] shard={args.shard} total={len(samples)} todo={len(todo)}", flush=True)
        with fh:
            for start in range(0, len(todo), args.batch):
                chunk = todo[start : start + args.batch]
                images = [Image.open(s["image"]).convert("RGB") for s in chunk]
                texts = runner.generate_single_turn(
                    images, [s["question"] for s in chunk], max_new_tokens=args.max_new_tokens, is_seg=True
                )
                for s, im, txt in zip(chunk, images, texts):
                    w, h = im.size
                    gt = decode_coco_mask(s["rle"], h, w)
                    pred = runner.decode_segmentation_text(txt, im, single=True, think=think)
                    rec = {
                        "id": str(s["id"]),
                        "image_id": s["image_id"],
                        "phrase": s["phrase"],
                        "gt_masks": [mask_to_rle(gt)],
                        "prediction_masks": [mask_to_rle(pred)],
                        "text": txt,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()


def _infer_reres(args: argparse.Namespace, runner: SamtokEvalRunner, splits: list[str]) -> None:
    think = args.seg_think != "off"
    for ds in splits:
        all_samples, image_store = load_reres_samples(
            args.data_dir,
            ds,
            image_dir=args.image_dir,
            caption=args.reres_caption,
            mask_source=args.reres_mask,
            drop_unfixable=not args.keep_unfixable,
            protocol=args.protocol,
        )
        samples = shard_items(all_samples, args.shard, limit=args.limit)
        out_dir = Path(args.out_dir) / f"reres_{ds}_val"
        fh, done, _ = open_shard_writer(out_dir, args.shard)
        todo = [s for s in samples if str(s["id"]) not in done]
        print(f"[reres/{ds}] shard={args.shard} total={len(samples)} todo={len(todo)}", flush=True)
        with fh:
            for start in range(0, len(todo), args.batch):
                chunk = todo[start : start + args.batch]
                images = [image_store.get(s["key"]) for s in chunk]
                texts = runner.generate_single_turn(
                    images, [s["question"] for s in chunk], max_new_tokens=args.max_new_tokens, is_seg=True
                )
                for s, im, txt in zip(chunk, images, texts):
                    w, h = im.size
                    gt = decode_coco_mask(s["rle"], h, w)
                    pred = runner.decode_segmentation_text(txt, im, single=True, think=think)
                    rec = {
                        "id": str(s["id"]),
                        "image_id": s["image_id"],
                        "phrase": s["phrase"],
                        "gt_masks": [mask_to_rle(gt)],
                        "prediction_masks": [mask_to_rle(pred)],
                        "text": txt,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()


def _infer_gres(args: argparse.Namespace, runner: SamtokEvalRunner, splits: list[str]) -> None:
    think = args.seg_think != "off"
    for sp in splits:
        samples = shard_items(
            load_gres_samples(args.data_dir, sp, image_dir=args.image_dir, protocol=args.protocol),
            args.shard,
            limit=args.limit,
        )
        out_dir = Path(args.out_dir) / f"gres_{sp}"
        fh, done, _ = open_shard_writer(out_dir, args.shard)
        todo = [s for s in samples if str(s["id"]) not in done]
        print(f"[gres/{sp}] shard={args.shard} total={len(samples)} todo={len(todo)}", flush=True)
        skipped = 0
        with fh:
            for start in range(0, len(todo), args.batch):
                chunk = todo[start : start + args.batch]
                images = [Image.open(s["image"]).convert("RGB") for s in chunk]
                texts = runner.generate_single_turn(
                    images, [s["question"] for s in chunk], max_new_tokens=args.max_new_tokens, is_seg=True
                )
                for s, im, txt in zip(chunk, images, texts):
                    w, h = im.size
                    gt = s["gt"]
                    if isinstance(gt, dict) and "size" in gt and (int(gt["size"][0]) != h or int(gt["size"][1]) != w):
                        skipped += 1
                        continue
                    pred = runner.decode_segmentation_text(txt, im, single=False, think=think)
                    rec = {
                        "id": str(s["id"]),
                        "gt_masks": gt,
                        "pred_masks": mask_to_rle(pred),
                        "text": txt,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
        if skipped:
            print(f"[gres/{sp}] skipped {skipped} image/annotation size-mismatch records", flush=True)


def _infer_mrrs(args: argparse.Namespace, runner: SamtokEvalRunner, splits: list[str]) -> None:
    think = args.seg_think != "off"
    prefix = "mrrs_anchor" if args.mrrs_anchor else "mrrs"
    for sp in splits:
        samples = shard_items(
            load_mrrs_samples(
                args.data_dir,
                sp,
                image_dir=args.image_dir,
                protocol=args.protocol,
                anchor=args.mrrs_anchor,
            ),
            args.shard,
            limit=args.limit,
        )
        out_dir = Path(args.out_dir) / f"{prefix}_{sp}"
        fh, done, _ = open_shard_writer(out_dir, args.shard)
        todo = [s for s in samples if str(s["id"]) not in done]
        print(f"[{prefix}/{sp}] shard={args.shard} total={len(samples)} todo={len(todo)}", flush=True)
        with fh:
            for start in range(0, len(todo), args.batch):
                chunk = todo[start : start + args.batch]
                images: list[Image.Image] = []
                messages_list: list[list[dict[str, Any]]] = []
                for s in chunk:
                    im = Image.open(s["image"]).convert("RGB")
                    images.append(im)
                    slot_tokens: dict[str, str] = {}
                    if s["masks"]:
                        keys = sorted(s["masks"], key=lambda k: int(k))
                        hist_masks = [rle_to_mask(s["masks"][k][0] if isinstance(s["masks"][k], list) else s["masks"][k]) for k in keys]
                        slot_tokens = dict(zip(keys, runner.encode_masks(im, hist_masks)))
                    msgs: list[dict[str, Any]] = []
                    for turn in s["turns"]:
                        val = str(turn["value"])
                        for k, tok in slot_tokens.items():
                            val = val.replace(f"{{MASK{k}}}", tok)
                        role = turn.get("from", turn.get("role"))
                        if role in ("human", "user"):
                            if "<image>" in val:
                                content: list[dict[str, Any]] = [
                                    {"type": "image", "image": im},
                                    {"type": "text", "text": val.replace("<image>\n", "").replace("<image>", "").strip()},
                                ]
                            else:
                                content = [{"type": "text", "text": val}]
                            msgs.append({"role": "user", "content": content})
                        else:
                            msgs.append({"role": "assistant", "content": [{"type": "text", "text": val}]})
                    messages_list.append(msgs)

                texts = runner.generate_batch(
                    messages_list, max_new_tokens=args.max_new_tokens, is_seg=True
                )
                for s, im, txt in zip(chunk, images, texts):
                    pred = runner.decode_segmentation_text(txt, im, single=True, think=think)
                    rec = {
                        "id": str(s["id"]),
                        "gt_masks": s["target_masks"],
                        "prediction_masks": mask_to_rle(pred) if pred.any() else None,
                        "text": txt,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()


def _score_task(args: argparse.Namespace, splits: list[str]) -> dict[str, Any]:
    per_split: dict[str, dict[str, Any]] = {}
    for sp in splits:
        if args.task == "res":
            split_dir = Path(args.out_dir) / f"res_{sp}"
            scorer = score_res
        elif args.task == "reres":
            split_dir = Path(args.out_dir) / f"reres_{sp}_val"
            scorer = score_res
        elif args.task == "gres":
            split_dir = Path(args.out_dir) / f"gres_{sp}"
            scorer = score_gres
        else:
            prefix = "mrrs_anchor" if args.mrrs_anchor else "mrrs"
            split_dir = Path(args.out_dir) / f"{prefix}_{sp}"
            scorer = score_mrrs

        if not split_dir.is_dir():
            continue
        recs = load_jsonl_records(split_dir)
        if not recs:
            continue
        metrics = scorer(recs)
        write_json(split_dir / "metrics.json", metrics)
        per_split[sp] = metrics
        print(f"[{args.task}/{sp}] {json.dumps(metrics)}", flush=True)

    summary: dict[str, Any] = {
        "task": args.task,
        "splits": per_split,
        "mean_gIoU": aggregate_splits(per_split, "gIoU"),
        "mean_cIoU": aggregate_splits(per_split, "cIoU"),
    }
    if args.task == "gres":
        summary["mean_N_acc"] = aggregate_splits(per_split, "N_acc")
        summary["mean_T_acc"] = aggregate_splits(per_split, "T_acc")
    else:
        summary["mean_acc50"] = aggregate_splits(per_split, "acc50")

    write_json(Path(args.out_dir) / "summary.json", summary)
    print(f"[{args.task} summary] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", required=True, choices=["res", "reres", "gres", "mrrs"])
    parser.add_argument("--mode", choices=["infer", "score", "both"], default="both")
    parser.add_argument("--model", default=os.environ.get("SAMTOK_MODEL"),
                        help="Hugging Face repo ID (e.g. MSALabPKU/SAMTok-v2-4B) or local checkpoint dir")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--codec", default=os.environ.get("SAMTOK_CODEC", DEFAULT_CODEC_ID),
                        help="Object tokenizer HF repo ID or local checkpoint dir")
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH") or None)
    parser.add_argument("--data-dir", required=False,
                        help="Annotation directory, TFRecord path/glob, or HF repo ID (e.g. MSALabPKU/Re-RES)")
    parser.add_argument("--image-dir", default=None, help="Root directory for image files (e.g. COCO train2014)")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--splits", default="all", help="Comma-separated split names or 'all'")
    parser.add_argument("--protocol", choices=["v2", "std"], default="v2",
                        help="Prompt protocol (v2: MOPD/Expert-SFT/RES Expert; std: Joint SFT)")
    parser.add_argument("--seg-think", choices=["off", "open", "full"], default=None,
                        help="Thinking mode for segmentation (default: open for v2, off for std)")
    parser.add_argument("--reres-mask", choices=["coconut", "sam2", "orig"], default="coconut")
    parser.add_argument("--reres-caption", choices=["after", "before"], default="after")
    parser.add_argument("--keep-unfixable", action="store_true",
                        help="Keep unfixable Re-RES expressions (paper drops them)")
    parser.add_argument("--mrrs-anchor", action="store_true", help="Use anchor-slot MRRS inputs")
    parser.add_argument("--shard", default="0/1", help="Shard spec 'i/n' for multi-GPU inference")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Max samples per split after sharding")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config and sample loading without loading GPU models")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seg_think is None:
        args.seg_think = "open" if args.protocol == "v2" else "off"
    if args.max_new_tokens is None:
        args.max_new_tokens = {"open": 1024, "full": 512, "off": 128}[args.seg_think]

    splits = _resolve_splits(args.task, args.splits)

    if args.dry_run:
        plan: dict[str, Any] = {
            "task": args.task,
            "mode": args.mode,
            "model": args.model,
            "codec": args.codec,
            "protocol": args.protocol,
            "seg_think": args.seg_think,
            "max_new_tokens": args.max_new_tokens,
            "splits": splits,
            "shard": args.shard,
            "out_dir": str(args.out_dir),
        }
        if args.data_dir and args.mode in ("infer", "both"):
            counts: dict[str, int] = {}
            for sp in splits:
                if args.task == "res":
                    ds, split = _split_res_name(sp)
                    s = load_res_samples(args.data_dir, ds, split, image_dir=args.image_dir, protocol=args.protocol)
                elif args.task == "reres":
                    s, _ = load_reres_samples(
                        args.data_dir,
                        sp,
                        image_dir=args.image_dir,
                        caption=args.reres_caption,
                        mask_source=args.reres_mask,
                        drop_unfixable=not args.keep_unfixable,
                        protocol=args.protocol,
                    )
                elif args.task == "gres":
                    s = load_gres_samples(args.data_dir, sp, image_dir=args.image_dir, protocol=args.protocol)
                else:
                    s = load_mrrs_samples(
                        args.data_dir, sp, image_dir=args.image_dir, protocol=args.protocol, anchor=args.mrrs_anchor
                    )
                counts[sp] = len(shard_items(s, args.shard, limit=args.limit))
            plan["sample_counts"] = counts
        print(json.dumps(plan, indent=2))
        return

    if args.mode in ("infer", "both"):
        if not args.model:
            parser.error("--model (or SAMTOK_MODEL) is required for inference")
        if not args.data_dir:
            parser.error("--data-dir is required for inference")
        runner = SamtokEvalRunner(
            args.model,
            args.codec,
            adapter_path=args.adapter,
            sam2_checkpoint=args.sam2_checkpoint,
            device=args.device,
            device_map=args.device_map,
            max_pixels=args.max_pixels,
            seg_think=args.seg_think,
        ).load()
        if args.task == "res":
            _infer_res(args, runner, splits)
        elif args.task == "reres":
            _infer_reres(args, runner, splits)
        elif args.task == "gres":
            _infer_gres(args, runner, splits)
        else:
            _infer_mrrs(args, runner, splits)

    if args.mode in ("score", "both"):
        _score_task(args, splits)


if __name__ == "__main__":
    main()
