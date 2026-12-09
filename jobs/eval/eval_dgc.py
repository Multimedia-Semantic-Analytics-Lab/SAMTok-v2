# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate SAMTok-v2 on DGC-Bench (SA-1B 300 + COCO 300, Appendix C.4).

Examples:
  # Inference + offline lexical/mask scoring (no API key required)
  python jobs/eval/eval_dgc.py --model MSALabPKU/SAMTok-v2-4B \\
      --data-dir MSALabPKU/DGC-Bench --out-dir "$OUT_DIR/dgc"

  # Full paper scoring with an OpenAI-compatible LLM judge (synonymy + coverage + correctness)
  OPENAI_API_KEY=... OPENAI_BASE_URL=... \\
  python jobs/eval/eval_dgc.py --mode score --data-dir MSALabPKU/DGC-Bench \\
      --out-dir "$OUT_DIR/dgc" --use-judge --judge-model mistral-medium-latest
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_parts/sam2"))

from modeling.eval.datasets import (  # noqa: E402
    DGC_SUBSETS,
    load_dgc_references,
    load_jsonl_records,
    open_shard_writer,
    shard_items,
    write_json,
)
from modeling.eval.judge import OpenAICompatibleJudge  # noqa: E402
from modeling.eval.masks import masks_to_rles, parse_grouped_dgc  # noqa: E402
from modeling.eval.metrics import aggregate_splits, score_dgc  # noqa: E402
from modeling.eval.prompts import DGC_PROMPT  # noqa: E402
from modeling.eval.runner import DEFAULT_CODEC_ID, DEFAULT_MAX_PIXELS, SamtokEvalRunner  # noqa: E402


def _resolve_subsets(subset_arg: str) -> list[str]:
    if subset_arg == "all":
        return list(DGC_SUBSETS)
    return [s.strip() for s in subset_arg.split(",") if s.strip()]


def _infer_subset(args: argparse.Namespace, runner: SamtokEvalRunner, subset: str) -> None:
    refs, load_image = load_dgc_references(
        args.data_dir,
        subset,
        image_dir=args.image_dir,
        image_tfrecord=args.image_tfrecord,
    )
    image_ids = shard_items(list(refs.keys()), args.shard, limit=args.limit)
    out_dir = Path(args.out_dir) / subset
    fh, done, _ = open_shard_writer(out_dir, args.shard, id_field="image_id")
    todo = [iid for iid in image_ids if iid not in done]
    prompt = args.prompt or DGC_PROMPT
    print(f"[dgc/{subset}] shard={args.shard} total={len(image_ids)} todo={len(todo)}", flush=True)
    with fh:
        for start in range(0, len(todo), args.batch):
            chunk_ids = todo[start : start + args.batch]
            images = [load_image(iid) for iid in chunk_ids]
            texts = runner.generate_single_turn(
                images, [prompt] * len(chunk_ids), max_new_tokens=args.max_new_tokens, is_seg=False
            )
            for iid, im, raw_text in zip(chunk_ids, images, texts):
                caption, parsed_groups = parse_grouped_dgc(
                    raw_text,
                    codebook_size=runner.codebook_size,
                    codebook_depth=runner.codebook_depth,
                )
                flat_codes: list[list[int]] = []
                spans: list[tuple[str, int, int]] = []
                for item in parsed_groups:
                    base = len(flat_codes)
                    flat_codes.extend(item["codes"])
                    spans.append((item["phrase"], base, len(flat_codes)))
                rles = masks_to_rles(runner.decode_codes(im, flat_codes)) if flat_codes else []
                groundings = [
                    {"phrase": phrase, "masks": rles[lo:hi]}
                    for phrase, lo, hi in spans
                ]
                rec = {
                    "image_id": iid,
                    "caption": caption,
                    "groundings": groundings,
                    "raw_text": raw_text,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def _score_subsets(args: argparse.Namespace, subsets: list[str]) -> dict[str, Any]:
    judge = None
    if not args.use_judge:
        print(
            "[dgc score] lexical phrase matching only: grounded recall and precision are lower bounds of the "
            "paper protocol, which adds an LLM synonym judge (--use-judge --judge-model ...)",
            flush=True,
        )
    else:
        if not args.judge_model:
            raise ValueError("--judge-model (or EVAL_JUDGE_MODEL) is required with --use-judge")
        cache_path = args.judge_cache or (Path(args.out_dir) / "dgc_judge_cache.json")
        judge = OpenAICompatibleJudge(
            args.judge_model,
            cache_path=cache_path,
        )

    per_subset: dict[str, dict[str, Any]] = {}
    for subset in subsets:
        sub_dir = Path(args.out_dir) / subset
        if not sub_dir.is_dir():
            continue
        preds_list = load_jsonl_records(sub_dir, id_field="image_id")
        if not preds_list:
            continue
        preds = {str(r["image_id"]): r for r in preds_list}
        refs, _ = load_dgc_references(
            args.data_dir,
            subset,
            image_dir=args.image_dir,
            image_tfrecord=args.image_tfrecord,
        )
        if args.limit > 0:
            limited_ids = list(refs.keys())[: args.limit]
            refs = {k: refs[k] for k in limited_ids}
        summary, per_img = score_dgc(
            preds,
            refs,
            judge=judge,
            iou_thr=args.iou_thr,
            repeat_iou_thr=args.repeat_iou_thr,
            canvas=args.canvas,
            deduplicate_refs=not args.no_dedup,
            max_workers=args.judge_workers,
        )
        write_json(sub_dir / "dgc_perimg.json", per_img)
        write_json(sub_dir / "metrics.json", summary)
        per_subset[subset] = summary
        print(f"[dgc/{subset}] {json.dumps(summary)}", flush=True)

    overall: dict[str, Any] = {
        "benchmark": "dgc-bench",
        "subsets": per_subset,
        "mean_grounded_recall": aggregate_splits(per_subset, "grounded_recall"),
        "mean_precision": aggregate_splits(per_subset, "precision"),
        "mean_mIoU": aggregate_splits(per_subset, "mIoU"),
        "mean_language_recall": aggregate_splits(per_subset, "language_recall"),
    }
    if judge is not None:
        overall["mean_coverage"] = aggregate_splits(per_subset, "coverage")
        overall["mean_correctness"] = aggregate_splits(per_subset, "correctness")
        overall["judge_stats"] = judge.stats
    write_json(Path(args.out_dir) / "summary.json", overall)
    print(f"[dgc summary] {json.dumps(overall, indent=2)}", flush=True)
    return overall


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["infer", "score", "both"], default="both")
    parser.add_argument("--subset", default="all", help="sa1b, coco, or all")
    parser.add_argument("--model", default=os.environ.get("SAMTOK_MODEL"),
                        help="Hugging Face repo ID (e.g. MSALabPKU/SAMTok-v2-4B) or local checkpoint dir")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--codec", default=os.environ.get("SAMTOK_CODEC", DEFAULT_CODEC_ID))
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH") or None)
    parser.add_argument("--data-dir", required=True,
                        help="Local DGC-Bench dir/JSONL/parquet or HF repo ID (e.g. MSALabPKU/DGC-Bench)")
    parser.add_argument("--image-dir", default=None, help="Optional directory containing <image_id>.jpg")
    parser.add_argument("--image-tfrecord", default=None, help="Optional keyed image TFRecord glob")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--prompt", default=None, help="Override DGC generation prompt")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--device-map", default=None)
    # Scoring options
    parser.add_argument("--iou-thr", type=float, default=0.5)
    parser.add_argument("--repeat-iou-thr", type=float, default=0.9)
    parser.add_argument("--canvas", type=int, default=384)
    parser.add_argument("--no-dedup", action="store_true",
                        help="Disable reference object-ID deduplication (paper enables deduplication)")
    parser.add_argument("--use-judge", action="store_true",
                        help="Enable OpenAI-compatible LLM judge for synonymy, coverage, and correctness")
    parser.add_argument("--judge-model", default=os.environ.get("EVAL_JUDGE_MODEL"),
                        help="OpenAI-compatible judge model name (uses OPENAI_API_KEY / OPENAI_BASE_URL)")
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--judge-cache", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config and sample counts without loading GPU models or calling APIs")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    subsets = _resolve_subsets(args.subset)

    if args.dry_run:
        counts: dict[str, int] = {}
        for subset in subsets:
            refs, _ = load_dgc_references(
                args.data_dir, subset, image_dir=args.image_dir, image_tfrecord=args.image_tfrecord
            )
            counts[subset] = len(shard_items(list(refs.keys()), args.shard, limit=args.limit))
        print(
            json.dumps(
                {
                    "benchmark": "dgc-bench",
                    "mode": args.mode,
                    "model": args.model,
                    "codec": args.codec,
                    "subsets": subsets,
                    "sample_counts": counts,
                    "use_judge": args.use_judge,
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
        for subset in subsets:
            _infer_subset(args, runner, subset)

    if args.mode in ("score", "both"):
        _score_subsets(args, subsets)


if __name__ == "__main__":
    main()
