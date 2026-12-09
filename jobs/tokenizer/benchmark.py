# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Five-dataset object tokenizer reconstruction benchmark (Paper Tables 1, 11-13).

Evaluates ``RegionTokenizer`` across COCO, LVIS, ADE20K, EntitySeg, and Cityscapes (1,000 masks each;
5,000 total) under all six prompt modes (``p``, ``b``, ``m``, ``pb``, ``pm``, ``bm``), computing Mask IoU,
Boundary-F (tolerance ``max(1, 0.008 * hypot(H, W))``), and symmetric HD95 at native mask resolution.

Prompts are derived directly from each reference binary mask:
  * ``b`` (box): tight bounding box of foreground pixels ``[x_min/W, y_min/H, x_max/W, y_max/H]``;
  * ``p`` (point): foreground centroid ``[x_mean/W, y_mean/H]`` (positive label 1);
  * ``m`` (mask): native reference binary mask.

Decoder 256x256 logits are thresholded at 0 and resized to the reference resolution with nearest-neighbor
interpolation (Appendix C.1). Size buckets (``large`` top 50%, ``medium`` next 25%, ``small`` bottom 25%)
are assigned per dataset by foreground area.

Supports either a unified keyed TFRecord benchmark directory (``masks.tfrecord`` + ``images.tfrecord``)
or a JSONL manifest (``--jsonl`` + ``--image-root``, one ``{"dataset", "image", "rle"}`` object per line):

    python jobs/tokenizer/benchmark.py \
        --codec MSALabPKU/SAMTok-v2-Tokenizer \
        --unified-dir /path/to/unified_benchmark \
        --out-dir out/tokenizer_benchmark
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

logger = logging.getLogger("tokenizer_benchmark")

DATASETS = ("coco", "lvis", "ade20k", "entityseg", "cityscapes")
BUCKETS = ("large", "medium", "small")
DEFAULT_MODES = ("p", "b", "m", "pb", "pm", "bm")
VALID_LETTERS = frozenset("pbm")


def decode_rle(rle: dict) -> np.ndarray:
    """Decode a COCO RLE dict (compressed str/bytes or uncompressed counts list) into an (H, W) bool array."""
    obj = dict(rle)
    if isinstance(obj["counts"], list):
        obj = mask_utils.frPyObjects(obj, *obj["size"])
    elif isinstance(obj["counts"], str):
        obj["counts"] = obj["counts"].encode("ascii")
    return mask_utils.decode(obj).astype(bool)


def extract_prompts(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive tight normalized foreground bbox ``[x1, y1, x2, y2]`` and centroid ``[cx, cy]`` from ``mask``."""
    h, w = mask.shape
    ys, xs = np.where(mask)
    if xs.size == 0:
        return np.zeros(4, dtype=np.float32), np.zeros(2, dtype=np.float32)
    box = np.array([xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h], dtype=np.float32)
    pt = np.array([xs.mean() / w, ys.mean() / h], dtype=np.float32)
    return box, pt


def parse_modes(modes_str: str) -> list[str]:
    modes = [m.strip().lower() for m in modes_str.split(",") if m.strip()]
    if not modes:
        raise ValueError("Provide at least one prompt mode (subset of p, b, m)")
    for m in modes:
        if not set(m) <= VALID_LETTERS:
            raise ValueError(f"Unsupported prompt mode {m!r}; letters must come from p, b, m")
    return modes


# ----------------------------- metrics: SciPy / CPU -----------------------------
def _boundary_np(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion

    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return mask & ~binary_erosion(mask, iterations=1, border_value=0)


def compute_metrics(pred: np.ndarray, gt: np.ndarray, bound_frac: float = 0.008) -> tuple[float, float, float]:
    """Compute ``(iou, boundary_f, hd95)`` for bool ``(H, W)`` arrays using exact SciPy EDT."""
    from scipy.ndimage import distance_transform_edt

    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0, 1.0, 0.0
    iou = float(np.logical_and(pred, gt).sum() / union)
    h, w = gt.shape
    diag = math.hypot(h, w)
    gb, pb = _boundary_np(gt), _boundary_np(pred)
    if not gb.any() or not pb.any():
        return iou, 0.0, float(diag)
    d_pred = distance_transform_edt(~gb)[pb]
    d_gt = distance_transform_edt(~pb)[gb]
    bound = max(1.0, bound_frac * diag)
    prec = float((d_pred <= bound).mean())
    rec = float((d_gt <= bound).mean())
    bf = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    hd95 = float(np.percentile(np.concatenate([d_pred, d_gt]), 95))
    return iou, bf, hd95


# ----------------------------- metrics: PyTorch / GPU or CPU -----------------------------
_CROSS_CACHE: dict[torch.device, torch.Tensor] = {}


def _boundary_torch(mask: torch.Tensor) -> torch.Tensor:
    kernel = _CROSS_CACHE.get(mask.device)
    if kernel is None:
        kernel = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], device=mask.device, dtype=torch.float32)[None, None]
        _CROSS_CACHE[mask.device] = kernel
    cnt = F.conv2d(mask.float()[None, None], kernel, padding=1)[0, 0]
    return mask & ~(cnt >= 4.5)


def _disk_dilate_torch(boundary: torch.Tensor, bound: float) -> torch.Tensor:
    r = int(math.ceil(bound))
    if r < 1:
        return boundary
    ax = torch.arange(-r, r + 1, device=boundary.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    disk = ((xx ** 2 + yy ** 2) <= bound * bound).float()[None, None]
    return (F.conv2d(boundary.float()[None, None], disk, padding=r) > 0.5)[0, 0]


def _min_dists_torch(a: torch.Tensor, b: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    return torch.cat([torch.cdist(a[i : i + chunk], b).min(dim=1).values for i in range(0, a.shape[0], chunk)])


def compute_metrics_torch(pred: torch.Tensor, gt: torch.Tensor, bound_frac: float = 0.008) -> tuple[float, float, float]:
    """Compute ``(iou, boundary_f, hd95)`` for bool ``(H, W)`` tensors (CPU or CUDA)."""
    pred = pred.bool()
    gt = gt.bool()
    union = (pred | gt).sum()
    if union.item() == 0:
        return 1.0, 1.0, 0.0
    iou = float(((pred & gt).sum().float() / union.float()).item())
    h, w = gt.shape
    diag = math.hypot(h, w)
    gb, pb = _boundary_torch(gt), _boundary_torch(pred)
    ngb, npb = int(gb.sum().item()), int(pb.sum().item())
    if ngb == 0 or npb == 0:
        return iou, 0.0, float(diag)
    bound = max(1.0, bound_frac * diag)
    prec = float(((pb & _disk_dilate_torch(gb, bound)).sum().float() / npb).item())
    rec = float(((gb & _disk_dilate_torch(pb, bound)).sum().float() / ngb).item())
    bf = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    d = torch.cat(
        [
            _min_dists_torch(pb.nonzero().float(), gb.nonzero().float()),
            _min_dists_torch(gb.nonzero().float(), pb.nonzero().float()),
        ]
    )
    return iou, bf, float(torch.quantile(d, 0.95).item())


# ----------------------------- bucketing & aggregation -----------------------------
def assign_buckets(items: Sequence[dict]) -> dict[int, tuple[str, str]]:
    """Assign each item index to ``(dataset, bucket)`` per dataset by area descending (50% / 25% / 25%)."""
    datasets_seen = list(dict.fromkeys([*DATASETS, *(it["dataset"] for it in items)]))
    out: dict[int, tuple[str, str]] = {}
    for ds in datasets_seen:
        idxs = sorted(
            [i for i, it in enumerate(items) if it["dataset"] == ds],
            key=lambda i: items[i]["area"],
            reverse=True,
        )
        for rank, i in enumerate(idxs):
            frac = rank / max(len(idxs), 1)
            out[i] = (ds, "large" if frac < 0.5 else "medium" if frac < 0.75 else "small")
    return out


def _aggregate(per_sample: dict[int, tuple[float, float, float]], idxs: Sequence[int]) -> dict[str, Any]:
    if not idxs:
        return {"r_acc": float("nan"), "b_f": float("nan"), "hd95": float("nan"), "n": 0}
    arr = np.array([per_sample[i] for i in idxs], dtype=np.float64)
    return {
        "r_acc": float(arr[:, 0].mean()),
        "b_f": float(arr[:, 1].mean()),
        "hd95": float(arr[:, 2].mean()),
        "n": len(idxs),
    }


def summarize(per_sample: dict[int, tuple[float, float, float]], buckets: dict[int, tuple[str, str]]) -> dict[str, Any]:
    """Aggregate ``{idx: (iou, bf, hd95)}`` into overall, per-dataset, per-size, and per-dataset-bucket tables."""
    datasets_present = [d for d in DATASETS if any(buckets[i][0] == d for i in per_sample)]
    extra = sorted({buckets[i][0] for i in per_sample} - set(DATASETS))
    all_datasets = [*datasets_present, *extra]
    summary: dict[str, Any] = {
        "overall": _aggregate(per_sample, list(per_sample)),
        "per_dataset": {},
        "per_size": {},
        "per_dataset_bucket": {},
    }
    for bk in BUCKETS:
        summary["per_size"][bk] = _aggregate(per_sample, [i for i in per_sample if buckets[i][1] == bk])
    for ds in all_datasets:
        summary["per_dataset"][ds] = _aggregate(per_sample, [i for i in per_sample if buckets[i][0] == ds])
        summary["per_dataset_bucket"][ds] = {
            bk: _aggregate(per_sample, [i for i in per_sample if buckets[i] == (ds, bk)]) for bk in BUCKETS
        }
    return summary


def dump_record(
    idx: int, mode: str, item: dict, bucket: str, pred_bool: np.ndarray, metrics: tuple[float, float, float]
) -> str:
    rle = mask_utils.encode(np.asfortranarray(pred_bool.astype(np.uint8)))
    return json.dumps(
        {
            "idx": idx,
            "mode": mode,
            "image_key": item["image_key"],
            "dataset": item["dataset"],
            "bucket": bucket,
            "pred_rle": {"size": [int(rle["size"][0]), int(rle["size"][1])], "counts": rle["counts"].decode("ascii")},
            "r_acc": metrics[0],
            "b_f": metrics[1],
            "hd95": metrics[2],
        }
    )


# ----------------------------- benchmark loaders -----------------------------
def load_unified_tfrecord(unified_dir: str | Path) -> tuple[list[dict], Callable[[str], Image.Image]]:
    from tfd_utils import TFRecordRandomAccess

    root = Path(unified_dir)
    masks_r = TFRecordRandomAccess(str(root / "masks.tfrecord"))
    images_r = TFRecordRandomAccess(str(root / "images.tfrecord"))
    items = [json.loads(masks_r.get_feature(k, "meta")) for k in sorted(masks_r.get_keys(), key=int)]

    def open_image(image_key: str) -> Image.Image:
        return Image.open(io.BytesIO(images_r.get_feature(image_key, "image"))).convert("RGB")

    return items, open_image


def load_jsonl_benchmark(jsonl_path: str | Path, image_root: str | Path | None) -> tuple[list[dict], Callable[[str], Image.Image]]:
    items: list[dict] = []
    with Path(jsonl_path).open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            image_key = row.get("image_key") or row["image"]
            rle = row["rle"]
            area = row.get("area")
            if area is None:
                area = float(decode_rle(rle).sum())
            items.append({**row, "image_key": image_key, "area": float(area)})

    root = Path(image_root) if image_root is not None else None

    def open_image(image_key: str) -> Image.Image:
        path = Path(image_key)
        if not path.is_absolute() and root is not None:
            path = root / path
        return Image.open(path).convert("RGB")

    return items, open_image


# ----------------------------- evaluation loop -----------------------------
def _codec_pixels(image: Image.Image, device: torch.device | str) -> torch.Tensor:
    try:
        from modeling.tokenizer.helpers import codec_pixels

        return codec_pixels(image, device)
    except ImportError:
        arr = np.asarray(image.convert("RGB").resize((1024, 1024), Image.Resampling.BICUBIC))
        return torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device)


@torch.no_grad()
def evaluate_benchmark(
    codec,
    items: Sequence[dict],
    open_image: Callable[[str], Image.Image],
    modes: Sequence[str],
    *,
    device: torch.device | str = "cuda",
    metric_backend: str = "torch",
    batch_masks: int = 16,
    max_samples: int = 0,
    dump_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run ``codec`` across ``items`` for all prompt ``modes`` and return per-mode summaries."""
    dev = torch.device(device)
    buckets = assign_buckets(items)
    n_eval = min(max_samples, len(items)) if max_samples > 0 else len(items)
    by_image: dict[str, list[int]] = defaultdict(list)
    for idx in range(n_eval):
        by_image[items[idx]["image_key"]].append(idx)

    per_mode: dict[str, dict[int, tuple[float, float, float]]] = {m: {} for m in modes}
    dump_f = dump_path.open("w") if dump_path is not None else None
    done = 0
    try:
        for image_key, idxs in by_image.items():
            image = open_image(image_key)
            pv = _codec_pixels(image, dev)
            gt_masks = [decode_rle(items[i]["rle"]) for i in idxs]
            prompts_all = [extract_prompts(m) for m in gt_masks]

            for start in range(0, len(idxs), batch_masks):
                sub_idxs = idxs[start : start + batch_masks]
                sub_masks = gt_masks[start : start + batch_masks]
                sub_boxes = np.stack([prompts_all[j][0] for j in range(start, start + len(sub_idxs))])
                sub_pts = np.stack([prompts_all[j][1] for j in range(start, start + len(sub_idxs))])[:, None, :]
                h, w = sub_masks[0].shape
                masks_t = torch.from_numpy(np.stack(sub_masks)).bool().to(dev)
                boxes_t = torch.from_numpy(sub_boxes).float().to(dev)
                pts_t = torch.from_numpy(sub_pts).float().to(dev)
                pt_labels_t = torch.ones((len(sub_idxs), 1), dtype=torch.long, device=dev)

                for mode in modes:
                    codes = codec.encode_prompts(
                        pv,
                        masks=masks_t if "m" in mode else None,
                        boxes=boxes_t if "b" in mode else None,
                        points=pts_t if "p" in mode else None,
                        point_labels=pt_labels_t if "p" in mode else None,
                    )
                    # Decode at native 256x256, threshold at 0, then nearest-resize to GT (Appendix C.1).
                    logits = codec.decode(pv, [codes], output_size=(256, 256))[0]
                    preds = F.interpolate((logits > 0).float()[:, None], size=(h, w), mode="nearest")[:, 0].bool()

                    for j, idx in enumerate(sub_idxs):
                        if metric_backend == "torch":
                            mt = compute_metrics_torch(preds[j], masks_t[j])
                        else:
                            mt = compute_metrics(preds[j].cpu().numpy(), sub_masks[j])
                        per_mode[mode][idx] = mt
                        if dump_f is not None:
                            dump_f.write(
                                dump_record(idx, mode, items[idx], buckets[idx][1], preds[j].cpu().numpy(), mt) + "\n"
                            )
                done += len(sub_idxs)
                if done % 500 < batch_masks:
                    logger.info("evaluated %d/%d masks", done, n_eval)
    finally:
        if dump_f is not None:
            dump_f.close()

    return {m: summarize(per_mode[m], buckets) for m in modes}


def format_table(mode_summaries: dict[str, dict[str, Any]]) -> str:
    modes = list(mode_summaries)
    header = "Mode   | " + " | ".join(f"{m:>6s}" for m in modes)
    sep = "-" * len(header)
    iou_row = "IoU %  | " + " | ".join(f"{100.0 * mode_summaries[m]['overall']['r_acc']:6.2f}" for m in modes)
    bf_row = "B-F %  | " + " | ".join(f"{100.0 * mode_summaries[m]['overall']['b_f']:6.2f}" for m in modes)
    return "\n".join([header, sep, iou_row, bf_row])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--codec", default=os.environ.get("SAMTOK_CODEC", "MSALabPKU/SAMTok-v2-Tokenizer"),
                        help="Tokenizer HF repo id or local checkpoint directory")
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH") or None)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--unified-dir", type=Path, help="Directory containing masks.tfrecord and images.tfrecord")
    src.add_argument("--jsonl", type=Path, help="JSONL manifest of {dataset, image, rle} records")
    parser.add_argument("--image-root", type=Path, default=None, help="Root directory for relative image paths in --jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES), help="Comma-separated prompt modes (default: p,b,m,pb,pm,bm)")
    parser.add_argument("--batch-masks", type=int, default=16, help="Max masks per image forward pass")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = evaluate all masks")
    parser.add_argument("--metric-backend", choices=["torch", "scipy"], default="torch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dump-masks", action="store_true", help="Write reconstructed mask RLEs to recon_masks.jsonl")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    modes = parse_modes(args.modes)

    from modeling.tokenizer import RegionTokenizer

    codec = RegionTokenizer.load(args.codec, args.sam2_checkpoint).to(args.device).eval()
    if args.unified_dir is not None:
        items, open_image = load_unified_tfrecord(args.unified_dir)
    else:
        items, open_image = load_jsonl_benchmark(args.jsonl, args.image_root)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump_path = args.out_dir / "recon_masks.jsonl" if args.dump_masks else None
    mode_summaries = evaluate_benchmark(
        codec,
        items,
        open_image,
        modes,
        device=args.device,
        metric_backend=args.metric_backend,
        batch_masks=args.batch_masks,
        max_samples=args.max_samples,
        dump_path=dump_path,
    )
    report = {"codec": args.codec, "modes": mode_summaries}
    (args.out_dir / "metrics_modes.json").write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(mode_summaries))


if __name__ == "__main__":
    main()
