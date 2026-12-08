# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU benchmark scorers matching Appendix C of the SAMTok-v2 paper.

Covers:
  - RES / Re-RES (gIoU, cIoU, acc50)
  - GRES (gIoU, cIoU, N-acc, T-acc)
  - MRRS (gIoU, cIoU, acc50; 15-split equal mean)
  - DGC-Bench (reference deduplication, greedy matching with IoU>=0.5 and 0.9 repeat-mask
    suppression, grounded recall, precision via full object pool, mIoU, language recall,
    and optional LLM-judged coverage and correctness)
  - REGC / DLC-Bench (positive/negative weighted question accuracy via LLM judge)
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from modeling.eval.masks import mask_iou, rle_to_mask, union_masks

# Stopwords for DGC-Bench lexical phrase compatibility (Appendix C.4).
_DGC_STOPWORDS = frozenset(
    "a an the of with and in on at to for is are was this that there be by from as "
    "it its his her their they two three several few some many group pair".split()
)


def _decode_record_mask(value: Any, fallback_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Decode a prediction/GT mask field (single RLE dict, list of RLE dicts, or None)."""
    if value is None:
        if fallback_shape is None:
            raise ValueError("Cannot materialize empty mask without fallback_shape")
        return np.zeros(fallback_shape, dtype=np.uint8)
    if isinstance(value, dict):
        return rle_to_mask(value)
    if isinstance(value, list):
        if not value:
            if fallback_shape is None:
                raise ValueError("Cannot materialize empty RLE list without fallback_shape")
            return np.zeros(fallback_shape, dtype=np.uint8)
        return union_masks([rle_to_mask(r) for r in value], shape=fallback_shape)
    raise TypeError(f"Unsupported mask record type: {type(value).__name__}")


def aggregate_splits(split_metrics: Mapping[str, Mapping[str, Any]], key: str = "gIoU") -> float:
    """Equal-weighted mean of metric ``key`` across splits (Appendix C.2)."""
    vals = [float(m[key]) for m in split_metrics.values() if key in m and m[key] is not None]
    return round(float(np.mean(vals)), 2) if vals else 0.0


# --------------------------------------------------------------------------- RES / Re-RES / MRRS


def score_res(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score single-target referring segmentation (RES / Re-RES): gIoU, cIoU, acc50 (0-100 scale)."""
    cum_inter = 0
    cum_union = 0
    per_iou: list[float] = []
    for rec in records:
        gt = _decode_record_mask(rec["gt_masks"])
        pred_raw = rec.get("prediction_masks", rec.get("pred_masks"))
        pred = _decode_record_mask(pred_raw, fallback_shape=gt.shape)
        inter, uni, iou = mask_iou(pred, gt)
        cum_inter += inter
        cum_union += uni
        per_iou.append(iou)
    if not per_iou:
        return {"gIoU": 0.0, "cIoU": 0.0, "acc50": 0.0, "n": 0}
    arr = np.asarray(per_iou, dtype=np.float64)
    return {
        "gIoU": round(float(arr.mean()) * 100.0, 2),
        "cIoU": round(100.0 * cum_inter / (cum_union + 1e-10), 2),
        "acc50": round(float((arr >= 0.5).mean()) * 100.0, 2),
        "n": len(records),
    }


def score_mrrs(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score one MRRS (dataset, round) split: gIoU, cIoU, acc50 (0-100 scale)."""
    return score_res(records)


# --------------------------------------------------------------------------- GRES


def score_gres(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score GRES (multi-target and no-target): gIoU, cIoU, N-acc, T-acc (Appendix C.2).

    Rules (matching ReLA / GRES):
      - No-target GT (area == 0): empty prediction -> IoU = 1.0, counts as TP for N-acc;
        non-empty prediction -> IoU = 0.0, counts as FN for N-acc, and its area is added to
        cumulative union (lowering cIoU).
      - Target-present GT (area > 0): non-empty prediction -> counts as TN for T-acc;
        empty prediction -> counts as FP for T-acc (IoU = 0.0, GT area added to union).
    """
    cum_inter = 0
    cum_union = 0
    per_iou: list[float] = []
    tp_no_target = 0  # empty GT, empty pred
    fn_no_target = 0  # empty GT, non-empty pred
    tn_target = 0  # non-empty GT, non-empty pred
    fp_target = 0  # non-empty GT, empty pred

    for rec in records:
        gt = _decode_record_mask(rec["gt_masks"]).astype(bool)
        pred_raw = rec.get("pred_masks", rec.get("prediction_masks"))
        pred = _decode_record_mask(pred_raw, fallback_shape=gt.shape).astype(bool)
        gt_area = int(gt.sum())
        pred_area = int(pred.sum())

        if gt_area == 0:
            if pred_area == 0:
                tp_no_target += 1
                per_iou.append(1.0)
            else:
                fn_no_target += 1
                per_iou.append(0.0)
                cum_union += pred_area
        else:
            if pred_area == 0:
                fp_target += 1
            else:
                tn_target += 1
            inter = int(np.logical_and(pred, gt).sum())
            uni = int(np.logical_or(pred, gt).sum())
            cum_inter += inter
            cum_union += uni
            per_iou.append(inter / uni if uni > 0 else 0.0)

    n_no_target = tp_no_target + fn_no_target
    n_target = tn_target + fp_target
    n_acc = (100.0 * tp_no_target / n_no_target) if n_no_target > 0 else 0.0
    t_acc = (100.0 * tn_target / n_target) if n_target > 0 else 0.0
    giou = (100.0 * float(np.mean(per_iou))) if per_iou else 0.0
    ciou = (100.0 * cum_inter / cum_union) if cum_union > 0 else 0.0
    return {
        "gIoU": round(giou, 2),
        "cIoU": round(ciou, 2),
        "N_acc": round(n_acc, 2),
        "T_acc": round(t_acc, 2),
        "n": len(records),
        "n_no_target": n_no_target,
        "n_target": n_target,
    }


# --------------------------------------------------------------------------- DGC-Bench


def _normalize_phrase_tokens(phrase: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9 ]", " ", phrase.lower())
    out: list[str] = []
    for tok in cleaned.split():
        if tok in _DGC_STOPWORDS or len(tok) < 2:
            continue
        if len(tok) > 3 and tok.endswith("s"):
            tok = tok[:-1]
        out.append(tok)
    return out


def lexical_compatible(phrase_a: str, phrase_b: str) -> bool:
    """Fast lexical phrase-compatibility check (Appendix C.4)."""
    ta = _normalize_phrase_tokens(phrase_a)
    tb = _normalize_phrase_tokens(phrase_b)
    if not ta or not tb:
        return False
    sa, sb = set(ta), set(tb)
    return ta[-1] == tb[-1] or sa <= sb or sb <= sa


def _phrases_compatible(
    phrase_a: str,
    phrase_b: str,
    synonym_fn: Callable[[str, str], bool] | None = None,
) -> bool:
    if lexical_compatible(phrase_a, phrase_b):
        return True
    if synonym_fn is not None:
        return bool(synonym_fn(phrase_a, phrase_b))
    return False


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    if arr.shape == (height, width):
        return arr
    resized = Image.fromarray(arr.astype(np.uint8) * 255).resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(resized) > 0


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    uni = int(np.logical_or(a, b).sum())
    return (inter / uni) if uni > 0 else 0.0


def deduplicate_dgc_references(
    associations: Sequence[Mapping[str, Any]],
    pool_masks: Sequence[np.ndarray],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collapse reference associations sharing identical object-ID sets (Appendix C.4).

    Returns ``(dedup_items, raw_phrases)`` where each item in ``dedup_items`` has
    ``{"obj_ids": frozenset[int], "phrases": list[str], "mask": np.ndarray}`` and ``raw_phrases``
    preserves the pre-deduplication phrases for Coverage scoring.
    """
    n_pool = len(pool_masks)
    raw_phrases: list[str] = []
    by_key: dict[frozenset[int], dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []

    for assoc in associations:
        valid_ids = [int(i) for i in assoc.get("obj_ids", []) if 0 <= int(i) < n_pool]
        if not valid_ids:
            continue
        merged = union_masks([pool_masks[i] for i in valid_ids]).astype(bool)
        if not merged.any():
            continue
        phrase = str(assoc.get("phrase", "")).strip()
        raw_phrases.append(phrase)
        key = frozenset(valid_ids)
        if key in by_key:
            if phrase and phrase not in by_key[key]["phrases"]:
                by_key[key]["phrases"].append(phrase)
        else:
            item = {"obj_ids": key, "phrases": [phrase], "mask": merged}
            by_key[key] = item
            ordered.append(item)
    return ordered, raw_phrases


def _extract_gt_block(gt_record: Mapping[str, Any]) -> Mapping[str, Any]:
    return gt_record["ours"] if "ours" in gt_record and isinstance(gt_record["ours"], Mapping) else gt_record


def score_dgc_image(
    prediction: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    judge: Any | None = None,
    iou_thr: float = 0.5,
    repeat_iou_thr: float = 0.9,
    canvas: int = 384,
    deduplicate_refs: bool = True,
) -> dict[str, Any] | None:
    """Score one DGC-Bench image against its dense reference annotations (Appendix C.4)."""
    ref = _extract_gt_block(reference)
    objects = ref.get("objects") or []
    if not objects:
        return None

    first_mask = rle_to_mask(objects[0]["segmentation"])
    h0, w0 = first_mask.shape[:2]
    scale = canvas / float(max(h0, w0))
    h = max(1, int(h0 * scale))
    w = max(1, int(w0 * scale))

    pool_masks = [_resize_mask(rle_to_mask(o["segmentation"]), h, w) for o in objects]
    pool_cats = [str(o.get("category", "")) for o in objects]

    if deduplicate_refs:
        gt_items, raw_phrases = deduplicate_dgc_references(ref.get("associations") or [], pool_masks)
    else:
        gt_items = []
        raw_phrases = []
        for assoc in ref.get("associations") or []:
            valid_ids = [int(i) for i in assoc.get("obj_ids", []) if 0 <= int(i) < len(pool_masks)]
            if not valid_ids:
                continue
            merged = union_masks([pool_masks[i] for i in valid_ids]).astype(bool)
            if not merged.any():
                continue
            phrase = str(assoc.get("phrase", "")).strip()
            raw_phrases.append(phrase)
            gt_items.append({"obj_ids": frozenset(valid_ids), "phrases": [phrase], "mask": merged})

    preds: list[tuple[str, np.ndarray]] = []
    for g in prediction.get("groundings") or []:
        decoded: list[np.ndarray] = []
        for rle in g.get("masks") or []:
            try:
                decoded.append(_resize_mask(rle_to_mask(rle), h, w))
            except Exception:
                continue
        if not decoded:
            continue
        merged_pred = union_masks(decoded, shape=(h, w)).astype(bool)
        if merged_pred.any():
            preds.append((str(g.get("phrase", "")).strip(), merged_pred))

    n_gt = len(gt_items)
    n_pred = len(preds)
    synonym_fn = judge.is_synonym if judge is not None else None

    def item_compatible(pred_phrase: str, ref_phrases: Sequence[str]) -> bool:
        if any(lexical_compatible(pred_phrase, rp) for rp in ref_phrases):
            return True
        if synonym_fn is not None:
            return any(bool(synonym_fn(pred_phrase, rp)) for rp in ref_phrases)
        return False

    # Greedy one-to-one matching in generated order with repeated-mask suppression (IoU >= 0.9).
    used_gt: set[int] = set()
    matched_pred_masks: list[np.ndarray] = []
    assigned: list[tuple[float, int, int]] = []

    for pi, (p_phrase, p_mask) in enumerate(preds):
        if repeat_iou_thr is not None and any(
            _binary_iou(p_mask, prev) >= repeat_iou_thr for prev in matched_pred_masks
        ):
            continue
        cands = sorted(
            (
                (_binary_iou(p_mask, gt_items[gi]["mask"]), gi)
                for gi in range(n_gt)
                if gi not in used_gt
            ),
            key=lambda x: x[0],
            reverse=True,
        )
        for ov, gi in cands:
            if ov < iou_thr:
                break
            if item_compatible(p_phrase, gt_items[gi]["phrases"]):
                assigned.append((ov, pi, gi))
                used_gt.add(gi)
                matched_pred_masks.append(p_mask)
                break

    grounded_recall = (len(assigned) / n_gt) if n_gt > 0 else 0.0
    miou = float(np.mean([ov for ov, _, _ in assigned])) if assigned else 0.0

    # Precision validated via matched groundings + full annotated object pool.
    matched_pred_indices = {pi for _, pi, _ in assigned}
    validated = len(matched_pred_indices)
    for pi, (p_phrase, p_mask) in enumerate(preds):
        if pi in matched_pred_indices:
            continue
        for pool_mask, pool_cat in zip(pool_masks, pool_cats):
            if _binary_iou(p_mask, pool_mask) >= iou_thr and _phrases_compatible(
                p_phrase, pool_cat, synonym_fn
            ):
                validated += 1
                break
    precision = (validated / n_pred) if n_pred > 0 else 0.0

    # Phrase-level language recall (purely over phrases, independent of mask IoU).
    pred_phrases = [p for p, _ in preds]
    lang_hits = sum(
        1
        for item in gt_items
        if any(item_compatible(pp, item["phrases"]) for pp in pred_phrases)
    )
    language_recall = (lang_hits / n_gt) if n_gt > 0 else 0.0

    result: dict[str, Any] = {
        "image_id": str(reference.get("image_id", prediction.get("image_id", ""))),
        "grounded_recall": grounded_recall,
        "precision": precision,
        "mIoU": miou,
        "language_recall": language_recall,
        "n_gt": n_gt,
        "n_pred": n_pred,
    }
    if judge is not None:
        pred_caption = str(prediction.get("caption", ""))
        cov_idx = judge.judge_coverage(pred_caption, raw_phrases) if raw_phrases else set()
        result["coverage"] = (len(cov_idx) / len(raw_phrases)) if raw_phrases else 0.0
        result["correctness"] = judge.judge_correctness(
            pred_caption, str(ref.get("caption", "")), pool_cats
        )
    return result


def score_dgc(
    predictions: Mapping[str, Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Any]],
    *,
    judge: Any | None = None,
    iou_thr: float = 0.5,
    repeat_iou_thr: float = 0.9,
    canvas: int = 384,
    deduplicate_refs: bool = True,
    max_workers: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score a DGC-Bench subset (SA-1B or COCO). Returns ``(summary_metrics, per_image_records)``."""
    image_ids = [iid for iid in references if iid in predictions]

    def _run(iid: str) -> dict[str, Any] | None:
        return score_dgc_image(
            predictions[iid],
            references[iid],
            judge=judge,
            iou_thr=iou_thr,
            repeat_iou_thr=repeat_iou_thr,
            canvas=canvas,
            deduplicate_refs=deduplicate_refs,
        )

    per_image: list[dict[str, Any]] = []
    workers = max(1, int(max_workers)) if judge is not None else 1
    if workers > 1 and len(image_ids) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_run, image_ids):
                if item is not None:
                    per_image.append(item)
    else:
        for iid in image_ids:
            item = _run(iid)
            if item is not None:
                per_image.append(item)

    if judge is not None and hasattr(judge, "save_cache"):
        judge.save_cache()

    def _mean_pct(key: str) -> float | None:
        vals = [r[key] for r in per_image if key in r and r[key] is not None]
        return round(float(np.mean(vals)) * 100.0, 2) if vals else None

    summary: dict[str, Any] = {
        "n": len(per_image),
        "grounded_recall": _mean_pct("grounded_recall") or 0.0,
        "precision": _mean_pct("precision") or 0.0,
        "mIoU": _mean_pct("mIoU") or 0.0,
        "language_recall": _mean_pct("language_recall") or 0.0,
        "avg_n_gt": round(float(np.mean([r["n_gt"] for r in per_image])), 2) if per_image else 0.0,
        "avg_n_pred": round(float(np.mean([r["n_pred"] for r in per_image])), 2) if per_image else 0.0,
        "judge": getattr(judge, "model", None) if judge is not None else None,
    }
    if judge is not None:
        summary["coverage"] = _mean_pct("coverage")
        summary["correctness"] = _mean_pct("correctness")
    return summary, per_image


# --------------------------------------------------------------------------- REGC / DLC-Bench


def score_dlc(
    predictions: Mapping[str, str],
    qa: Mapping[str, Sequence[Mapping[str, Any]]],
    judge: Any,
    *,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Score DLC-Bench region captions using weighted positive/negative QA (Appendix C.3)."""
    jobs: list[tuple[str, str, str, str, Sequence[Sequence[Any]]]] = []
    for oid, questions in qa.items():
        if str(oid) not in predictions:
            continue
        cap = predictions[str(oid)]
        for qi, q in enumerate(questions):
            jobs.append((f"{oid}:{qi}", str(q["type"]), cap, str(q["question"]), q["choices"]))

    def _eval_one(job: tuple[str, str, str, str, Sequence[Sequence[Any]]]) -> tuple[str, float | None]:
        key, qtype, cap, question, choices = job
        weight = judge.judge_dlc_choice(cap, question, choices, cache_key=key)
        return qtype, weight

    pos: list[float] = []
    neg: list[float] = []
    workers = max(1, int(max_workers))
    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_eval_one, jobs))
    else:
        results = [_eval_one(j) for j in jobs]

    if hasattr(judge, "save_cache"):
        judge.save_cache()

    for qtype, weight in results:
        if weight is None:
            continue
        if qtype == "positive":
            pos.append(float(weight))
        else:
            neg.append(float(weight))

    pos_pct = (100.0 * sum(pos) / len(pos)) if pos else 0.0
    neg_pct = (100.0 * sum(neg) / len(neg)) if neg else 0.0
    avg_pct = (pos_pct + neg_pct) / 2.0
    return {
        "Pos": round(pos_pct, 1),
        "Neg": round(neg_pct, 1),
        "Avg": round(avg_pct, 1),
        "n_obj": sum(1 for oid in qa if str(oid) in predictions),
        "n_pos_q": len(pos),
        "n_neg_q": len(neg),
        "judge": getattr(judge, "model", None),
    }
