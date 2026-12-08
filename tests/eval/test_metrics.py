# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for mask RLE, token parsing, prompts, crops, and RES/GRES/MRRS metrics."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from datalib.mask_tokens import codes_to_text
from modeling.eval.masks import (
    decode_coco_mask,
    extract_mask_codes,
    mask_iou,
    mask_to_rle,
    parse_answer_part,
    rle_to_mask,
    union_masks,
)
from modeling.eval.metrics import aggregate_splits, score_gres, score_mrrs, score_res
from modeling.eval.prompts import (
    build_regc_prompt,
    clean_caption,
    compute_crop_box,
    crop_region,
    format_gres_prompt,
    format_mrrs_turns,
    format_res_prompt,
)


def _rect_mask(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


class MaskAndTokenTests(unittest.TestCase):
    def test_rle_round_trip_and_coco_formats(self):
        m = _rect_mask(32, 48, 4, 20, 10, 30)
        rle = mask_to_rle(m)
        self.assertEqual(rle["size"], [32, 48])
        self.assertIsInstance(rle["counts"], str)
        decoded = rle_to_mask(rle)
        np.testing.assert_array_equal(decoded, m)

        # Empty segmentation -> all zeros
        empty = decode_coco_mask([], 16, 24)
        self.assertEqual(empty.shape, (16, 24))
        self.assertEqual(int(empty.sum()), 0)

        # Polygon segmentation -> non-empty mask
        poly = [[4.0, 4.0, 12.0, 4.0, 12.0, 12.0, 4.0, 12.0]]
        poly_mask = decode_coco_mask(poly, 20, 20)
        self.assertEqual(poly_mask.shape, (20, 20))
        self.assertGreater(int(poly_mask.sum()), 40)

        # Union of two masks
        m2 = _rect_mask(32, 48, 10, 28, 20, 40)
        u = union_masks([m, m2])
        self.assertEqual(int(u.sum()), int(np.logical_or(m, m2).sum()))

    def test_mask_iou_and_edge_cases(self):
        a = _rect_mask(10, 10, 0, 5, 0, 10)  # 50 px
        b = _rect_mask(10, 10, 2, 7, 0, 10)  # 50 px, overlap 30 px, union 70 px
        inter, uni, iou = mask_iou(a, b)
        self.assertEqual((inter, uni), (30, 70))
        self.assertAlmostEqual(iou, 30 / 70)

        zeros = np.zeros((10, 10), dtype=np.uint8)
        self.assertEqual(mask_iou(zeros, zeros), (0, 0, 1.0))
        self.assertEqual(mask_iou(zeros, a), (0, 50, 0.0))

    def test_answer_part_and_mask_code_extraction(self):
        tok0 = codes_to_text([12, 34])
        tok1 = codes_to_text([500, 1024])

        # Unclosed reasoning must never leak candidate masks when think=True
        self.assertEqual(parse_answer_part(f"candidate {tok0}", think=True), "")
        self.assertEqual(parse_answer_part(f"<think>draft {tok0}", think=False), "")
        # Closed reasoning returns only the post-</think> answer
        self.assertEqual(
            parse_answer_part(f"<think>draft {tok0}</think>{tok1}<|im_end|>", think=True),
            tok1,
        )

        # Multi-group vs single-group extraction
        self.assertEqual(extract_mask_codes(f"{tok0}, {tok1}.", single=False), [[12, 34], [500, 1024]])
        self.assertEqual(extract_mask_codes(f"{tok0}, {tok1}.", single=True), [[12, 34]])

        # Malformed truncated span repair fallback
        repaired = extract_mask_codes("<|mt_start|><|mt_0042|><|mt_end|>", single=False)
        self.assertEqual(repaired, [[42, 0]])


class SegmentationMetricTests(unittest.TestCase):
    def test_score_res_giou_ciou_acc50(self):
        # Sample 1: perfect 100 px mask -> IoU = 1.0 (inter=100, union=100)
        gt1 = _rect_mask(20, 20, 0, 10, 0, 10)
        # Sample 2: 200 px GT, 50 px overlap (pred = half of GT, so inter=100? Let's do 50/200 = 0.25)
        gt2 = _rect_mask(20, 20, 0, 20, 0, 10)  # 200 px
        pred2 = _rect_mask(20, 20, 0, 5, 0, 10)  # 50 px inside gt2 -> inter=50, union=200, IoU=0.25
        # Sample 3: empty prediction on 100 px GT -> IoU = 0.0 (inter=0, union=100)
        gt3 = _rect_mask(20, 20, 10, 20, 10, 20)
        pred3 = np.zeros((20, 20), dtype=np.uint8)

        records = [
            {"gt_masks": [mask_to_rle(gt1)], "prediction_masks": [mask_to_rle(gt1)]},
            {"gt_masks": [mask_to_rle(gt2)], "prediction_masks": [mask_to_rle(pred2)]},
            {"gt_masks": [mask_to_rle(gt3)], "prediction_masks": [mask_to_rle(pred3)]},
        ]
        m = score_res(records)
        # gIoU = mean(1.0, 0.25, 0.0) = 41.67
        # cIoU = (100 + 50 + 0) / (100 + 200 + 100) = 150 / 400 = 37.5
        # acc50 = 1/3 = 33.33
        self.assertEqual(m["n"], 3)
        self.assertAlmostEqual(m["gIoU"], 41.67, places=2)
        self.assertAlmostEqual(m["cIoU"], 37.5, places=2)
        self.assertAlmostEqual(m["acc50"], 33.33, places=2)

    def test_score_gres_no_target_and_multi_target(self):
        empty = np.zeros((20, 20), dtype=np.uint8)
        fp_mask = _rect_mask(20, 20, 0, 10, 0, 10)  # 100 px false positive
        gt_pos = _rect_mask(20, 20, 0, 10, 0, 10)  # 100 px target
        pred_pos = _rect_mask(20, 20, 0, 10, 0, 10)  # 100 px exact match

        records = [
            # No-target, correctly empty -> TP (N-acc), IoU = 1.0, union += 0
            {"gt_masks": mask_to_rle(empty), "pred_masks": mask_to_rle(empty)},
            # No-target, false positive 100 px -> FN (N-acc), IoU = 0.0, union += 100
            {"gt_masks": mask_to_rle(empty), "pred_masks": mask_to_rle(fp_mask)},
            # Target-present, exact match 100 px -> TN (T-acc), IoU = 1.0, inter += 100, union += 100
            {"gt_masks": mask_to_rle(gt_pos), "pred_masks": mask_to_rle(pred_pos)},
            # Target-present, missed (empty pred) -> FP (T-acc), IoU = 0.0, union += 100
            {"gt_masks": mask_to_rle(gt_pos), "pred_masks": mask_to_rle(empty)},
        ]
        m = score_gres(records)
        self.assertEqual(m["n"], 4)
        self.assertEqual(m["n_no_target"], 2)
        self.assertEqual(m["n_target"], 2)
        self.assertAlmostEqual(m["N_acc"], 50.0, places=2)
        self.assertAlmostEqual(m["T_acc"], 50.0, places=2)
        # gIoU = mean(1.0, 0.0, 1.0, 0.0) = 50.0
        self.assertAlmostEqual(m["gIoU"], 50.0, places=2)
        # cIoU = 100 / (0 + 100 + 100 + 100) = 33.33 (false positive lowers cIoU!)
        self.assertAlmostEqual(m["cIoU"], 33.33, places=2)

    def test_mrrs_and_equal_split_aggregation(self):
        gt = _rect_mask(16, 16, 2, 10, 2, 10)
        m1 = score_mrrs([{"gt_masks": [mask_to_rle(gt)], "prediction_masks": mask_to_rle(gt)}])
        m2 = score_mrrs([{"gt_masks": [mask_to_rle(gt)], "prediction_masks": None}])
        self.assertEqual(m1["gIoU"], 100.0)
        self.assertEqual(m2["gIoU"], 0.0)
        self.assertEqual(aggregate_splits({"refcoco_r1": m1, "refcoco_r2": m2}, "gIoU"), 50.0)


class PromptAndCropTests(unittest.TestCase):
    def test_segmentation_protocols(self):
        self.assertEqual(format_res_prompt("red cup", "v2"), "Segment one COCO instance: red cup")
        self.assertEqual(format_res_prompt("red cup", "std"), "Please segment red cup in this image.")
        self.assertEqual(
            format_gres_prompt("all dogs", "v2"),
            "Segment all matching COCO instances, or say none: all dogs",
        )
        self.assertEqual(format_gres_prompt("all dogs", "std"), "Please segment: all dogs")

        turns = [
            {"from": "human", "value": "<image>\nSegment the man on the left."},
            {"from": "gpt", "value": "Sure, {MASK0}."},
            {"from": "human", "value": "Now segment the hat he is wearing."},
        ]
        v2_turns = format_mrrs_turns(turns, "v2")
        self.assertTrue(v2_turns[0]["value"].endswith(" Always output a mask."))
        self.assertEqual(v2_turns[1]["value"], "{MASK0}.")
        self.assertEqual(v2_turns[2]["value"], turns[2]["value"])

    def test_regc_crop_and_prompt(self):
        # Small tall object -> aspect ratio capped at 4:1, min side >= 112
        box = compute_crop_box([100, 100, 10, 200], width=600, height=600)
        cw, ch = box[2] - box[0], box[3] - box[1]
        self.assertGreaterEqual(cw, 112)
        self.assertLessEqual(max(cw / ch, ch / cw), 4.05)

        # Oversized image -> crop downscaled so long side <= 1024
        img = Image.new("RGB", (1600, 1600), (128, 128, 128))
        mask = _rect_mask(1600, 1600, 100, 1300, 100, 1300)
        cropped, info = crop_region(img, mask)
        self.assertIsNotNone(cropped)
        crop_img, crop_mask = cropped
        self.assertLessEqual(max(crop_img.size), 1024)
        self.assertEqual(crop_mask.shape, (crop_img.height, crop_img.width))
        self.assertTrue(info["resized"])

        # Prompt construction and caption cleaning
        tok = codes_to_text([1, 2])
        raw_zoom, content_zoom = build_regc_prompt("42", img, tok, crop=crop_img, crop_tokens=tok)
        self.assertEqual(raw_zoom.count("<image>"), 2)
        self.assertEqual(sum(1 for c in content_zoom if c["type"] == "image"), 2)
        self.assertEqual(
            clean_caption(f"<think>note</think>A shiny {tok} red car.<|im_end|>"),
            "A shiny red car.",
        )


if __name__ == "__main__":
    unittest.main()
