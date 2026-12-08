# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for DGC-Bench grouped parsing, deduplication, matching, and DLC-Bench QA scoring."""

from __future__ import annotations

import unittest

import numpy as np

from datalib.mask_tokens import codes_to_text
from modeling.eval.masks import mask_to_rle, parse_grouped_dgc
from modeling.eval.metrics import (
    deduplicate_dgc_references,
    lexical_compatible,
    score_dgc,
    score_dgc_image,
    score_dlc,
)


def _box_mask(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return m


class _FakeJudge:
    """Deterministic in-memory judge for unit testing without network calls."""

    model = "fake-judge"

    def __init__(self, synonyms=None, coverage_indices=None, correctness=0.75, dlc_answers=None):
        self._synonyms = synonyms or set()
        self._coverage = set(coverage_indices or ())
        self._correctness = correctness
        self._dlc_answers = dlc_answers or {}
        self.saved = False

    def is_synonym(self, a: str, b: str) -> bool:
        return (a.lower().strip(), b.lower().strip()) in self._synonyms or (
            b.lower().strip(),
            a.lower().strip(),
        ) in self._synonyms

    def judge_coverage(self, caption: str, ref_phrases):
        return set(self._coverage)

    def judge_correctness(self, pred_caption: str, ref_caption: str, object_categories):
        return self._correctness

    def judge_dlc_choice(self, caption: str, question: str, choices, *, cache_key=None):
        idx = self._dlc_answers.get(cache_key, 0)
        return float(choices[idx][1]) if idx is not None else None

    def save_cache(self):
        self.saved = True


class DgcParsingAndScoringTests(unittest.TestCase):
    def test_grouped_phrase_and_mask_parsing(self):
        t0 = codes_to_text([10, 20])
        t1 = codes_to_text([30, 40])
        t2 = codes_to_text([50, 60])
        raw = (
            f"<think>\n\n</think>\n\n"
            f"A photo of <p>two dogs</p>{t0}{t1} sitting near <p>a red ball</p>{t2} "
            f"and <p>grass</p> in the park.<|im_end|>"
        )
        caption, groundings = parse_grouped_dgc(raw)
        self.assertEqual(caption, "A photo of two dogs sitting near a red ball and grass in the park.")
        self.assertEqual(len(groundings), 3)
        self.assertEqual(groundings[0], {"phrase": "two dogs", "codes": [[10, 20], [30, 40]]})
        self.assertEqual(groundings[1], {"phrase": "a red ball", "codes": [[50, 60]]})
        self.assertEqual(groundings[2], {"phrase": "grass", "codes": []})

    def test_lexical_compatibility_and_deduplication(self):
        self.assertTrue(lexical_compatible("the brown dogs", "dog"))
        self.assertTrue(lexical_compatible("red sports car", "car"))
        self.assertFalse(lexical_compatible("car", "truck"))

        m0 = _box_mask(40, 40, 0, 20, 0, 20).astype(bool)
        m1 = _box_mask(40, 40, 20, 40, 20, 40).astype(bool)
        assocs = [
            {"phrase": "the woman", "obj_ids": [0]},
            {"phrase": "a lady", "obj_ids": [0]},
            {"phrase": "a bicycle", "obj_ids": [1]},
        ]
        dedup, raw_phrases = deduplicate_dgc_references(assocs, [m0, m1])
        self.assertEqual(len(raw_phrases), 3)
        self.assertEqual(len(dedup), 2)
        self.assertEqual(dedup[0]["phrases"], ["the woman", "a lady"])
        self.assertEqual(dedup[1]["phrases"], ["a bicycle"])

    def test_dgc_matching_repeat_suppression_and_pool_precision(self):
        m_cat = _box_mask(64, 64, 0, 32, 0, 32)
        m_ball = _box_mask(64, 64, 32, 64, 32, 64)
        m_tree = _box_mask(64, 64, 0, 32, 32, 64)  # in pool, not in reference associations

        ref = {
            "image_id": "img_1",
            "ours": {
                "caption": "A cat next to a ball.",
                "objects": [
                    {"segmentation": mask_to_rle(m_cat), "category": "cat"},
                    {"segmentation": mask_to_rle(m_ball), "category": "ball"},
                    {"segmentation": mask_to_rle(m_tree), "category": "tree"},
                ],
                "associations": [
                    {"phrase": "a cat", "obj_ids": [0]},
                    {"phrase": "the kitten", "obj_ids": [0]},  # deduplicates with obj 0
                    {"phrase": "a ball", "obj_ids": [1]},
                ],
            },
        }
        # Predictions:
        # 1) "cat" matching m_cat -> matches ref item 0 (IoU=1.0)
        # 2) duplicate "cat" with identical m_cat -> blocked by 0.9 repeat-mask suppression,
        #    Wait: pool check still validates true pool objects or unmatched duplicate?
        #    Let's test a distinct hallucination "airplane" on m_ball and a valid pool object "tree" on m_tree!
        pred = {
            "image_id": "img_1",
            "caption": "A cat near a tree and an airplane.",
            "groundings": [
                {"phrase": "a cat", "masks": [mask_to_rle(m_cat)]},
                {"phrase": "the cat", "masks": [mask_to_rle(m_cat)]},  # repeat mask (IoU=1.0 >= 0.9)
                {"phrase": "a tall tree", "masks": [mask_to_rle(m_tree)]},  # valid via pool!
                {"phrase": "an airplane", "masks": [mask_to_rle(m_ball)]},  # wrong phrase -> invalid
            ],
        }

        res = score_dgc_image(pred, ref, judge=None)
        self.assertIsNotNone(res)
        # 2 deduped ref items (obj 0 and obj 1); only obj 0 matched -> GR = 0.5
        self.assertEqual(res["n_gt"], 2)
        self.assertEqual(res["n_pred"], 4)
        self.assertAlmostEqual(res["grounded_recall"], 0.5)
        self.assertAlmostEqual(res["mIoU"], 1.0)
        # Precision: pred0 matched + pred1 overlaps pool cat + pred2 overlaps pool tree, pred3 invalid -> 3/4
        self.assertAlmostEqual(res["precision"], 0.75)

        # Now verify repeat-mask suppression prevents matching a second ref item with identical mask
        ref_two = {
            "image_id": "img_2",
            "ours": {
                "caption": "Two overlapping labels.",
                "objects": [
                    {"segmentation": mask_to_rle(m_cat), "category": "cat"},
                    {"segmentation": mask_to_rle(m_cat), "category": "animal"},
                ],
                "associations": [
                    {"phrase": "a cat", "obj_ids": [0]},
                    {"phrase": "a cat", "obj_ids": [1]},
                ],
            },
        }
        pred_dup = {
            "image_id": "img_2",
            "caption": "A cat and a cat.",
            "groundings": [
                {"phrase": "a cat", "masks": [mask_to_rle(m_cat)]},
                {"phrase": "a cat", "masks": [mask_to_rle(m_cat)]},
            ],
        }
        res_dup = score_dgc_image(pred_dup, ref_two, repeat_iou_thr=0.9)
        # Second identical prediction cannot match a second ref item -> GR = 0.5 instead of 1.0
        self.assertAlmostEqual(res_dup["grounded_recall"], 0.5)

    def test_dgc_with_mock_judge(self):
        m0 = _box_mask(64, 64, 0, 32, 0, 32)
        ref = {
            "image_id": "img_j",
            "ours": {
                "caption": "A skyscraper in the city.",
                "objects": [{"segmentation": mask_to_rle(m0), "category": "skyscraper"}],
                "associations": [{"phrase": "a skyscraper", "obj_ids": [0]}],
            },
        }
        pred = {
            "image_id": "img_j",
            "caption": "A tall building.",
            "groundings": [{"phrase": "a tall building", "masks": [mask_to_rle(m0)]}],
        }
        # Offline lexical rejects skyscraper/building -> GR = 0
        summary_lex, _ = score_dgc({"img_j": pred}, {"img_j": ref}, judge=None)
        self.assertEqual(summary_lex["grounded_recall"], 0.0)

        # Judge accepts hypernym pair -> GR = 100, Cov = 100, Corr = 75
        judge = _FakeJudge(
            synonyms={("a tall building", "a skyscraper")},
            coverage_indices={0},
            correctness=0.75,
        )
        summary_j, _ = score_dgc({"img_j": pred}, {"img_j": ref}, judge=judge, max_workers=1)
        self.assertEqual(summary_j["grounded_recall"], 100.0)
        self.assertEqual(summary_j["precision"], 100.0)
        self.assertEqual(summary_j["coverage"], 100.0)
        self.assertEqual(summary_j["correctness"], 75.0)
        self.assertTrue(judge.saved)

    def test_dlc_bench_weighted_qa_scoring(self):
        qa = {
            "101": [
                {"type": "positive", "question": "Color?", "choices": [["Red", 1.0], ["Not mentioned", 0.0]]},
                {"type": "positive", "question": "Material?", "choices": [["Wood", 1.0], ["Not mentioned", 0.5]]},
                {"type": "negative", "question": "Wings?", "choices": [["No wings mentioned", 1.0], ["Mentions wings", 0.0]]},
            ]
        }
        judge = _FakeJudge(dlc_answers={"101:0": 0, "101:1": 1, "101:2": 0})
        metrics = score_dlc({"101": "A red table."}, qa, judge, max_workers=1)
        # Pos = mean(1.0, 0.5) * 100 = 75.0; Neg = 100.0; Avg = 87.5
        self.assertEqual(metrics["Pos"], 75.0)
        self.assertEqual(metrics["Neg"], 100.0)
        self.assertEqual(metrics["Avg"], 87.5)
        self.assertEqual(metrics["n_obj"], 1)
        self.assertTrue(judge.saved)


if __name__ == "__main__":
    unittest.main()
