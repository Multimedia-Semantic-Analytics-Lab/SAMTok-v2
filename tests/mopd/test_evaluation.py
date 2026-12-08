# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from modeling.mopd.evaluation import answer_part, dgc_score, encode_mask, segmentation_score, grounded_phrases

REPO = Path(__file__).resolve().parents[2]


class EvaluationTest(unittest.TestCase):
    def test_reasoning_masks_are_never_decoded(self):
        text = "<|mt_start|><|mt_0000|><|mt_2048|><|mt_end|>"
        self.assertEqual(answer_part(text, open_think=True), "")
        self.assertEqual(answer_part(text + "</think>none", open_think=True), "none")

    def test_mask_overlap_and_empty_targets(self):
        mask = encode_mask(np.array([[1, 0], [0, 0]], dtype=bool))
        reference = {"image_size": [2, 2], "masks": [mask]}
        self.assertEqual(segmentation_score({"masks": [mask]}, reference)["iou"], 1)
        self.assertEqual(segmentation_score({"masks": []}, reference)["iou"], 0)
        self.assertEqual(segmentation_score({"masks": []}, {"image_size": [2, 2], "masks": []})["iou"], 1)
        with self.assertRaises(ValueError):
            segmentation_score({"masks": [mask]}, {"image_size": [3, 3], "masks": []})

    def test_dgc_groundings_and_duplicate_predictions(self):
        token = "<|mt_start|><|mt_0000|><|mt_2048|><|mt_end|>"
        mask = encode_mask(np.ones((2, 2), dtype=bool))
        actual = grounded_phrases(f"<p>a cat</p>{token}", [[0, 0]], [mask])
        self.assertEqual(actual[0]["masks"], [mask])
        score = dgc_score({"groundings": actual * 2}, {"image_size": [2, 2], "groundings": actual})
        self.assertEqual(score["grounded_recall_lex"], 1)
        self.assertEqual(score["grounded_precision_lex"], .5)

    def test_incomplete_predictions_fail_instead_of_inflating_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pred = {"id": "a", "data_source": "vqa", "answer": "cat"}
            ref = {"id": "b", "data_source": "vqa", "answers": ["cat"]}
            (root / "pred.jsonl").write_text(json.dumps(pred))
            (root / "ref.jsonl").write_text(json.dumps(ref))
            cmd = [sys.executable, str(REPO / "jobs/mopd/evaluate.py"), "--predictions", str(root / "pred.jsonl"),
                   "--references", str(root / "ref.jsonl"), "--output", str(root / "metrics.json")]
            result = subprocess.run(cmd, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("IDs differ", result.stderr)
            ref["id"] = "a"
            (root / "ref.jsonl").write_text(json.dumps(ref))
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads((root / "metrics.json").read_text())["metrics"]["vqa"]["normalized_exact_match"], 1)
