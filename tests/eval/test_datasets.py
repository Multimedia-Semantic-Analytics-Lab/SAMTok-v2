# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for benchmark dataset loaders (incl. synthetic tfd-utils Re-RES TFRecord) and CLI dry-runs."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from modeling.eval.datasets import (
    load_dgc_references,
    load_dlc_samples,
    load_gres_samples,
    load_mrrs_samples,
    load_res_samples,
    load_reres_samples,
)
from modeling.eval.masks import mask_to_rle

REPO = Path(__file__).resolve().parents[2]

try:
    from tfd_utils.pb2 import BytesList, Example, Feature, Features
    from tfd_utils.writer.tf_writer import TFRecordWriter

    HAS_TFD_UTILS = True
except ImportError:
    HAS_TFD_UTILS = False


def _make_tfd_example(fields: dict[str, bytes]) -> bytes:
    return Example(
        features=Features(
            feature={k: Feature(bytes_list=BytesList(value=[v])) for k, v in fields.items()}
        )
    ).SerializeToString()


def _jpeg_bytes(w: int = 32, h: int = 24, color: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG")
    return buf.getvalue()


def _rect_rle(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> dict:
    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    return mask_to_rle(m)


class SyntheticDatasetAndCliTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TFD_UTILS, "tfd-utils not installed")
    def test_reres_tfd_utils_tfrecord_loading_and_filtering(self):
        rle_coco = _rect_rle(24, 32, 4, 20, 6, 26)
        rle_sam2 = _rect_rle(24, 32, 2, 18, 4, 24)
        ann = {
            "image_id": 1001,
            "expressions": [
                {
                    "uid": "e1",
                    "caption_before": "old wording",
                    "caption_after": "repaired wording",
                    "caption_fixable": "rewritten",
                    "mask_coconut": {"rle": rle_coco},
                    "mask_sam2": {"rle": rle_sam2},
                },
                {
                    "uid": "e2_unfixable",
                    "caption_before": "bad expr",
                    "caption_after": "bad expr",
                    "caption_fixable": "unfixable",
                    "mask_coconut": {"rle": rle_coco},
                    "mask_sam2": {"rle": rle_sam2},
                },
                {
                    "uid": "e3_no_coconut",
                    "caption_before": "dog on grass",
                    "caption_after": "dog on grass",
                    "caption_fixable": "unchanged",
                    "mask_coconut": None,
                    "mask_sam2": {"rle": rle_sam2},
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "refcoco_val.tfrecord"
            with TFRecordWriter(str(shard)) as writer:
                writer.write(
                    _make_tfd_example(
                        {
                            "key": b"coco_000000001001",
                            "image": _jpeg_bytes(32, 24),
                            "json": json.dumps(ann).encode("utf-8"),
                        }
                    )
                )

            # Paper Re-RES default: caption_after + mask_coconut + drop_unfixable -> keeps only e1
            samples, store = load_reres_samples(tmp, "refcoco", mask_source="coconut", protocol="v2")
            self.assertEqual([s["id"] for s in samples], ["e1"])
            self.assertEqual(samples[0]["phrase"], "repaired wording")
            self.assertEqual(samples[0]["question"], "Segment one COCO instance: repaired wording")
            img = store.get(samples[0]["key"])
            self.assertEqual(img.size, (32, 24))

            # SAM2 mask source keeps e1 and e3_no_coconut
            samples_sam2, _ = load_reres_samples(tmp, "refcoco", mask_source="sam2", protocol="std")
            self.assertEqual([s["id"] for s in samples_sam2], ["e1", "e3_no_coconut"])

    def test_reres_tfrecord_branch_with_mock_reader(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        rle_coco = _rect_rle(24, 32, 4, 20, 6, 26)
        ann = {
            "image_id": 2002,
            "expressions": [
                {
                    "uid": "m1",
                    "caption_before": "old",
                    "caption_after": "repaired chair",
                    "caption_fixable": "rewritten",
                    "mask_coconut": {"rle": rle_coco},
                    "mask_sam2": {"rle": rle_coco},
                },
                {
                    "uid": "m2",
                    "caption_before": "bad",
                    "caption_after": "bad",
                    "caption_fixable": "unfixable",
                    "mask_coconut": {"rle": rle_coco},
                },
            ],
        }
        fake_rec = SimpleNamespace(
            features=SimpleNamespace(
                feature={
                    "image": SimpleNamespace(bytes_list=SimpleNamespace(value=[_jpeg_bytes(32, 24)])),
                    "json": SimpleNamespace(
                        bytes_list=SimpleNamespace(value=[json.dumps(ann).encode("utf-8")])
                    ),
                }
            )
        )

        class _FakeReader:
            index = {"coco_000000002002": {"file": "refcoco_val.tfrecord", "offset": 0}}

            def get_record(self, key: str):
                return fake_rec if key == "coco_000000002002" else None

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "refcoco_val.tfrecord").write_bytes(b"")
            with patch.dict("sys.modules", {"datalib.tfrecords": SimpleNamespace(open_tfrecords=lambda *a, **k: _FakeReader())}):
                samples, store = load_reres_samples(tmp, "refcoco", mask_source="coconut", protocol="v2")
                self.assertEqual([s["id"] for s in samples], ["m1"])
                self.assertEqual(samples[0]["question"], "Segment one COCO instance: repaired chair")
                self.assertEqual(store.get(samples[0]["key"]).size, (32, 24))

    def test_reres_jsonl_res_gres_mrrs_dgc_dlc_and_cli_dry_runs(self):
        rle = _rect_rle(24, 32, 4, 20, 4, 20)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            img_dir.mkdir()
            img_path = img_dir / "img0.jpg"
            img_path.write_bytes(_jpeg_bytes(32, 24))

            # 1) Official RES JSONL
            (root / "refcoco_val.json").write_text(
                json.dumps({"id": 1, "image": "img0.jpg", "objects": [{"label": "the cup", "rle": rle}]}) + "\n",
                encoding="utf-8",
            )
            res_samples = load_res_samples(root, "refcoco", "val", image_dir=img_dir)
            self.assertEqual(len(res_samples), 1)
            self.assertEqual(res_samples[0]["question"], "Segment one COCO instance: the cup")

            # 2) Re-RES JSONL (local portable fallback)
            reres_dir = root / "reres"
            reres_dir.mkdir()
            (reres_dir / "refcoco_val.jsonl").write_text(
                json.dumps(
                    {
                        "uid": "r1",
                        "image": "img0.jpg",
                        "caption_after": "blue mug",
                        "caption_fixable": "unchanged",
                        "mask_coconut": {"rle": rle},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            reres_samples, store = load_reres_samples(reres_dir, "refcoco", image_dir=img_dir)
            self.assertEqual(len(reres_samples), 1)
            self.assertEqual(store.get(reres_samples[0]["key"]).size, (32, 24))

            # 3) GRES JSON
            (root / "grefcoco_val.json").write_text(
                json.dumps([{"id": "g0", "image": "img0.jpg", "phrase": "two cups", "segmentation": rle}]),
                encoding="utf-8",
            )
            gres_samples = load_gres_samples(root, "val", image_dir=img_dir)
            self.assertEqual(len(gres_samples), 1)

            # 4) MRRS JSON
            (root / "mr_refcoco_rounds_slots.json").write_text(
                json.dumps(
                    {
                        "1": [
                            {
                                "case_id": 7,
                                "image": "img0.jpg",
                                "turns": [
                                    {"from": "human", "value": "<image>\nFind the mug."},
                                    {"from": "gpt", "value": "Sure, {MASK0}."},
                                    {"from": "human", "value": "Now find its handle."},
                                ],
                                "masks": {"0": [rle]},
                                "target_masks": [rle],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            mrrs_samples = load_mrrs_samples(root, "refcoco_r1", image_dir=img_dir, protocol="v2")
            self.assertEqual(len(mrrs_samples), 1)
            self.assertEqual(mrrs_samples[0]["id"], "r1_7")

            # 5) DGC-Bench aligned JSONL + offline score CLI
            dgc_dir = root / "dgc"
            (dgc_dir / "sa1b").mkdir(parents=True)
            (dgc_dir / "sa1b" / "aligned.jsonl").write_text(
                json.dumps(
                    {
                        "image_id": "img0",
                        "ours": {
                            "caption": "A cup.",
                            "objects": [{"segmentation": rle, "category": "cup"}],
                            "associations": [{"phrase": "a cup", "obj_ids": [0]}],
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            refs, load_img = load_dgc_references(dgc_dir, "sa1b", image_dir=img_dir)
            self.assertIn("img0", refs)
            self.assertEqual(load_img("img0").size, (32, 24))

            # Write synthetic DGC prediction and run eval_dgc.py --mode score
            dgc_out = root / "dgc_out"
            (dgc_out / "sa1b").mkdir(parents=True)
            (dgc_out / "sa1b" / "preds.shard0.jsonl").write_text(
                json.dumps(
                    {
                        "image_id": "img0",
                        "caption": "A cup.",
                        "groundings": [{"phrase": "a cup", "masks": [rle]}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            res_dgc_cli = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "jobs/eval/eval_dgc.py"),
                    "--mode",
                    "score",
                    "--subset",
                    "sa1b",
                    "--data-dir",
                    str(dgc_dir),
                    "--out-dir",
                    str(dgc_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("mean_grounded_recall", res_dgc_cli.stdout)
            dgc_summary = json.loads((dgc_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(dgc_summary["mean_grounded_recall"], 100.0)

            # 6) DLC-Bench annotations + dry-run CLI
            dlc_dir = root / "dlc"
            (dlc_dir / "images").mkdir(parents=True)
            (dlc_dir / "images" / "img0.jpg").write_bytes(_jpeg_bytes(32, 24))
            (dlc_dir / "annotations.json").write_text(
                json.dumps(
                    {
                        "images": [{"id": 1, "file_name": "img0.jpg"}],
                        "annotations": [{"id": 10, "image_id": 1, "segmentation": rle}],
                    }
                ),
                encoding="utf-8",
            )
            (dlc_dir / "class_names.json").write_text(json.dumps({"10": "cup"}), encoding="utf-8")
            self.assertEqual(len(load_dlc_samples(dlc_dir)), 1)

            # Dry-run checks on all three CLI scripts
            for cmd in (
                [
                    sys.executable,
                    str(REPO / "jobs/eval/eval_seg.py"),
                    "--task",
                    "res",
                    "--splits",
                    "refcoco_val",
                    "--data-dir",
                    str(root),
                    "--image-dir",
                    str(img_dir),
                    "--out-dir",
                    str(root / "out_seg"),
                    "--dry-run",
                ],
                [
                    sys.executable,
                    str(REPO / "jobs/eval/eval_dgc.py"),
                    "--subset",
                    "sa1b",
                    "--data-dir",
                    str(dgc_dir),
                    "--out-dir",
                    str(dgc_out),
                    "--dry-run",
                ],
                [
                    sys.executable,
                    str(REPO / "jobs/eval/eval_regc.py"),
                    "--data-dir",
                    str(dlc_dir),
                    "--out-dir",
                    str(root / "out_regc"),
                    "--dry-run",
                ],
            ):
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
                self.assertTrue(json.loads(proc.stdout))

            # Score mode check on eval_seg.py (GRES)
            gres_out = root / "out_gres"
            (gres_out / "gres_val").mkdir(parents=True)
            (gres_out / "gres_val" / "preds.shard0.jsonl").write_text(
                json.dumps({"id": "g0", "gt_masks": rle, "pred_masks": rle}) + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    sys.executable,
                    str(REPO / "jobs/eval/eval_seg.py"),
                    "--task",
                    "gres",
                    "--mode",
                    "score",
                    "--splits",
                    "val",
                    "--out-dir",
                    str(gres_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            gres_summary = json.loads((gres_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(gres_summary["mean_gIoU"], 100.0)
            self.assertEqual(gres_summary["mean_T_acc"], 100.0)


if __name__ == "__main__":
    unittest.main()
