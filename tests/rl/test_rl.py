# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Dr. GRPO reward scoring, codec server parsing/TFRecord IO, slot filling, and launcher."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from datalib.mask_tokens import codes_to_text
from modeling.rl.codec_server import answer_body, parse_multi_masks, parse_single_mask
from modeling.rl.reward import NO_TARGET_ANSWER, answer_text, score_from, think_used
from modeling.rl.slot_dataset import fill_messages, resolve_rows

REPO = Path(__file__).resolve().parents[2]


class RewardTest(unittest.TestCase):
    def test_res_and_mrrs_step_iou_and_format_penalty(self):
        tok = codes_to_text([10, 20])
        # Exact 1 block, IoU >= 0.5 -> 0.5 + 0.5 * 0.8 = 0.9
        r = score_from("res", False, {"iou": 0.8, "n_blocks": 1, "area_pred": 80, "area_gt": 100}, tok)
        self.assertAlmostEqual(r["score"], 0.9)
        self.assertEqual(r["format_ok"], 1.0)
        self.assertEqual(r["is_res"], 1.0)

        # 2 blocks -> -0.2 format penalty
        r2 = score_from("mr", False, {"iou": 0.8, "n_blocks": 2, "area_pred": 80, "area_gt": 100}, tok + tok)
        self.assertAlmostEqual(r2["score"], 0.7)
        self.assertEqual(r2["format_ok"], 0.0)
        self.assertEqual(r2["is_mr"], 1.0)

        # Below 0.5 threshold -> 0.0 + 0.5 * 0.4 = 0.2
        r3 = score_from("res", False, {"iou": 0.4, "n_blocks": 1, "area_pred": 40, "area_gt": 100}, tok)
        self.assertAlmostEqual(r3["score"], 0.2)
        self.assertEqual(r3["hit"], 0.0)

    def test_gres_positive_and_no_target(self):
        tok = codes_to_text([1, 2]) + codes_to_text([3, 4])
        pos = score_from("gres", False, {"iou": 0.65, "n_blocks": 2, "area_pred": 65, "area_gt": 100}, tok)
        self.assertAlmostEqual(pos["score"], 0.65)
        self.assertEqual(pos["is_gres_t"], 1.0)

        nt_ok = score_from(
            "gres", True, {"iou": 1.0, "n_blocks": 0, "pred_empty": True, "area_pred": 0, "area_gt": 0},
            f"<think>checking</think>{NO_TARGET_ANSWER}<|im_end|>",
        )
        self.assertEqual(nt_ok["score"], 1.0)
        self.assertEqual(nt_ok["is_gres_nt"], 1.0)
        self.assertEqual(nt_ok["think_used"], 1.0)

        # Wrong rejection wording or non-empty prediction gets 0.0 (no partial credit)
        nt_bad = score_from(
            "gres", True, {"iou": 1.0, "n_blocks": 0, "pred_empty": True, "area_pred": 0, "area_gt": 0},
            "none",
        )
        self.assertEqual(nt_bad["score"], 0.0)
        self.assertEqual(answer_text(f"<think>x</think> {NO_TARGET_ANSWER}<|im_end|>"), NO_TARGET_ANSWER)
        self.assertEqual(think_used(codes_to_text([1, 2])), 0.0)


class ParsingAndSlotTest(unittest.TestCase):
    def test_mask_parsing_with_thinking_tags(self):
        c1 = codes_to_text([5, 7])
        c2 = codes_to_text([12, 34])
        self.assertEqual(parse_single_mask(f"<think>reason</think>{c1}", think=True), ((5, 7), 1))
        # Unclosed thinking block must fail closed when think=True
        self.assertEqual(parse_single_mask(f"<think>unfinished {c1}", think=True), (None, 0))
        self.assertEqual(answer_body(f"<think>unfinished {c1}", think=True), "")
        self.assertEqual(parse_multi_masks(f"{c1} and {c2}"), (((5, 7), (12, 34)), 2))

    def test_slot_resolution(self):
        msgs = [
            {"role": "user", "content": "<image>\nSegment the person. Always output a mask."},
            {"role": "assistant", "content": "{MASK0}."},
            {"role": "user", "content": "{MASK0} Segment their hat."},
        ]
        tok = codes_to_text([3, 9])
        out = fill_messages(msgs, {"0": tok})
        self.assertEqual(out[1]["content"], f"{tok}.")
        self.assertTrue(out[2]["content"].startswith(tok))

        prompts = [msgs, [{"role": "user", "content": "<image>\nSegment one COCO instance: dog"}]]
        extra_infos = [{"mask_slots": json.dumps({"0": {"size": [4, 4], "counts": "fake"}})}, {"mask_slots": ""}]
        images = [[{"image": "samtok-key://coco_1"}], [{"image": "samtok-key://coco_2"}]]
        filled, n = resolve_rows(prompts, extra_infos, images, lambda items: [[tok] for _ in items])
        self.assertEqual(n, 1)
        self.assertIsNone(filled[1])
        self.assertEqual(filled[0][1]["content"], f"{tok}.")


class PrepareAndLauncherTest(unittest.TestCase):
    def test_prepare_data_cli_and_tfd_codec_service(self):
        try:
            import pandas as pd
            from pycocotools import mask as mask_utils
        except ImportError:
            self.skipTest("pandas or pycocotools not installed")

        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[4:20, 4:20] = 1
        rle = mask_utils.encode(np.asfortranarray(mask))
        rle["counts"] = rle["counts"].decode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res_p = root / "res.jsonl"
            gpos_p = root / "gpos.jsonl"
            gnt_p = root / "gnt.jsonl"
            mrrs_p = root / "mrrs.jsonl"
            res_p.write_text("\n".join(
                json.dumps({"uid": f"r{i}", "image": f"coco_{i}", "H": 32, "W": 32, "phrase": "cat", "rle": rle})
                for i in range(4)
            ) + "\n")
            gpos_p.write_text("\n".join(
                json.dumps({"uid": f"gp{i}", "image": f"coco_{i}", "H": 32, "W": 32, "phrase": "cats", "rle": rle})
                for i in range(4)
            ) + "\n")
            gnt_p.write_text("\n".join(
                json.dumps({"uid": f"gn{i}", "image": f"coco_{i}", "H": 32, "W": 32, "phrase": "ufo", "rle": None})
                for i in range(4)
            ) + "\n")
            mrrs_p.write_text("\n".join(
                json.dumps({
                    "uid": f"m{i}", "image": f"coco_{i}", "H": 32, "W": 32, "rle": rle,
                    "prompt": [
                        {"role": "user", "content": "<image>\nFirst? Always output a mask."},
                        {"role": "assistant", "content": "{MASK0}."},
                        {"role": "user", "content": "Second?"},
                    ],
                    "mask_slots": {"0": rle},
                })
                for i in range(4)
            ) + "\n")

            out_dir = root / "out"
            cmd = [
                sys.executable, str(REPO / "jobs/rl/prepare_data.py"),
                "--res", str(res_p), "--gres-target", str(gpos_p),
                "--gres-notarget", str(gnt_p), "--mrrs", str(mrrs_p),
                "--steps", "2", "--batch", "4", "--mix", "1,1,1,1",
                "--image-mode", "keys", "--no-default-exclusions", "--out", str(out_dir),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            df = pd.read_parquet(out_dir / "train.parquet")
            self.assertEqual(len(df), 8)
            self.assertEqual(sum(1 for r in df["extra_info"] if r["no_target"]), 2)
            self.assertTrue(all(imgs[0]["image"].startswith("samtok-key://") for imgs in df["images"]))
            rows = [json.loads(line) for line in (out_dir / "rows.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 8)

            # Verify CodecService reads samtok-key:// through tfd-utils when installed
            try:
                import torch
                from tfd_utils.pb2 import BytesList, Example, Feature, Features
                from tfd_utils.writer.tf_writer import TFRecordWriter
            except ImportError:
                return

            from modeling.rl.codec_server import CodecService

            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (80, 90, 100)).save(buf, format="JPEG")
            shard = root / "imgs_000.tfrecord"
            with TFRecordWriter(str(shard)) as w:
                for i in range(4):
                    ex = Example(features=Features(feature={
                        "key": Feature(bytes_list=BytesList(value=[f"coco_{i}".encode()])),
                        "jpg": Feature(bytes_list=BytesList(value=[buf.getvalue()])),
                    })).SerializeToString()
                    w.write(ex)

            class _FakeCfg:
                codebook_size = 2048
                codebook_depth = 2

            class _FakeTok:
                config = _FakeCfg()

                def to(self, device):
                    return self

                def eval(self):
                    return self

                def decode(self, pv, codes):
                    n = codes[0].shape[0]
                    logits = torch.full((n, 32, 32), -5.0)
                    logits[:, 4:20, 4:20] = 5.0
                    return [logits]

                def encode(self, pv, masks):
                    return torch.tensor([[11, 22]] * masks[0].shape[0], dtype=torch.long)

            with patch("modeling.tokenizer.RegionTokenizer.load", return_value=_FakeTok()):
                svc = CodecService(
                    str(out_dir / "rows.jsonl"),
                    "dummy-codec",
                    image_tfrecord_globs=[str(root / "imgs_*.tfrecord")],
                    device="cpu",
                )
                tok = codes_to_text([11, 22])
                res = svc.score_batch([(rows[0]["uid"], tok if rows[0]["rle"] else NO_TARGET_ANSWER)])
                self.assertAlmostEqual(res[0]["iou"], 1.0)
                encoded = svc.encode([{"image": "samtok-key://coco_0", "rles": [rle]}])
                self.assertEqual(encoded, [[tok]])

    def test_grpo_res_launcher_dry_run(self):
        env = dict(
            os.environ,
            MODEL_PATH="/tmp/example-model",
            DATA_DIR="/tmp/example-rl-data",
            CKPTS_DIR="/tmp/example-rl-ckpts",
            CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        )
        result = subprocess.run(
            ["bash", str(REPO / "jobs/rl/grpo_res.sh"), "--dry-run"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertIn("modeling.rl.main", result.stdout)
        self.assertIn("algorithm.norm_adv_by_std_in_grpo=False", result.stdout)
        self.assertIn("trainer.total_training_steps=96", result.stdout)
        self.assertIn("modeling/rl/reward.py", result.stdout)
