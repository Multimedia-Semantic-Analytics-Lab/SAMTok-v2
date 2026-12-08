# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from datalib.mopd import TEACHERS, allocate, convert_record, image_uri

REPO = Path(__file__).resolve().parents[2]


class DataTest(unittest.TestCase):
    def row(self, domain="res"):
        return {"data_source": domain, "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "<image> Segment one COCO instance: person"},
            {"role": "assistant", "content": "target"}], "images": ["example.png"]}

    def test_routing_and_target_separation(self):
        for domain, teacher in TEACHERS.items():
            original = self.row(domain)
            result = convert_record(original, index=3)
            self.assertEqual(result["teacher_key"], teacher)
            self.assertEqual(result["prompt"][-1]["role"], "user")
            self.assertEqual(result["reward_model"]["ground_truth"], "target")
            self.assertEqual(original["messages"][-1]["role"], "assistant")
            self.assertEqual(result["images"][0]["image"], "samtok-file://example.png")

    def test_absolute_paths_require_explicit_rebase(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "images/a.png")
            with self.assertRaises(ValueError):
                image_uri(path)
            self.assertEqual(image_uri(path, root), "samtok-file://images/a.png")
            with self.assertRaises(ValueError):
                image_uri("../outside.png", root)
            with self.assertRaises(ValueError):
                image_uri("samtok-file:///absolute.png")
            self.assertEqual(image_uri({"path": "coco_example.jpg"}, image_mode="keys"),
                             "samtok-key://coco_example.jpg")

    def test_reject_unknown_domain_and_image_mismatch(self):
        for change in ({"data_source": "unknown"}, {"images": []}):
            with self.assertRaises(ValueError):
                convert_record(self.row() | change, index=0)

    def test_allocation_preserves_total(self):
        self.assertEqual(allocate(100, [15, 20, 15, 15, 20, 15]), [15, 20, 15, 15, 20, 15])
        self.assertEqual(sum(allocate(17, [1, 2, 0, 4, 5, 6])), 17)
        with self.assertRaises(ValueError):
            allocate(10, [0, 0])

    def test_prepare_cli_writes_relocatable_parquet(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            command = [sys.executable, str(REPO / "jobs/mopd/prepare.py"), "--out", str(root / "out")]
            for domain in TEACHERS:
                source = root / f"{domain}.jsonl"
                source.write_text("\n".join(json.dumps(self.row(domain)) for _ in range(3)))
                command += ["--source", f"{domain}={source}"]
            subprocess.run(command, check=True, capture_output=True, text=True)
            df = pd.read_parquet(root / "out/train.parquet")
            self.assertEqual(len(df), 18)
            self.assertEqual(set(df.teacher_key), set(TEACHERS.values()))
            self.assertNotIn(temp, (root / "out/manifest.json").read_text())
            self.assertEqual(list(df.extra_info.apply(lambda x: x["index"])), list(range(18)))


class LauncherTest(unittest.TestCase):
    def run_launch(self, **values):
        env = dict(os.environ, MOPD_MODEL_ROOT="/tmp/models with spaces", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7")
        env.update(values)
        return subprocess.run(["bash", str(REPO / "jobs/mopd/train.sh"), "--dry-run"],
                              cwd="/tmp", env=env, text=True, capture_output=True)

    def test_dry_run_without_model_or_runtime(self):
        result = self.run_launch(MOPD_PYTHON="/missing/python")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("modeling.mopd.main", result.stdout)
        self.assertIn("teacher_models.seg.key=seg", result.stdout)
        self.assertIn("teacher_models.region_caption.key=region_caption", result.stdout)

    def test_invalid_gpu_layout_fails(self):
        result = self.run_launch(TEACHER_TP="2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("four TP-sized", result.stderr)

    def test_two_node_layout(self):
        result = self.run_launch(MOPD_RAY_ADDRESS="ray-head:6379", NNODES="1", NGPUS_PER_NODE="8",
                                 TEACHER_NNODES="1", TEACHER_POOL_GPUS="8", TEACHER_TP="2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("distillation.n_gpus_per_node=8", result.stdout)

    def test_paths_survive_shell_and_hydra_parsing(self):
        from hydra.core.override_parser.overrides_parser import OverridesParser
        path = '/tmp/models with spaces,(version)=1/"student"'
        result = self.run_launch(STUDENT_MODEL=path)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = shlex.split(result.stdout.splitlines()[-1])
        overrides = command[command.index("modeling.mopd.main")+1:]
        parsed = OverridesParser.create().parse_overrides(overrides)
        values = {item.key_or_group: item.value() for item in parsed}
        self.assertEqual(values["actor_rollout_ref.model.path"], path)
