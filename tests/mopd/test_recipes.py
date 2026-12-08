# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Verify MOPD size recipes preserve their per-size memory and compilation controls."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from hydra.core.override_parser.overrides_parser import OverridesParser

REPO = Path(__file__).resolve().parents[2]


class RecipeTest(unittest.TestCase):
    def test_08b_uses_original_data_and_actor_settings(self):
        env = dict(
            os.environ,
            MOPD_DATA_ROOT="/tmp/example-data",
            SAMTOK_MOPD_CKPTS_DIR="/tmp/example-checkpoints",
            CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        )
        with tempfile.NamedTemporaryFile(suffix=".env") as private:
            env["MOPD_ENV_FILE"] = private.name
            result = subprocess.run(
                ["bash", str(REPO / "jobs/mopd/train_08b.sh"), "--dry-run"],
                env=env, capture_output=True, text=True, check=True,
            )
        args = shlex.split(result.stdout.splitlines()[-1])
        overrides = args[args.index("modeling.mopd.main") + 1:]
        values = {item.key_or_group: item.value() for item in OverridesParser.create().parse_overrides(overrides)}
        self.assertEqual(values["data.train_files"], "/tmp/example-data/mopd_100k/train.parquet")
        self.assertTrue(values["actor_rollout_ref.actor.use_torch_compile"])
        self.assertEqual(values["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"], 16384)
        self.assertFalse(values["actor_rollout_ref.actor.fsdp_config.optimizer_offload"])
        self.assertFalse(values["actor_rollout_ref.rollout.free_cache_engine"])
        self.assertEqual(values["trainer.default_local_dir"], "/tmp/example-checkpoints")

    def test_larger_model_recipes_preserve_memory_controls(self):
        for size, budget, compile_enabled, offload, free_cache in (
            ("2b", 16384, True, False, False),
            ("9b", 8192, False, True, True),
        ):
            with self.subTest(size=size), tempfile.NamedTemporaryFile(suffix=".env") as private:
                env = dict(os.environ, MOPD_ENV_FILE=private.name, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7")
                result = subprocess.run(
                    ["bash", str(REPO / f"jobs/mopd/train_{size}.sh"), "--dry-run"],
                    env=env, capture_output=True, text=True, check=True,
                )
                args = shlex.split(result.stdout.splitlines()[-1])
                parsed = OverridesParser.create().parse_overrides(args[args.index("modeling.mopd.main") + 1:])
                values = {item.key_or_group: item.value() for item in parsed}
                self.assertEqual(values["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"], budget)
                self.assertEqual(values["actor_rollout_ref.actor.use_torch_compile"], compile_enabled)
                self.assertEqual(values["actor_rollout_ref.actor.fsdp_config.optimizer_offload"], offload)
                self.assertEqual(values["actor_rollout_ref.rollout.free_cache_engine"], free_cache)
