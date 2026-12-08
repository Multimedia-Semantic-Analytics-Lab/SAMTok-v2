# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Prevent silent fresh starts when checkpoint trackers are stale."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from modeling.mopd.resume import resolve


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def save(self, step):
        path = self.root / f"global_step_{step}"
        actor = path / "actor"
        (actor / "huggingface").mkdir(parents=True)
        (actor / "fsdp_config.json").write_text(json.dumps({"world_size": 4}))
        (actor / "huggingface/config.json").write_text("{}")
        (path / "data.pt").write_bytes(b"fixture")
        for rank in range(4):
            for component in ("model", "optim", "extra_state"):
                (actor / f"{component}_world_size_4_rank_{rank}.pt").write_bytes(b"fixture")
        return path

    def select(self, mode="auto", explicit=None):
        with contextlib.redirect_stderr(io.StringIO()):
            return resolve(self.root, mode, explicit, 4)

    def test_new_experiment_starts_fresh(self):
        self.assertEqual(self.select(), ("auto", None))

    def test_missing_step400_falls_back_to300(self):
        self.save(100)
        path = self.save(300)
        (self.root / "latest_checkpointed_iteration.txt").write_text("400")
        self.assertEqual(self.select(), ("resume_path", path))

    def test_valid_tracker_wins_over_untracked_newer_save(self):
        path = self.save(200)
        self.save(300)
        (self.root / "latest_checkpointed_iteration.txt").write_text("200")
        self.assertEqual(self.select(), ("resume_path", path))

    def test_missing_tracker_scans_and_skips_partial_checkpoint(self):
        path = self.save(100)
        incomplete = self.save(300)
        (incomplete / "actor/optim_world_size_4_rank_2.pt").unlink()
        self.assertEqual(self.select(), ("resume_path", path))

    def test_no_complete_checkpoint_refuses_silent_fresh_start(self):
        path = self.save(100)
        (path / "data.pt").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "refusing to start from scratch"):
            self.select()
        self.assertEqual(self.select("disable"), ("disable", None))

    def test_broken_tracker_without_checkpoints_stops(self):
        (self.root / "latest_checkpointed_iteration.txt").write_text("400")
        with self.assertRaisesRegex(ValueError, "refusing"):
            self.select()

    def test_explicit_resume_validates_state_and_experiment(self):
        path = self.save(100)
        self.assertEqual(self.select("resume_path", str(path)), ("resume_path", path))
        with self.assertRaisesRegex(ValueError, "selected experiment"):
            self.select("resume_path", str(self.root.parent / "global_step_100"))
        (path / "actor/fsdp_config.json").write_text('{"world_size": 8}')
        with self.assertRaisesRegex(ValueError, "world_size"):
            self.select("resume_path", str(path))

    def test_corrupt_tracker_falls_back_to_complete_save(self):
        path = self.save(300)
        (self.root / "latest_checkpointed_iteration.txt").write_text("broken")
        self.assertEqual(self.select(), ("resume_path", path))


if __name__ == "__main__":
    unittest.main()
