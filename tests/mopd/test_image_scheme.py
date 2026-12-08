# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""The first image lookup must not deadlock during plugin registration."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]


class ImageSchemeTest(unittest.TestCase):
    def test_lazy_registration_reenters_lock(self):
        script = '''
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location('scheme_under_test', sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
sys.path.insert(0, sys.argv[2])
os.environ['VERL_IMAGE_SCHEME_MODULES'] = 'example_image_plugin'
assert module.resolve_image_source({'image': 'example://1'})['image'] == 'decoded'
'''
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "example_image_plugin.py").write_text(
                "from scheme_under_test import register_image_scheme\n"
                "register_image_scheme('example', lambda uri: 'decoded')\n")
            path = REPO / "third_parts/verl/verl/utils/dataset/image_scheme.py"
            if not path.is_file():
                self.skipTest("Initialize and patch verl before running the image scheme regression")
            subprocess.run([sys.executable, "-c", script, str(path), temp], check=True,
                           capture_output=True, text=True, timeout=10)
