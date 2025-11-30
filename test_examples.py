"""Check the complete JSON printed by each example, including nested arrays."""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent


class Examples(unittest.TestCase):
    def compare(self, expected, actual, path):
        self.assertIs(type(actual), type(expected), path)
        if isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys(), path)
            for key in expected:
                self.compare(expected[key], actual[key], f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(expected), len(actual), path)
            for i, (left, right) in enumerate(zip(expected, actual)):
                self.compare(left, right, f"{path}[{i}]")
        elif isinstance(expected, float):
            self.assertTrue(math.isfinite(actual), path)
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-10),
                            f"{path}: expected {expected}, got {actual}")
        else:
            self.assertEqual(expected, actual, path)

    def test_saved_outputs(self):
        for module in ("calibration", "boundary", "features", "stripes"):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-B", f"{module}.py"], cwd=ROOT,
                    text=True, capture_output=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                expected = json.loads((ROOT / "examples" / f"{module}.json").read_text())
                self.compare(expected, json.loads(result.stdout), module)
