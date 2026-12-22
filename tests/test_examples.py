"""The tracked prompt sample must match a fresh generation (standard library only).

Guards the README generation command and examples/smoke/qa.jsonl against drift.
Run: python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README_ARGS = ["--cases", "5", "--worlds", "2", "--types", "2",
               "--functional-seed", "42", "--semantic-seed", "1337", "--emit-cfg-files"]


class ExamplesTest(unittest.TestCase):
    def test_smoke_example_matches_fresh_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data" / "generated" / "smoke"   # does not exist yet: no --overwrite needed
            subprocess.run([sys.executable, str(ROOT / "scd_benchgen.py"), "generate", "--out-dir", str(out),
                            *README_ARGS], check=True, capture_output=True, text=True)
            self.assertEqual((out / "qa.jsonl").read_bytes(), (ROOT / "examples/smoke/qa.jsonl").read_bytes())

    def test_readme_uses_these_arguments(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("--cases 5 --worlds 2 --types 2", readme)
        self.assertIn("--functional-seed 42 --semantic-seed 1337", readme)


if __name__ == "__main__":
    unittest.main()
