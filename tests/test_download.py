"""Model-free tests of the download step (mocked; nothing is downloaded).

Needs huggingface_hub (inference environment); skipped otherwise.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scd_bench.models import DOWNLOAD_PATTERNS, MODELS, download  # noqa: E402

try:
    import huggingface_hub
except ImportError:  # pragma: no cover
    huggingface_hub = None


@unittest.skipIf(huggingface_hub is None, "huggingface_hub not installed")
class DownloadTest(unittest.TestCase):
    def test_uses_pinned_revision_and_patterns(self):
        for spec in MODELS.values():
            fake = Path("/cache/models--x/snapshots") / spec.revision
            with mock.patch.object(huggingface_hub, "snapshot_download", return_value=str(fake)) as sd:
                self.assertEqual(download(spec), fake)
            sd.assert_called_once_with(spec.repo_id, revision=spec.revision, allow_patterns=DOWNLOAD_PATTERNS)
            self.assertNotIn("*.onnx", DOWNLOAD_PATTERNS)

    def test_rejects_unexpected_revision(self):
        spec = MODELS["smollm2-1.7b"]
        with mock.patch.object(huggingface_hub, "snapshot_download", return_value="/cache/snapshots/" + "0" * 40):
            with self.assertRaisesRegex(RuntimeError, "differs from pinned"):
                download(spec)


if __name__ == "__main__":
    unittest.main()
