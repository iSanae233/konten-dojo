import hashlib
from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from backend.ai import macos


@unittest.skipUnless(sys.platform == "darwin", "macOS native runtime")
class MacRuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(macos, "RUNTIME", self.root))
        self.enterContext(patch.object(macos.platform, "machine", return_value="arm64"))

    def test_reject_rosetta_before_download(self):
        with patch.object(macos.platform, "machine", return_value="x86_64"), \
                patch.object(macos, "urlopen") as fetch:
            with self.assertRaisesRegex(RuntimeError, "arm64"):
                macos.build()
            fetch.assert_not_called()

    def test_reject_bad_source_before_build(self):
        with patch.object(macos, "urlopen", return_value=BytesIO(b"bad archive")), \
                patch.object(macos.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                macos.build()
            run.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_offline_cache_and_corruption(self):
        lib = self.root / "libmikiri_c.dylib"
        lib.write_bytes(b"test")
        digest = hashlib.sha256(b"test").hexdigest()
        catalog = self.root / "mikiri.json"
        catalog.write_bytes((macos.MODEL_DIR / catalog.name).read_bytes())
        (self.root / "SHA256SUMS").write_bytes(
            f"{digest}  {lib.name}\n".encode() + macos._checksum(catalog))
        with patch.object(macos, "urlopen") as fetch:
            self.assertEqual(macos.build(), lib)
            fetch.assert_not_called()
        lib.write_bytes(b"changed")
        with self.assertRaises(RuntimeError):
            macos.library_path()


@unittest.skipUnless(sys.platform == "darwin" and os.getenv("DOJO_MODEL_TEST") == "1",
                     "requires the native macOS build and Satori model")
class MacModelTests(unittest.TestCase):
    def test_auto_loads_native_library(self):
        from backend.ai.satori_engine import SatoriModel

        with SatoriModel(device="auto") as model:
            self.assertEqual(model.engine.lib.path, macos.library_path())
            self.assertEqual(model.device_label, "CPU Accelerate")
