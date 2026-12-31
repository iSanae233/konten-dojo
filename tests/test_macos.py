"""Cross-platform checks for both native releases, including offline packaging."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import auto_update
from backend import ROOT
from backend.ai import bundle, satori_identity as identity
from backend.ai.satori_engine import SatoriModel
from scripts import build_native_bundle as build


class MacStartup(unittest.TestCase):
    def test_release_is_separate_from_saved_model_tag(self):
        self.assertEqual((identity.MODEL_VERSION, identity.MODEL_TAG, identity.DEFAULT_BOT),
                         ("3.1", "satori-3.1", "C"))
        for system in ("win32", "Windows", "linux"):
            self.assertEqual(identity.platform_bundle_spec(system, "AMD64"),
                             ("satori-3.1", identity.WIN_BUNDLE_SHA256))
        self.assertEqual(identity.platform_bundle_spec("Darwin", "arm64"),
                         ("satori-3.1-macos-arm64", identity.MACOS_BUNDLE_SHA256))
        with patch.object(sys, "platform", "darwin"), patch("platform.machine", return_value="x86_64"):
            mac = runpy.run_path(identity.__file__)
        self.assertEqual(mac["MODEL_TAG"], "satori-3.1")
        self.assertEqual(mac["MODEL_DIR"], ROOT / "models/satori-3.1-macos-arm64")
        self.assertEqual(mac["BUNDLE_SHA256"], mac["MACOS_BUNDLE_SHA256"])

    def test_reject_unsupported_or_unpinned_before_any_update(self):
        for machine, message in (("x86_64", "Rosetta"), ("arm64", "发布摘要尚未固定")):
            with (self.subTest(machine=machine), tempfile.TemporaryDirectory() as tmp,
                  patch.object(sys, "platform", "darwin"), patch("platform.machine", return_value=machine),
                  patch.object(bundle, "BUNDLE_SHA256", ""),
                  patch.object(auto_update, "_STAMP_PATH", Path(tmp) / "stamp"),
                  patch.object(auto_update, "check_git_update") as update,
                  patch.object(auto_update, "_sync_requirements") as sync,
                  patch.object(auto_update, "_download_url") as fetch,
                  patch("builtins.print") as output):
                folder = Path(tmp) / "model"
                self.assertEqual(auto_update.main([]), 1)
                self.assertEqual(auto_update.main(["--weights-only", "--repaired"]), 1)
                self.assertFalse(auto_update.ensure_satori_weights(folder))
                self.assertIn(message, str(output.call_args_list))
                with self.assertRaisesRegex(ValueError, message):
                    bundle.load_bundle(folder)
                update.assert_not_called()
                sync.assert_not_called()
                fetch.assert_not_called()
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_core_imports_and_cpu_probe_never_import_torch(self):
        subprocess.run([sys.executable, "-B", "-c", """
import builtins, sys
sys.modules["torch"] = None
original = builtins.__import__
attempts = []
def guard(name, *args, **kwargs):
    if name.split(".")[0] == "torch":
        attempts.append(name)
        raise ModuleNotFoundError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
import backend.__main__ as launcher
from backend.ai import bundle, satori_config, satori_engine, satori_batch
from backend.api import server
launcher._preimport_torch()
assert not bundle._check_cuda()
assert not attempts, attempts
"""], cwd=ROOT, check=True)

    def test_darwin_ignores_even_installed_torch_and_explicit_cuda(self):
        loader = Mock()
        loader.load_engine.return_value.device = "cpu"
        with (patch.object(sys, "platform", "darwin"), patch.dict(sys.modules, torch=Mock()),
              patch.object(bundle, "validate_metadata", return_value={}),
              patch.object(bundle, "_loader", return_value=(loader, "_test_mac")),
              SatoriModel(device="cuda") as model):
            self.assertEqual(model.device_label, "CPU Accelerate")
            self.assertEqual(loader.load_engine.call_args.kwargs["device"], "cpu")
            sys.modules["torch"].cuda.is_available.assert_not_called()

    def test_command_is_lf(self):
        raw = (ROOT / "启动魂天道场.command").read_bytes()
        self.assertTrue(raw.startswith(b"#!/bin/bash\n"))
        self.assertNotIn(b"\r", raw)


class NativePackaging(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = tmp / "source"
        self.source.mkdir()
        self.destination = tmp / identity.MACOS_RELEASE_TAG
        self.library = tmp / "libmikiri_c.dylib"
        self.library.write_bytes(b"fake arm64 library")
        self.weights = b"fixture weights"
        for name in build.SHARED:
            if name != build.WEIGHTS:
                shutil.copyfile(build.LEGACY / name, self.source / name)
        for name in ("bc_report.json", "libmikiri_c.dll", "stray.py"):
            (self.source / name).write_bytes(b"must not ship")
        lines = [f"{build.digest(p)}  {p.name}\n" for p in self.source.iterdir()]
        lines.append(f"{hashlib.sha256(self.weights).hexdigest()}  {build.WEIGHTS}\n")
        index = self.source / "SHA256SUMS"
        index.write_text("".join(lines), encoding="ascii", newline="\n")
        self.enterContext(patch.object(build, "LEGACY_PIN", build.digest(index)))

    def test_windows_offline_reuses_only_verified_assets(self):
        (self.source / build.WEIGHTS).write_bytes(self.weights)
        out = self.destination.with_name(identity.WIN_RELEASE_TAG)
        library = self.library.with_name("mikiri_c.dll")
        library.write_bytes(b"test x64")
        with patch.object(build, "_download_url") as download:
            pin = build.assemble_bundle(library, out, source=self.source, platform="win-x64")
            download.assert_not_called()
        self.assertTrue(build.verify_bundle(out, expected_sha256=pin, platform="win-x64"))
        self.assertEqual((out / "libmikiri_c.dll").read_bytes(), library.read_bytes())
        self.assertFalse((out / "libmikiri_c.dylib").exists())
        self.check_metadata(out, "win-x64", "libmikiri_c.dll")

    def check_metadata(self, out, platform, native):
        manifest = json.loads((out / "manifest.json").read_bytes())
        self.assertEqual(manifest["mikiri_revision"], build.REVISION)
        self.assertEqual((manifest["platform"], manifest["native_library"]), (platform, native))
        self.assertIn(native, (out / "_assets.py").read_text())
        for meta in (manifest, json.loads((out / "config.json").read_bytes())):
            self.assertEqual((meta["version"], meta["default_bot"]), ("3.1", "C"))

    def test_only_download_weights_and_seal_exact_file_set(self):
        def fetch(url, path, name, timeout):
            self.assertEqual(url, f"{auto_update.RELEASE_ROOT}/satori-3.0/{build.WEIGHTS}")
            path.write_bytes(self.weights)

        out = self.destination
        with patch.object(build, "_download_url", side_effect=fetch) as download:
            pin = build.assemble_bundle(self.library, out, source=self.source, platform="macos-arm64")
            download.assert_called_once()
        self.assertFalse((self.source / build.WEIGHTS).exists())
        manifest = json.loads((out / "manifest.json").read_bytes())
        self.check_metadata(out, "macos-arm64", "libmikiri_c.dylib")
        self.assertIsNone(manifest["benchmark"])
        for name in ("bc_report.json", "libmikiri_c.dll", "stray.py", "BUNDLE_SHA256.txt"):
            self.assertFalse((out / name).exists())
        index = (out / "SHA256SUMS").read_bytes()
        self.assertNotIn(b"\r", index)
        self.assertEqual(hashlib.sha256(index).hexdigest(), pin)
        self.assertTrue(build.verify_bundle(out, expected_sha256=pin, platform="macos-arm64"))
        with self.assertRaises(FileExistsError):
            build.assemble_bundle(self.library, out, source=self.source, platform="macos-arm64")
        (out / "libmikiri_c.dylib").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            build.verify_bundle(out, expected_sha256=pin)

    def test_reject_source_contamination_and_bad_hashes(self):
        with self.assertRaises(ValueError):
            build.assemble_bundle(self.library, self.source / "nested", source=self.source, platform="macos-arm64")
        (self.source / build.WEIGHTS).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "safetensors"):
            build.assemble_bundle(self.library, self.destination, source=self.source, platform="macos-arm64")
        (self.source / "SHA256SUMS").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Untrusted"):
            build.assemble_bundle(self.library, self.destination, source=self.source, platform="macos-arm64")
        self.assertFalse(self.destination.exists())
