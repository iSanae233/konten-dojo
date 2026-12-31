"""Exercise the actual Windows repair block in disposable, offline repositories."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import auto_update


@unittest.skipUnless(os.name == "nt" and shutil.which("git"), "Windows and Git required")
class RepairScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp) / "install !"
        self.root.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        script = (Path(__file__).resolve().parents[1] / "更新失败修复.bat").read_text(encoding="utf-8")
        # Use the shipped shell code, excluding network, pip and model operations.
        setup = script[:script.index('set "REPO_DIRECT=')]
        block = script[script.index("rem Back up tracked edits"):script.index("echo [3/4]")]
        (self.root / "repair.bat").write_text(
            setup + block + "exit /b 0\n)\n:failed\nexit /b 1\n", encoding="utf-8")

        self.git("init", "-q", "-b", "main")
        self.program = self.root / "auto_update.py"
        self.program.write_bytes(b"# sample")
        self.missing = self.root / "backend/__main__.py"
        self.missing.parent.mkdir()
        self.missing.write_bytes(b"# entry")
        self.git("add", "auto_update.py", "backend/__main__.py")
        tree = self.git("write-tree")
        ref = self.git("commit-tree", tree, "-m", "test release")
        self.git("update-ref", "refs/remotes/origin/main", ref)
        self.git("read-tree", "--empty")
        self.missing.unlink()

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", *args],
            cwd=self.root, env=self.env, text=True).strip()

    def repair(self, expected):
        result = subprocess.run(["cmd.exe", "/d", "/c", "repair.bat"], cwd=self.root,
                                env=self.env, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_adopt_matching_files_and_restore_missing(self):
        extra = self.root / "local.txt"
        extra.write_bytes(b"mine")
        self.repair(0)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.git("rev-parse", "origin/main"))
        self.assertEqual(self.git("status", "--porcelain", "-uno"), "")
        self.assertEqual(self.missing.read_bytes(), b"# entry")
        self.assertEqual(extra.read_bytes(), b"mine")

    def test_conflict_keeps_ignored_file_and_can_retry(self):
        (self.root / ".gitignore").write_text("auto_update.py\n", encoding="utf-8")
        self.program.write_bytes(b"# local")
        self.repair(1)
        self.assertEqual(self.git("ls-files"), "")
        self.assertEqual(self.program.read_bytes(), b"# local")
        self.program.rename(self.root / "backup.py")
        self.repair(0)
        self.assertEqual(self.program.read_bytes(), b"# sample")

    def test_existing_repository_refuses_ignored_collision(self):
        self.git("add", "auto_update.py")
        tree = self.git("write-tree")
        ref = self.git("commit-tree", tree, "-m", "local release")
        self.git("update-ref", "HEAD", ref)
        (self.root / ".gitignore").write_text("backend/\n", encoding="utf-8")
        self.missing.write_bytes(b"# local")
        self.repair(1)
        self.assertEqual(self.git("rev-parse", "HEAD"), ref)
        self.assertEqual(self.missing.read_bytes(), b"# local")

    def test_unborn_index_with_staged_edits_is_untouched(self):
        self.git("add", "auto_update.py")
        before = self.git("write-tree")
        self.repair(1)
        self.assertEqual(self.git("write-tree"), before)
        self.assertFalse(self.missing.exists())

    def test_intent_to_add_is_not_an_empty_index(self):
        self.git("add", "-N", "auto_update.py")
        before = self.git("ls-files", "--stage")
        self.assertTrue(before)
        self.repair(1)
        self.assertEqual(self.git("ls-files", "--stage"), before)
        self.assertFalse(self.missing.exists())

    def test_checkout_collision_leaves_unborn_index_empty(self):
        self.missing.mkdir()
        local = self.missing / "mine.txt"
        local.write_bytes(b"local")
        self.repair(1)
        self.assertEqual(self.git("ls-files"), "")
        self.assertEqual(local.read_bytes(), b"local")

    def test_adopt_on_master_and_normalize_only_matching_launcher(self):
        self.git("symbolic-ref", "HEAD", "refs/heads/master")
        self.git("read-tree", "origin/main")
        attrs = self.root / ".gitattributes"
        attrs.write_bytes(b"*.bat text eol=crlf\n")
        launcher = self.root / "启动魂天道场.bat"
        script = b"@echo off\r\necho start\r\n"
        launcher.write_bytes(script)
        self.git("add", ".gitattributes", launcher.name)
        ref = self.git("commit-tree", self.git("write-tree"), "-m", "launcher")
        self.git("update-ref", "refs/remotes/origin/main", ref)
        self.git("read-tree", "--empty")
        launcher.write_bytes(script.replace(b"\r\n", b"\n"))
        self.repair(0)
        self.assertEqual(self.git("symbolic-ref", "--short", "HEAD"), "main")
        with (mock.patch.object(auto_update, "ROOT", self.root),
              mock.patch.object(auto_update.bundle, "BUNDLE_SHA256", "1"*64),
              mock.patch.object(auto_update, "_sync_requirements"),
              mock.patch.dict(os.environ, self.env, clear=True)):
            self.assertEqual(auto_update.main(["--sync-deps"]), 0)
            self.assertEqual(launcher.read_bytes(), script)
            launcher.write_bytes(b"echo local\n")
            self.assertEqual(auto_update.main(["--sync-deps"]), 0)
            self.assertEqual(launcher.read_bytes(), b"echo local\n")
