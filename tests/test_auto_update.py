import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import auto_update as updater


class UpdateTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / ".git").mkdir()
        self.enterContext(mock.patch.multiple(updater, ROOT=root, _STAMP_PATH=root / "stamp"))

    def test_failed_verification_does_not_cache_error_after_recovery(self):
        def git(args, timeout):
            output = {"status": "", "remote": updater.REPO_DIRECT_URL, "rev-parse": "abc123", "pull": ""}
            return subprocess.CompletedProcess(args, 0, output[args[1]])

        with (mock.patch.object(updater, "_run", side_effect=git) as run,
              mock.patch.object(updater, "_sync_requirements"),
              mock.patch.object(updater, "ensure_satori_weights", side_effect=[False, True])):
            self.assertEqual(updater.main([]), 1)
            self.assertFalse(updater._STAMP_PATH.exists())
            self.assertEqual(updater.read_update_status()["state"], "error")
            # Also recover from a stale stamp left by an older launcher.
            updater._touch_stamp()
            run.reset_mock()
            self.assertEqual(updater.main([]), 0)
            self.assertTrue(run.called)
            self.assertEqual(updater.read_update_status()["state"], "up_to_date")

    def test_repair_skips_redundant_pull_on_first_launch(self):
        with (mock.patch.object(updater, "_run") as run,
              mock.patch.object(updater, "_sync_requirements") as sync,
              mock.patch.object(updater, "ensure_satori_weights", return_value=True) as verify):
            self.assertEqual(updater.main(["--weights-only", "--repaired"]), 0)
            self.assertEqual(updater.main([]), 0)
            run.assert_not_called()
            sync.assert_called_once()
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(updater.read_update_status()["state"], "updated")

    def test_timeout_tries_mirror(self):
        def git(args, timeout):
            if args == ["git", "pull", "--ff-only"]:
                self.assertEqual(timeout, 15)
                raise subprocess.TimeoutExpired(args, timeout)
            output = {"status": "", "remote": updater.REPO_DIRECT_URL[:-4] + "/",
                      "rev-parse": "main" if "--abbrev-ref" in args else "abc123",
                      "pull": ""}
            return subprocess.CompletedProcess(args, 0, output[args[1]])

        with mock.patch.object(updater, "_run", side_effect=git) as run:
            self.assertIs(updater.check_git_update(), False)
        run.assert_any_call(["git", "pull", "--ff-only",
                             updater.MIRROR_PREFIX + updater.REPO_DIRECT_URL, "main"], timeout=20)
        self.assertEqual(updater.read_update_status()["source"], "gh-proxy.com")

    def test_resume_or_restart_when_range_ignored(self):
        part = updater.ROOT / "model.part"
        for code, payload in ((206, b"def"), (200, b"abcdef")):
            with self.subTest(code=code):
                part.write_bytes(b"abc")
                response = io.BytesIO(payload)
                response.status = code
                response.headers = {"Content-Length": str(len(payload))}
                if code == 206:
                    response.headers["Content-Range"] = "bytes 3-5/6"
                with mock.patch("urllib.request.urlopen", return_value=response) as request:
                    updater._download_url("https://example.org/model", part, "model")
                self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=3-")
                self.assertEqual(part.read_bytes(), b"abcdef")

    def test_interrupted_download_retains_partial(self):
        part = updater.ROOT / "model.part"
        response = io.BytesIO(b"abc")
        response.status = 200
        response.headers = {"Content-Length": "6"}
        with mock.patch("urllib.request.urlopen", return_value=response), self.assertRaises(OSError):
            updater._download_url("https://example.org/model", part, "model")
        self.assertEqual(part.read_bytes(), b"abc")

    def test_read_only_check_persists_status(self):
        self.assertEqual(updater.read_update_status(), {})
        outputs = iter(["main", "a" * 40, updater.REPO_DIRECT_URL, "b" * 40 + "\trefs/heads/main"])

        def git(args, timeout=3):
            self.assertIn(args[1], {"rev-parse", "remote", "ls-remote", "merge-base"})
            if args[1] == "merge-base":
                return subprocess.CompletedProcess(args, 1)
            return subprocess.CompletedProcess(args, 0, next(outputs))

        with mock.patch.object(updater, "_run", side_effect=git):
            status = updater.check_remote_version()
        path = updater.ROOT / "data/update_status.json"
        self.assertEqual(status, json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(status, updater.read_update_status())
        self.assertEqual(status["state"], "update_available")
        self.assertEqual(set(status), {"checked_at", "state", "local_version", "remote_version",
                                       "message", "detail", "source"})
        path.write_text("{", encoding="utf-8")
        self.assertEqual(updater.read_update_status(), {})
