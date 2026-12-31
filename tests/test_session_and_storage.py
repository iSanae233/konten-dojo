"""Versioned new games and storage recovery, with generated state and temporary files."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from backend.api import server
from backend.replay import paipu_store as store
from tests.test_replay_model import RAW, review


class NewGameTests(unittest.TestCase):
    def test_one_replacement_per_revision(self):
        with (patch.object(server, "_session", None),
              patch.object(server.SatoriModel, "get", side_effect=AssertionError("unexpected model load"))):
            try:
                state = server.api_state()
                req = server.NewGameReq(session_id=state["session_id"], rev=state["rev"])
                barrier = Barrier(8)

                def start(_):
                    barrier.wait(10)
                    return server.api_new_game(req)

                with ThreadPoolExecutor(max_workers=8) as pool:
                    replies = list(pool.map(start, range(8)))
                self.assertEqual(sum(bool(r.get("stale")) for r in replies), 7)
                current = server.api_state()
                self.assertNotEqual(current["session_id"], state["session_id"])
                self.assertEqual({r["session_id"] for r in replies}, {current["session_id"]})
                old = server.NewGameReq(session_id=current["session_id"], rev=current["rev"] - 1)
                self.assertTrue(server.api_new_game(old)["stale"])
                self.assertEqual(server.api_state()["session_id"], current["session_id"])
                fresh = server.api_new_game(server.NewGameReq())
                self.assertNotEqual(fresh["session_id"], current["session_id"])
            finally:
                if server._session is not None:
                    server._session.close()


class StorageRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.current = root / "current"
        self.legacy = root / "legacy"
        self.index = self.current / "index.json"
        redirect = patch.multiple(
            store, ROOT=root, REPLAYS_DIR=self.current, INDEX_PATH=self.index,
            SUBDIRS={k: self.current / d.name for k, d in store.SUBDIRS.items()},
            LEGACY_REPLAYS_DIR=self.legacy, _legacy_migrated=False,
        )
        redirect.start()
        self.addCleanup(redirect.stop)

    def snapshot(self):
        return store.save_dojo_snapshot({"model": "satori-3.1"}, "puzzle")

    def files(self):
        return {p: p.read_bytes() for p in self.current.rglob("*") if p.is_file()}

    def test_delete_locked_file_restores_index_and_returns_error(self):
        entry = self.snapshot()
        before = self.files()
        with (patch.object(Path, "unlink", side_effect=PermissionError("busy")),
              self.assertRaises(HTTPException) as error):
            server.api_paipu_delete(entry["id"])
        self.assertEqual(error.exception.status_code, 500)
        self.assertEqual(self.files(), before)
        self.assertEqual(server.api_paipu_delete(entry["id"]), {"ok": True})

    def test_index_failure_preserves_files_on_create_replace_and_delete(self):
        entry = self.snapshot()
        store.archive_majsoul(RAW, review())
        before = self.files()
        with patch.object(store.os, "replace", side_effect=OSError("index unavailable")):
            with self.assertRaises(OSError):
                self.snapshot()
            self.assertEqual(self.files(), before)
            with self.assertRaises(OSError):
                store.archive_majsoul(RAW, review(points=90))
            self.assertEqual(self.files(), before)
            with self.assertRaises(OSError):
                store.delete_entry(entry["id"])
            self.assertEqual(self.files(), before)

    def test_import_metadata_published_in_one_commit(self):
        mistakes = dict(kind="mistake_set", model_tag="satori-3.1", source="majsoul", room="room",
                        pov_seat=0, player_name="test", is_hanchan=True, wall_mode="original",
                        wall_provenance="original", items=[dict(round_idx=0, ev_idx=1)],
                        rounds=[dict(events=[dict(type="start_kyoku"), dict(type="tsumo")])])
        old = dict(mistakes, model_tag="satori-3.0", items=[dict(mistakes["items"][0], q_loss=2, best="1m")])
        restored = store.mistake_job(old)
        self.assertEqual(restored["items"], mistakes["items"])
        self.assertEqual(restored["review_seats"], [])
        with (patch.object(server, "_paipu_cache", OrderedDict()),
              patch.object(server, "get_puzzle_bank"), patch.object(server.SatoriModel, "get"),
              patch.object(server, "load_paipu_bytes", return_value={}),
              patch.object(server, "evaluate_all_seats", side_effect=lambda *a, **kw: review())):
            for category, payload in (("play", {"model": "satori-3.1"}), ("puzzle", {"model": "satori-3.1"}),
                                      ("mistake_set", mistakes), ("majsoul", json.loads(RAW))):
                with self.subTest(category=category):
                    req = server.SavePaipuReq(category=category, payload=payload, starred=True, tags=["tag", "tag"])
                    with patch.object(store, "_save_index_unlocked", wraps=store._save_index_unlocked) as save:
                        result = server.api_paipu_save(req)
                    save.assert_called_once()
                    self.assertEqual((result["entry"]["starred"], result["entry"]["tags"]), (True, ["tag"]))
                    meta, _ = store.load_entry_bytes(result["archived_id"])
                    self.assertEqual((meta["starred"], meta["tags"]), (True, ["tag"]))
            for changes, expected in (({"starred": False}, (False, ["tag"])), ({"tags": []}, (False, []))):
                req = server.SavePaipuReq(category="majsoul", payload=json.loads(RAW), **changes)
                row = server.api_paipu_save(req)["entry"]
                self.assertEqual(row["id"], result["archived_id"])
                self.assertEqual((row["starred"], row["tags"]), expected)

    def legacy_fixture(self):
        folder = self.legacy / "puzzles"
        folder.mkdir(parents=True)
        entries = [dict(id=name, category="puzzle", rel_path=f"puzzles/{name}.json")
                   for name in ("first", "later")]
        (self.legacy / "index.json").write_text(json.dumps(entries), encoding="utf-8")
        (folder / "first.json").write_bytes(b'{"original":1}')
        return folder

    def test_restart_keeps_deletion_but_recovers_missing_legacy_file(self):
        folder = self.legacy_fixture()
        self.assertEqual([e["id"] for e in store.list_entries()], ["first"])
        self.assertTrue(store.delete_entry("first"))
        (folder / "later.json").write_bytes(b"{}")
        store._legacy_migrated = False
        self.assertEqual([e["id"] for e in store.list_entries()], ["later"])
        self.assertFalse((self.current / "puzzles/first.json").exists())
        self.assertEqual((folder / "first.json").read_bytes(), b'{"original":1}')
        self.assertTrue(store.delete_entry("later"))
        store._legacy_migrated = False
        self.assertEqual(store.list_entries(), [])

    def test_failed_migration_does_not_mark_a_path_imported(self):
        self.legacy_fixture()
        self.current.mkdir()
        self.index.write_bytes(b"[]")
        with patch.object(store.os, "replace", side_effect=OSError("index unavailable")):
            self.assertEqual(store.list_entries(), [])
        store._legacy_migrated = False
        self.assertEqual([e["id"] for e in store.list_entries()], ["first"])

    def test_migration_does_not_replace_invalid_existing_index(self):
        self.legacy_fixture()
        self.current.mkdir()
        self.index.write_bytes(b'{"unexpected":"format"}')
        with self.assertRaises(ValueError):
            store.list_entries()
        self.assertEqual(self.index.read_bytes(), b'{"unexpected":"format"}')
