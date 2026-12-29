"""Synthetic puzzle publication, eviction and worker failure tests. No background daemons."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.puzzle.puzzle_gen import Job, PuzzleBank, SatoriModel
from tests.test_lesson_selection import snapshot


class PuzzleLifecycleTests(unittest.TestCase):
    def setUp(self):
        model = SimpleNamespace(tag="fixture", hw_profile={"batch_rounds": 1})
        with patch.object(SatoriModel, "get", return_value=model):
            self.bank = PuzzleBank()
        self.bank.start_worker = Mock()
        self.bank.ANALYSIS_CACHE_LIMIT = 1

        def pick(*args, **kwargs):
            item = snapshot(.7)
            item["outcome_rows"] = item["valid_cands"]
            return item, ("efficiency", item["valid_cands"])

        self.bank._find_lesson = pick

    def test_background_puzzles_wait_for_display_before_rotating_history(self):
        bank = self.bank
        old_id = bank.get_puzzle()["puzzle_id"]
        expected = bank.public_inputs(old_id)
        key = bank.DEFAULT_KEY
        with bank._worker_cv:
            task = bank._begin_generation(key)
        puzzle, _ = bank._build_one_puzzle("all", 4, generation=task)
        bank._finish_generation(key, puzzle)
        self.assertEqual(bank.public_inputs(old_id), expected)
        self.assertNotIn(puzzle["puzzle_id"], bank._job_metas)
        self.assertIs(bank.get_puzzle(), puzzle)
        self.assertEqual(bank.public_inputs(puzzle["puzzle_id"]), expected)
        with self.assertRaises(ValueError):
            bank.public_inputs(old_id)

    def test_promoted_warmup_publishes_inputs_even_without_enqueue(self):
        bank = self.bank
        started = Event()
        build = bank._build_one_puzzle

        def wait_for_claim(*args, **kwargs):
            started.set()
            self.assertTrue(kwargs["generation"].promoted.wait(2))
            return build(*args, **kwargs)

        bank._build_one_puzzle = wait_for_claim
        with ThreadPoolExecutor(2) as threads:
            warm = threads.submit(bank.warmup)
            self.assertTrue(started.wait(2))
            request = threads.submit(bank.get_puzzle)
            warm.result(3)
            puzzle = request.result(3)
        self.assertFalse(bank._ready)
        self.assertEqual(len(bank.public_inputs(puzzle["puzzle_id"])[2]), 4)

    def test_reader_finishes_while_new_puzzle_evicts_its_record(self):
        bank = self.bank
        pid = bank.get_puzzle()["puzzle_id"]
        expected = bank.public_inputs(pid)
        entered, resume = Event(), Event()
        actions = bank._public_actions

        def hold_reader(rows):
            if rows is source:
                entered.set()
                self.assertTrue(resume.wait(3))
            return actions(rows)

        source = bank._job_metas[pid]["all_legal"]
        bank._public_actions = hold_reader
        with ThreadPoolExecutor(2) as threads:
            reader = threads.submit(bank.public_inputs, pid)
            try:
                self.assertTrue(entered.wait(2))
                threads.submit(bank.get_puzzle).result(2)
                self.assertNotIn(pid, bank._job_metas)
            finally:
                resume.set()
            self.assertEqual(reader.result(2), expected)

    def test_unexpected_analysis_interrupt_cannot_starve_next_job(self):
        bank = self.bank
        first, second = Mock(), Mock()
        first.compute.side_effect = InterruptedError("actor stopped")
        second.compute.return_value = {"n": 500}
        bank._jobs = {"a": Job(first, {}, {}), "b": Job(second, {}, {})}
        pending = bank._pending
        checks = 0

        def bounded_queue():
            nonlocal checks
            checks += 1
            if checks > 2 or not pending():
                raise StopIteration
            return pending()

        bank._pending = bounded_queue
        with self.assertRaises(StopIteration):
            bank._worker_loop()
        first.compute.assert_called_once()
        second.compute.assert_called_once()
        self.assertEqual(bank.get_analysis("a")["status"], "error")
        self.assertEqual(bank.get_analysis("b")["status"], "ready")
        self.assertIsNone(bank._jobs["a"].run)

    def test_unexpected_prefetch_interrupt_uses_failure_backoff(self):
        bank = self.bank
        bank._prefetch_target = bank.DEFAULT_KEY
        bank._build_one_puzzle = Mock(side_effect=InterruptedError("actor stopped"))
        finish = bank._finish_generation

        def stop(key, puzzle):
            finish(key, puzzle)
            raise StopIteration

        bank._finish_generation = stop
        with patch("builtins.print"), self.assertRaises(StopIteration):
            bank._worker_loop()
        self.assertEqual(bank._retry[bank.DEFAULT_KEY][0], 1)
        self.assertFalse(bank._prefetch_active)
