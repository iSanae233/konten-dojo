"""Per-menu threat reuse must never carry over to a later decision."""
import unittest
from unittest.mock import patch

from backend.puzzle import lesson_quality
from tests.test_lesson_quality import move


class ThreatReuseTests(unittest.TestCase):
    def test_scan_once_and_refresh_after_new_discard(self):
        hand = ["1m", "2m", "3m", "4m"]
        board = dict(human_hand=hand, turn=12, riichi_declared=[False, True, False, False],
                     discards=[[], [{"pai": "1m"}], [], []])
        rows = [dict(move(pai, -.02 * i, .12 if i else .01), action_id=i)
                for i, pai in enumerate(hand)]

        def pick():
            with patch.object(lesson_quality, "threat_safety", wraps=lesson_quality.threat_safety) as scan:
                _, selected = lesson_quality.select_lesson("defense", "gold", board, rows, 2)
                scan.assert_called_once_with(board)
            return [row["action_id"] for row in selected]

        self.assertEqual(pick(), [0, 2])
        board["discards"][1].append({"pai": "3m"})
        self.assertEqual(pick(), [0, 1])
