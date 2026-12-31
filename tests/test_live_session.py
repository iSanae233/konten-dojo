"""Exercise the live GameSession with real Satori 3.1 evaluations and synthetic deals."""

import os
import random
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import riichienv

from riichienv.convert import tid_to_mjai


_TENPAI = "1m 2m 3m 4m 5m 6m 7p 8p 9p 3s 4s W W"
_WAIT_E = "1m 2m 3m 4m 5m 6m 7m 8m 9m 1s 1s 1s E"
_CHANTA_E = "1m 2m 3m 1s 2s 3s 1p 2p 3p 7m 8m 9m E"
_PON_E = "1m 3m 5m 8m 2p 4p 6p 2s 3s 4s 8s E E"


def _session(hands=None, draw=None, human=0, *, fixed=None, mode="4p-red-half", **options):
    from backend.engine.session import GameSession

    init = {"oya": 0, **options}
    if hands or fixed:
        pool = list(range(136))
        random.Random(3104).shuffle(pool)
        fixed = dict(fixed or {})
        for seat, hand in (hands or {}).items():
            # Three packets of four per seat followed by one tile each.
            slots = [16*r + 4*seat + i for r in range(3) for i in range(4)] + [48+seat]
            fixed.update(zip(slots, hand.split(), strict=True))
        if draw:
            fixed[52] = draw
        for slot, pai in fixed.items():
            tile = next(t for t in pool if tid_to_mjai(t) == pai)
            fixed[slot] = tile
            pool.remove(tile)
        init["wall"] = [fixed[i] if i in fixed else pool.pop() for i in range(136)]
    return GameSession(mode, seed=3104, human_seat=human, init_state=init, difficulties=["konten_max"] * 3)


def _choose(session, state, kind, tile=None):
    idx = next(a["idx"] for a in state["legal_actions"] if a["kind"] == kind and a["tile"] == tile)
    return session.apply_human_action(idx)


def issue_10_steps():
    return [{p: int(i) for p, i in (pair.split(":") for pair in step.split(","))}
            for step in """
        0:11 1:10 2:5 1:1,3:1 3:12 0:12 1:10 2:3 3:3 0:2
        1:9 2:10 3:1 3:11 0:7 1:1 1:0 2:1 2:11 3:12
        0:13 1:8 2:3 3:3 0:1 0:14 0:0 1:12 2:9 3:1
        3:13 0:0 1:11 2:12 3:2 0:0 1:13 0:0
    """.split()]


class RoundBoundaryTests(unittest.TestCase):
    def setUp(self):
        # Only inference is optional. Deal, actions, logs and settlement all use RiichiEnv.
        if not os.getenv("DOJO_MODEL_TEST"):
            state = self.enterContext(patch("backend.engine.session.PlayerState")).return_value
            state.configure_mock(at_turn=1, at_furiten=False, waits=[False]*34,
                                 last_decision=None, self_riichi_accepted=False)
            self.enterContext(patch("backend.engine.session.SatoriModel.get",
                                    return_value=SimpleNamespace(tag="satori-3.1")))
            self.enterContext(patch("backend.engine.session.GameSession._refresh_table_danger"))

    def restore(self, replay):
        from backend.api.schemas import ImportGameReq
        from backend.api import server

        with patch.object(server, "_session", None):
            state = server.api_import_game(ImportGameReq(**replay))
            game = server.get_session()
            self.addCleanup(game.close)
            return game, state

    def assert_frozen(self, game):
        # Once published even a subsequent GET must work without any live board or seat.
        env = game.env
        with (patch.object(game, "env", SimpleNamespace(done=env.done, scores=env.scores, ranks=env.ranks)),
              patch.object(game, "_states", [])):
            state = game.get_ui_state()
        self.assertEqual(state["replay"]["phase"], "round_end")
        self.assertFalse(state["waiting_for_bots"])
        self.assertEqual((state["legal_actions"], state["ron_tiles"]), ([], []))
        self.assertEqual(list(state["hidden_hands"].values()), state["pending_round_summary"]["all_hands"][1:])
        return state

    def settle(self, game, *prefer):
        at = riichienv.ActionType
        for _ in range(160):
            actions = {}
            for p, obs in game.obs_map.items():
                legal = obs.legal_actions()
                chosen = next((a for a in legal if a.action_type in prefer), None)
                actions[p] = chosen or next(a for a in legal if a.action_type == at.PASS or
                                            (a.action_type == at.DISCARD and a.tile == obs.drawn_tile))
            game._step_env(actions)
            if game._process_new_log_events(skip_ratings=True):
                return self.assert_frozen(game)
        self.fail("hand did not settle")

    def test_issue_10_dealer_ron_and_same_step_continuation(self):
        from backend.engine.board_utils import replay_env_to_steps, extract_hidden_hands
        steps = issue_10_steps()
        self.assertEqual(len(steps), 38)
        mode = "4p-red-half"
        before, *_ = replay_env_to_steps(182641880, mode, steps[:-1])
        replay = dict(seed=182641880, game_mode=mode, steps=steps, auto_riichi_tsumogiri=False)
        game, legacy = self.restore(replay)
        state = self.assert_frozen(game)
        self.assertEqual(legacy, state)
        self.assertEqual((state["honba"], state["turn"], state["shanten"], state["waits"]), (0, 8, 0, ["8m"]))
        self.assertEqual(state["hidden_hands"], extract_hidden_hands(before, 0))
        self.assertEqual(state["reach_offsets"][0], [6, 5, 5, 5])
        self.assertEqual(state["wait_counts"], [{"pai": "8m", "rem": 2}])
        self.assertEqual(state["no_yaku_waits"], [])
        self.assertFalse(state["at_furiten"])
        self.assertFalse(state["replay"]["auto_riichi_tsumogiri"])
        self.assertNotEqual(game._synced_step[0], 38)
        _, again = self.restore(state["replay"])
        for key in ("human_hand", "hidden_hands", "turn", "waits", "replay", "pending_round_summary"):
            self.assertEqual(again[key], state[key])
        live = game.continue_next_round()
        self.assertEqual(game._synced_step[0], 38)
        self.assertEqual((live["honba"], live["turn"], live["shanten"]), (1, 1, 3))
        self.assertEqual(live["hidden_hands"], extract_hidden_hands(game.env, 0))
        self.assertNotEqual(live["human_hand"], state["human_hand"])
        self.assertEqual(live["replay"], dict(state["replay"], phase="live"))
        _, resumed = self.restore(live["replay"])
        self.assertIsNone(resumed["pending_round_summary"])
        self.assertFalse(resumed["auto_riichi_tsumogiri"])
        for key in ("human_hand", "hidden_hands", "turn", "honba", "legal_actions", "replay"):
            self.assertEqual(live[key], resumed[key])

    def test_ron_tsumo_and_takeover(self):
        at = riichienv.ActionType
        for winner, action, fixed in ((0, at.TSUMO, {52:"E"}), (1, at.TSUMO, {53:"E"}),
                                      (1, at.RON, {52:"E"})):
            with self.subTest(winner=winner, action=action):
                game = _session({winner:_WAIT_E}, fixed=fixed, human=winner)
                state = self.settle(game, action)
                win, = state["pending_round_summary"]["winners"]
                self.assertEqual((win["actor"], win["is_tsumo"]), (0, action == at.TSUMO))
                self.assertEqual(game.env.oya, winner)
                if winner:
                    _, resumed = self.restore(state["replay"])
                    self.assertEqual(resumed["hidden_hands"], state["hidden_hands"])
                    self.assertEqual(resumed["pending_round_summary"]["winners"], [win])

    def test_deal_in_before_becoming_dealer_cannot_be_imported_as_puzzle(self):
        from backend.api import server
        from backend.api.schemas import ImportGameReq
        from backend.puzzle.puzzle_gen import PuzzleBank
        game = _session({2:_WAIT_E}, fixed={53:"E"}, human=1)
        state = self.settle(game, riichienv.ActionType.RON)
        self.assertEqual(state["pending_round_summary"]["winners"][0]["target"], 0)
        self.assertIn(1, game.obs_map)
        bank = PuzzleBank.__new__(PuzzleBank)
        with patch.object(server, "get_puzzle_bank", return_value=bank):
            for phase in ("round_end", "game_over", None):
                req = ImportGameReq(**dict(state["replay"], phase=phase))
                with self.assertRaises(server.HTTPException) as ctx:
                    server.api_import_as_puzzle(req)
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertIn("结算", ctx.exception.detail)
        with self.assertRaises(ValueError):
            ImportGameReq(seed=1, phase="invalid")
        with self.assertRaises(ValueError):
            self.restore(dict(seed=1, steps=[], phase="round_end"))

    def test_double_ron_bust_and_last_round_standings(self):
        for options, done in (({}, False), (dict(scores=[1000,33000,33000,33000]), True),
                              (dict(mode="4p-red-east", oya=3), True), (dict(oya=3, round_wind=1), True)):
            with self.subTest(options=options):
                game = _session({1:_WAIT_E, 2:_CHANTA_E}, "E", **options)
                state = self.settle(game, riichienv.ActionType.RON)
                self.assertEqual(len(state["pending_round_summary"]["winners"]), 2)
                self.assertEqual(bool(state["game_over"]), done)
                if done:
                    final = game.continue_next_round()
                    self.assertEqual(final["replay"]["phase"], "game_over")
                    _, loaded = self.restore(final["replay"])
                    self.assertIsNone(loaded["pending_round_summary"])
                    self.assertEqual(loaded["hidden_hands"], state["hidden_hands"])
                    for key in ("seat", "score", "rank"):
                        self.assertEqual([r[key] for r in loaded["game_over"]["standings"]],
                                         [r[key] for r in final["game_over"]["standings"]])

    def test_real_abortive_draws_and_nagashi(self):
        at = riichienv.ActionType
        third = "1p 2p 3p 4p 5p 6p 7p 8p 9p 7s 7s 7s S"
        terminals = "1m 9m 9p 1p E S W F P C N 1s 9s 1m 9m 9p 1p E".split()
        for label, game, prefer in (
            ("三家和了", _session({1:_WAIT_E, 2:_CHANTA_E, 3:third[:-1]+"E"}, "E"), at.RON),
            ("九种九牌", _session({0:"1m 9m 1p 9p 1s 9s E S W N P F C"}, "2p"), at.KYUSHU_KYUHAI),
            ("四风连打", _session(fixed=dict.fromkeys(range(52, 56), "N")), None),
            ("四杠散了", _session(fixed={4*i+j:f"{i+1}m" for i in range(4) for j in range(4)}), at.ANKAN),
            ("四家立直", _session({0:_WAIT_E, 1:_CHANTA_E, 2:third,
                                  3:"1m 2m 3m 1p 2p 3p 7s 8s 9s 7m 8m 9m N"}), at.RIICHI),
            ("流局满贯", _session(fixed={52+4*i:t for i,t in enumerate(terminals)}), None),
        ):
            with self.subTest(label=label):
                state = self.settle(game, prefer)
                self.assertEqual(state["pending_round_summary"]["draw_label"], label)

    def test_furiten_tsumo_keeps_the_pre_draw_river(self):
        at = riichienv.ActionType
        game = _session({0:_WAIT_E}, fixed={52:"E", 56:"E"})
        game._step_env({0:next(a for a in game.obs_map[0].legal_actions()
                               if a.action_type == at.DISCARD and a.tile == game.env.drawn_tile)})
        self.assertFalse(game._process_new_log_events())
        state = self.settle(game, at.TSUMO)
        self.assertTrue(state["at_furiten"])
        self.assertEqual((state["shanten"], state["waits"]), (-1, []))

    def test_open_no_yaku_waits_are_frozen_after_exhaustive_draw(self):
        game = _session({1:"1m 2m 3p 4p 5p 5s 6s 7s 3s 4s 6p 6p N"}, "3m", human=1)
        # Dealer cuts 3m, south takes 123m and discards north.
        for seat, tile in ((0, "3m"), (1, None), (1, "N")):
            legal = game.obs_map[seat].legal_actions()
            action = next(a for a in legal if (a.action_type == riichienv.ActionType.CHI
                          if tile is None else tid_to_mjai(a.tile) == tile))
            game._step_env({seat: action})
            self.assertFalse(game._process_new_log_events())
        state = self.settle(game)
        self.assertEqual(state["melds"][0][0]["type"], "chi")
        self.assertEqual(state["waits"], ["2s", "5s", "8s"])
        self.assertEqual(state["no_yaku_waits"], state["waits"])

    def test_exhaustive_draw_and_last_ron_pass(self):
        unready = _session()
        self.assertGreater(self.settle(unready)["shanten"], 0)
        self.assertEqual(unready.env.oya, 1)
        for slot, riichi, furiten in ((121, False, True), (53, False, False), (53, True, True), (52, False, True)):
            with self.subTest(slot=slot, riichi=riichi):
                game = _session({0:_WAIT_E}, fixed={slot:"E", 125:"E", 126:"E"})
                state = self.settle(game, riichienv.ActionType.RIICHI if riichi else None)
                self.assertEqual((state["live_left"], state["waits"], game.env.oya), (0, ["E"], 0))
                self.assertEqual(state["at_furiten"], furiten)
                if slot == 121:
                    self.assertEqual(game.replay_steps[-1], {"0":1})
                    resumed, restored = self.restore(state["replay"])
                    self.assertTrue(restored["at_furiten"])
                    self.assertFalse(resumed.continue_next_round()["at_furiten"])
                    self.assertFalse(resumed._missed_ron)


class DecisionGradeTests(unittest.TestCase):
    def test_review_batches_preserve_seats_and_empty_rounds(self):
        from backend.replay import review_paipu as review
        from unittest.mock import Mock

        events = [dict(type="tsumo", actor=seat) for seat in range(4)]
        game = {"is_hanchan": False, "rounds": [dict(idx=0, events=events[:2]), dict(idx=1, events=[]),
                           dict(idx=2, events=events[2:])]}
        model = Mock()
        model.review_hanchan.return_value = {s: [dict(metadata=dict(event=s))] for s in range(4)}
        with (patch.object(review, "_score_decision", lambda rd, i, s, turn, d: (rd["idx"], i, s)),
              patch.object(review, "_summarize_game", lambda game, seat, rounds: dict(rounds=rounds))):
            result = review._evaluate_seats(game, range(4), model)
        model.review_hanchan.assert_called_once_with(events, seats=(0,1,2,3), need_outcome=True, east_only=True)
        for s in range(4):
            self.assertEqual(result[s]["rounds"][1], [])
            self.assertEqual(result[s]["rounds"][s//2*2], [(s//2*2, s%2, s)])

    def test_live_public_inputs_only_allow_current_pair(self):
        from threading import Lock
        from backend.engine.session import GameSession

        session = GameSession.__new__(GameSession)
        session.lock = Lock()
        session.game_mode = "4p-red-east"
        session.human_seat = 2
        session.pending_round_summary = None
        history = [{"type": "start_kyoku"}]
        first = dict(action_idx=0, action_id=0, native_mjai={}, mjai_type="dahai", pai="1m", consumed=[])
        picked = dict(action_idx=1, action_id=20, native_mjai={}, mjai_type="dahai", pai="2m", consumed=[])
        note = dict(puzzle_id="live:test", other=first, pick=picked)
        session._round_eval = dict(feedback=note, feedback_history=history)
        self.assertEqual(session.live_public_inputs("live:test", 500, 1),
                         (history, 2, [first, picked], "4p-red-east"))
        self.assertEqual(session.live_public_inputs("live:test", 500, None, 20),
                         (history, 2, [first, picked], "4p-red-east"))
        for args in (("live:test", 500, None, 0), ("live:test", 80, 1), ("live:test", 500, 0), ("live:old", 500, 1)):
            with self.assertRaises(ValueError):
                session.live_public_inputs(*args)
        session._round_eval = session._make_empty_round_eval()
        with self.assertRaises(ValueError):
            session.live_public_inputs("live:test", 500, 1)

    def test_settlement_keeps_public_inputs_until_advance(self):
        from threading import Lock
        from backend.engine.session import GameSession

        history = [{"type": "start_kyoku"}]
        first = dict(action_idx=0, action_id=0, native_mjai={}, mjai_type="dahai", pai="1m", consumed=[])
        pick = dict(action_idx=1, action_id=20, native_mjai={}, mjai_type="dahai", pai="2m", consumed=[])
        note = dict(turn=6, puzzle_id="live:test", other=first, pick=pick)
        snap = dict(hands=[[] for _ in range(4)], melds=[[] for _ in range(4)],
                    scores=[25000]*4, last_tile="2m", bakaze_cn="东", kyoku=1, honba=0, kyotaku=1, oya=0,
                    dora_markers=[], dora_tiles=[])
        for event in (dict(type="hora", actor=1, target=0),
                      dict(type="hora", actor=2, target=2), dict(type="ryukyoku")):
            with self.subTest(event=event):
                session = GameSession.__new__(GameSession)
                session.lock = Lock()
                session.game_mode = "4p-red-half"
                session.human_seat = 0
                session.model = SimpleNamespace(tag="satori-3.1")
                session.names = ["A", "B", "C", "D"]
                session.human_stats = dict(deal_ins=0)
                session.kyoku_start_idx = 0
                session.mjai_cursor = 1
                session.env = SimpleNamespace(
                    mjai_log=history + [event], done=lambda: False,
                    last_agari_results={1: SimpleNamespace(han=6, fu=30, yakuman=False,
                                                           yaku=[29], ron_agari=12000)},
                )
                session._round_flags = dict(riichi=False, call=False)
                session._round_eval = session._make_empty_round_eval()
                agreed = event.get("actor") == 2
                feedback = dict(turn=6, agreed=True, grade="ok", pick=pick, other=first) if agreed else note
                session._round_eval.update(feedback=feedback, feedback_history=history)
                if event["type"] == "ryukyoku":
                    session._review_human_choice([None], None)
                with patch("backend.engine.session.reconstruct_kyoku_state", return_value=snap):
                    self.assertTrue(session._process_new_log_events(skip_ratings=True))
                summary = session.pending_round_summary
                self.assertEqual((summary["honba"], summary["kyotaku"]), (0, 1))
                if event["type"] == "ryukyoku":
                    self.assertEqual(summary["draw_label"], "流局")
                else:
                    winner = summary["winners"][0]
                    self.assertFalse(winner["is_chankan"])
                    if event["actor"] == 1:
                        self.assertEqual(winner["yaku"][0]["name"], "清一色")
                        self.assertEqual(winner["base_points"], 12000)
                    self.assertEqual(winner["limit_name"], "跳满" if event["actor"] == 1 else "")
                final = session.pending_round_summary["final_decision"]
                puzzle_id = final["puzzle_id"]
                self.assertTrue(puzzle_id.startswith("live:"))
                self.assertEqual(final, dict(feedback, puzzle_id=puzzle_id, summary_label="本局末次决策 · 第6巡"))
                actions = [pick, first] if agreed else [first, pick]
                self.assertEqual(session.live_public_inputs(puzzle_id, 500, actions[1]["action_idx"]),
                                 (history, 0, actions, "4p-red-half"))
                with self.assertRaises(ValueError):
                    session.live_public_inputs(puzzle_id, 80, None)
                with self.assertRaises(ValueError):
                    session.live_public_inputs(puzzle_id, 500, actions[0]["action_idx"])
                session._advance_round_unlocked()
                self.assertIsNone(session._pending_feedback_history)
                with self.assertRaises(ValueError):
                    session.live_public_inputs(puzzle_id, 500, actions[1]["action_idx"])

    def test_invalid_values_are_ungraded(self):
        from backend.ai.satori_engine import grade_q

        for value in (None, True, "0", float("nan"), float("inf"), -float("inf")):
            self.assertEqual(grade_q(value, 0), (None, ""))
            self.assertEqual(grade_q(0, value), (None, ""))

    @patch("backend.teaching.live_coach._cut")
    def test_puzzle_live_and_replay_agree_even_when_defending(self, _explain):
        from tests.lesson_fixtures import native_cut
        from backend.analysis.public_context import compare_defense
        from backend.engine.session import GameSession
        from backend.puzzle.puzzle_gen import PuzzleBank
        from backend.replay.review_paipu import _score_decision
        from backend.teaching.live_coach import live_feedback

        _explain.side_effect = lambda view, a, b, evidence=None: dict(
            topic="押退判断", tip=dict(lead="", follow=""), diagram=None,
            public=dict(defense=compare_defense(view, a["pai"], b["pai"])))
        history = [dict(type="start_kyoku", tehais=[["1m", "2m"], ["?"], [], []]),
                   dict(type="reach", actor=1), dict(type="dahai", actor=1, pai="2m"),
                   dict(type="reach_accepted", actor=1)]
        legal = [SimpleNamespace(action_type=riichienv.ActionType.DISCARD, tile=t, consume_tiles=[])
                 for t in (0, 4)]
        rd = dict(idx=0, events=[dict(type="tsumo", actor=0, pai="1m"),
                                 dict(type="dahai", actor=0, pai="2m", tsumogiri=False)])
        bank = PuzzleBank.__new__(PuzzleBank)
        session = GameSession.__new__(GameSession)
        session.human_seat = 0
        session.states = [SimpleNamespace(at_turn=1)]
        session._round_eval = session._make_empty_round_eval()
        session._human_match_eval = dict(decisions=0, top1_hits=0, bad_moves=0, q_loss_sum=0,
                                         weight_sum=0, recent=[])
        for loss, expected in [(0, "ok"), (.20, "ok"), (.25, "ok"), (.2501, "mid"),
                               (1.00, "mid"), (1.2499, "mid"), (1.25, "bad")]:
            with self.subTest(loss=loss):
                qs = [0, -loss]
                candidates = [native_cut("1m"), native_cut("2m", -loss)]
                result = dict(best_q=0., actions=candidates, num_legal=2)
                options = bank._build_options(candidates, {}, 0, {"1m": {}, "2m": {}}, [])
                feedback = live_feedback(history, 0, 1, legal, legal[1], candidates, actual_id=20)
                session._record_eval(0, result, candidates[1])
                review = _score_decision(rd, 0, 0, 1, result)
                self.assertTrue(feedback["defensive_ok"])
                self.assertEqual(feedback["grade"], expected)
                for role, index in (("other", 0), ("pick", 1)):
                    move = feedback[role]
                    self.assertEqual(move["action_idx"], index)
                    self.assertEqual(move["q"], qs[index])
                    self.assertEqual(move["grade"], expected if index else "ok")
                    self.assertEqual(move["defensive_ok"], bool(index))
                    self.assertTrue({"disp_prob", "teaching_axes", "action_id", "opponents",
                                     "p_deal_in_now", "shanten", "ukeire"} <= move.keys())
                self.assertEqual(session._human_match_eval["recent"][-1], expected)
                self.assertEqual(options[1]["is_best"], expected == "ok")
                self.assertEqual(review["q_loss"], loss)
                self.assertEqual(review["is_best"], expected == "ok")
                self.assertEqual(review["is_bad"], expected == "bad")


@unittest.skipUnless(os.getenv("DOJO_MODEL_TEST"), "set DOJO_MODEL_TEST=1 to run Satori 3.1 sessions")
class LiveSessionTests(unittest.TestCase):
    def assert_decisions(self, state, count, recent):
        live = state["live_eval"]
        self.assertEqual(live["round_decisions"], count)
        self.assertEqual(live["match_decisions"], len(recent))
        self.assertEqual(live["recent_10"], recent)

    def test_issue_10_live_ron_undo_and_replay(self):
        from backend.engine.session import GameSession
        game = GameSession(seed=182641880, human_seat=0, defer_sync=True)
        self.addCleanup(game.close)
        before = game.replay_from_steps(issue_10_steps()[:-1])
        for _ in range(2):
            ron = next(a for a in before["legal_actions"] if a["kind"] == "ron")
            state = game.apply_human_action(ron["idx"])
            self.assertEqual(state["replay"]["phase"], "round_end")
            self.assertEqual(state["waits"], ["8m"])
            self.assertEqual(state["hidden_hands"], before["hidden_hands"])
            self.assertEqual(game._synced_step[0], 37)
            restored = game.undo_last_human_action(target_step=37)
            for key in ("legal_actions", "hidden_hands", "turn", "waits", "replay", "at_furiten"):
                self.assertEqual(restored[key], before[key])

    def test_bots_keep_human_feedback_and_undo_restores_previous_pick(self):
        session = _session()
        state = _choose(session, session.get_ui_state(), "discard", "1m")
        first = deepcopy(state["last_decision"])
        self.assertEqual(first["pick"]["pai"], "1m")
        self.assertTrue(state["waiting_for_bots"])
        for _ in range(6):
            if not state["waiting_for_bots"]:
                break
            state = session.step_one_bot()
            self.assertEqual(state["last_decision"], first)
            self.assert_decisions(state, 1, [first["grade"]])
        self.assertFalse(state["waiting_for_bots"])
        second = _choose(session, state, "discard", "2m")
        note = second["last_decision"]
        self.assertEqual(note["pick"]["pai"], "2m")
        self.assertGreater(note["turn"], first["turn"])
        self.assert_decisions(second, 2, [first["grade"], note["grade"]])

        restored = session.undo_last_human_action()
        self.assertEqual(restored["last_decision"], first)
        self.assertEqual(restored["live_eval"], state["live_eval"])
        self.assertEqual(restored["replay"]["steps"], state["replay"]["steps"])
        empty = session.undo_last_human_action()
        self.assertIsNone(empty["last_decision"])
        self.assertFalse(empty["can_undo"])
        self.assert_decisions(empty, 0, [])

    def test_takeover_starts_with_no_historical_feedback_or_undo(self):
        original = _session()
        state = _choose(original, original.get_ui_state(), "discard", "1m")
        self.assertIsNotNone(state["last_decision"])
        imported = _session()
        copy = imported.replay_from_steps(state["replay"]["steps"])
        self.assertEqual(copy["discards"], state["discards"])
        self.assertIsNone(copy["last_decision"])
        self.assertFalse(copy["can_undo"])
        self.assert_decisions(copy, 0, [])
        self.assertEqual(imported._round_eval["moments"], [])

    def test_riichi_counts_once_even_if_declaration_discard_is_forced(self):
        for draw, choices in (("6s", {"3s", "6s"}), ("N", {"N"})):
            with self.subTest(draw=draw):
                session = _session({0: _TENPAI}, draw)
                pending = _choose(session, session.get_ui_state(), "riichi")
                self.assertEqual({a["tile"] for a in pending["legal_actions"]}, choices)
                self.assertIsNone(pending["last_decision"])
                self.assert_decisions(pending, 0, [])
                state = _choose(session, pending, "discard", draw)
                note = state["last_decision"]
                self.assertEqual((note["pick"]["mjai_type"], note["pick"]["pai"]), ("reach", draw))
                self.assertEqual(note["pick"]["radar_v"], 3)
                self.assertIsNotNone(note["pick"]["p_deal_in_now"])
                self.assert_decisions(state, 1, [note["grade"]])

                restored = session.undo_last_human_action()
                self.assertIsNone(restored["last_decision"])
                self.assert_decisions(restored, 0, [])
                tile = "3s" if "3s" in choices else draw
                changed = _choose(session, restored, "discard", tile)
                pick = changed["last_decision"]["pick"]
                self.assertEqual((pick["mjai_type"], pick["pai"]), ("reach", tile))
                self.assert_decisions(changed, 1, [changed["last_decision"]["grade"]])

    def test_next_round_clears_feedback_but_keeps_match_totals(self):
        # This test needs a real settlement. The close straight/pass case is tested separately.
        session = _session({1: _PON_E, 2: _CHANTA_E}, "E")
        state = _choose(session, session.get_ui_state(), "discard", "E")
        grade = state["last_decision"]["grade"]
        self.assertIn(riichienv.ActionType.RON, {a.action_type for a in session.obs_map[2].legal_actions()})
        self.assertEqual(session.model.evaluate_state(session.states[2], 2)["chosen"]["idx"], 43)
        settled = session.step_one_bot()
        self.assertIsNotNone(settled["pending_round_summary"])
        self.assertIn((2, 0), [(w["actor"], w["target"]) for w in settled["pending_round_summary"]["winners"]])
        self.assertIsNone(settled["last_decision"])
        final = settled["pending_round_summary"]["final_decision"]
        self.assertEqual(final["pick"], state["last_decision"]["pick"])
        self.assertEqual(final["turn"], state["last_decision"]["turn"])
        following = session.continue_next_round()
        self.assertIsNone(following["pending_round_summary"])
        self.assertIsNone(following["last_decision"])
        self.assertFalse(following["can_undo"])
        self.assert_decisions(following, 0, [grade])

    def test_simultaneous_bot_ron_keeps_human_pass_in_summary(self):
        # Use the stronger chanta/sanshoku hand for a real simultaneous ron.
        # The single straight below can produce a close ron/pass decision.
        session = _session({1: _PON_E, 2: _CHANTA_E}, "E", human=1)
        dealer = session.obs_map[0].legal_actions()
        draw = next(i for i, a in enumerate(dealer) if a.tile == session.env.drawn_tile)
        state = session.replay_from_steps([{"0": draw}])
        self.assertEqual({a["kind"] for a in state["legal_actions"]}, {"pon", "pass"})
        settled = _choose(session, state, "pass")
        summary = settled["pending_round_summary"]
        self.assertTrue(summary["winners"])
        note = summary["final_decision"]
        self.assertEqual(note["pick"]["mjai_type"], "none")
        self.assertEqual(note["other"]["mjai_type"], "pon")
        self.assert_decisions(settled, 0, [note["grade"]])
        restored = session.undo_last_human_action()
        self.assertIsNone(restored["pending_round_summary"])
        self.assertEqual(restored["legal_actions"], state["legal_actions"])
        self.assert_decisions(restored, 0, [])

    def test_close_ron_respects_the_scored_move_and_keeps_feedback(self):
        session = _session({1: _PON_E, 2: _WAIT_E}, "E", human=1)
        dealer = session.obs_map[0].legal_actions()
        draw = next(i for i, a in enumerate(dealer) if a.tile == session.env.drawn_tile)
        state = session.replay_from_steps([{"0": draw}])
        result = session.model.evaluate_state(session.states[2], 2)
        self.assertEqual({c["idx"] for c in result["candidates"]}, {43, 45})
        after = _choose(session, state, "pass")
        summary = after["pending_round_summary"]
        self.assertEqual(bool(summary), result["greedy_idx"] == 43)
        note = summary["final_decision"] if summary else after["last_decision"]
        self.assertEqual(note["pick"]["mjai_type"], "none")
        self.assert_decisions(after, 0 if summary else 1, [note["grade"]])
