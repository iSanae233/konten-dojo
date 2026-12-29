"""Synthetic, in-memory logs and short rule-engine replays. No model or service."""
import gzip
import json
import random
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from riichienv import RiichiEnv

from backend.ai.satori_actions import resolve_actual, resolve_legal, tile136_to_mjai
from backend.replay import majsoul_bridge as bridge, review_paipu as review
from backend.replay.paipu_store import mistake_job
from tests.lesson_fixtures import native_cut
from tests.test_public_replay import _deal


def ms_event(kind, **data):
    return dict(type="Record" + kind, data=data)


def ms_round(tile, *events, hand=None):
    return dict(index=1, initialHands=[(hand or ["2m"]*13) + [tile]] + [["3p"]*13 for _ in range(3)],
                events=[ms_event("NewRound"), *events])


def convert(rd):
    return review._convert_majsoul({"rounds": [rd]})["rounds"][0]["events"]


def tenhou(draw, cut, result=None, hand=None):
    entry = [[0, 0, 0], [25000]*4, [11], [], hand or [12]*13, [draw], [cut]]
    for _ in range(3):
        entry.extend([[23]*13, [], []])
    entry.append(result or ["流局"])
    return entry


def json_events(entry):
    return review._convert_tenhou_json({"log": [entry]})["rounds"][0]["events"]


def xml_events(actions):
    hands = " ".join(f'hai{s}="{",".join(str(i) for i in range(s, 52, 4))}"' for s in range(4))
    raw = f'<mjloggm><INIT seed="0,0,0,1,2,54" oya="0" ten="250,250,250,250" {hands}/>{actions}</mjloggm>'
    return review.load_paipu_bytes(raw.encode())["rounds"][0]["events"]


def replay(events, idx, pov, mode="original"):
    return bridge.build_majsoul_replay_spec({"rounds": [dict(idx=1, events=events)]}, 1, idx, pov, mode)


class OriginTests(unittest.TestCase):
    def test_first_cut_replays_for_every_dealer_without_top_level_actions(self):
        for dealer in range(4):
            start, draw = _deal(oya=dealer)
            hands = start["tehais"]
            hands[dealer].append("0p")
            self.assertEqual(draw["pai"], "5pr")
            new = ms_event("NewRound", ju=dealer, doras=[start["dora_marker"]],
                           **{f"tiles{s}": h for s, h in enumerate(hands)})
            nxt = (dealer + 1) % 4
            events = convert(dict(index=1, events=[
                new, ms_event("DiscardTile", seat=dealer, tile="0p", moqie=False),
                ms_event("DealTile", seat=nxt, tile="5p")]))
            self.assertTrue(events[2]["tsumogiri"])
            self.assertIn(str(dealer), replay(events, 4, nxt)["steps"][0])

    def test_realistic_dealer_reach_replays_both_steps(self):
        slots = [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48, 52]
        ids = [0, 4, 8, 12, 16, 20, 24, 28, 32, 72, 73, 74, 76, 105]
        start, draw = _deal(fixed=zip(slots, ids))
        rd = ms_round(draw["pai"], ms_event("DiscardTile", tile="9s", isWliqi=True),
                      ms_event("DealTile", seat=1, tile="5p"))
        rd["initialHands"] = start["tehais"]
        rd["initialHands"][0].append(draw["pai"])
        rd["dorasStart"] = [start["dora_marker"]]
        events = convert(rd)
        self.assertEqual(len(replay(events, 3, 0)["steps"]), 1)
        self.assertEqual(len(replay(events, 5, 1)["steps"]), 2)
        events[3]["tsumogiri"] = False
        self.assertEqual(len(replay(events, 5, 1)["steps"]), 2)

    def test_dealer_unique_duplicate_red_and_reverse(self):
        for draw, held, cut, flag, expected in [
            ("9s", "1s", "9s", False, True), ("9s", "9s", "9s", False, False),
            ("9s", "9s", "9s", True, True), ("5m", "0m", "5m", False, True),
            ("0m", "5m", "0m", False, True), ("5m", "0m", "0m", True, False),
        ]:
            with self.subTest(draw=draw, held=held, flag=flag):
                ev = ms_event("DiscardTile", seat=0, tile=cut, moqie=flag)
                events = convert(ms_round(draw, ev, hand=["2p"]*12 + [held]))
                self.assertEqual(len(events[0]["tehais"][0]), 13)
                self.assertIs(events[2]["tsumogiri"], expected)

    def test_double_reach_and_declaration_ron(self):
        for key in ("isWliqi", "is_wliqi"):
            cut = ms_event("DiscardTile", seat=0, tile="9s", **{key:True})
            events = convert(ms_round("9s", cut, ms_event("DealTile", seat=1, tile="3s")))
            self.assertEqual([e["type"] for e in events[2:6]], ["reach", "dahai", "reach_accepted", "tsumo"])
            self.assertTrue(events[3]["tsumogiri"])
            won = convert(ms_round("9s", cut, ms_event("Hule", hules=[dict(seat=1)])))
            self.assertEqual((won[4]["type"], won[4]["target"]), ("hora", 0))
            triple = convert(ms_round("9s", cut, ms_event("LiuJu", type=5)))
            self.assertEqual(triple[4]["reason"], "ron3")

    def test_kan_uses_held_tiles_and_keeps_unrelated_draw(self):
        events = convert(ms_round("7s", ms_event("AnGangAddGang", tiles="2p"),
                                  ms_event("DealTile", tile="7s"), ms_event("DiscardTile", tile="7s"),
                                  hand=["2p"]*4 + ["2m"]*9))
        self.assertFalse(events[4]["tsumogiri"])
        events = convert(ms_round("9s", ms_event("DiscardTile", tile="9s"),
                                  ms_event("ChiPengGang", seat=1, tiles=["7s", "8s", "9s"]),
                                  ms_event("DiscardTile", seat=1, tile="3p", moqie=True)))
        self.assertEqual(events[3]["consumed"], ["7s", "8s"])
        self.assertFalse(events[4]["tsumogiri"])

    def test_call_then_kan_tracks_consumed_tiles_and_draw(self):
        rd = ms_round("5m", ms_event("DiscardTile", tile="5m"),
                      ms_event("ChiPengGang", seat=1, tiles=["5m"]*3, froms=[0, 1, 1]),
                      ms_event("DiscardTile", seat=1, tile="3p", moqie=True),
                      ms_event("DealTile", seat=1, tile="0m"),
                      ms_event("AnGangAddGang", seat=1, tiles="0m"),
                      ms_event("DealTile", seat=1, tile="6s"),
                      ms_event("DiscardTile", seat=1, tile="6s"))
        rd["events"][2]["data"]["type"] = 1
        rd["events"][5]["data"]["type"] = 2
        rd["initialHands"][1][:2] = ["5m", "5m"]
        events = convert(rd)
        self.assertFalse(events[4]["tsumogiri"])
        self.assertEqual(events[6], dict(type="kakan", actor=1, pai="5mr", consumed=["5m"]*3))
        self.assertTrue(events[8]["tsumogiri"])
        events = convert(ms_round("0p", ms_event("AnGangAddGang", tiles="5p"),
                                  ms_event("DealTile", tile="5s"), ms_event("DiscardTile", tile="5s"),
                                  hand=["5p"]*3 + ["2m"]*10))
        self.assertCountEqual(events[2]["consumed"], ["5p"]*3 + ["5pr"])
        self.assertTrue(events[4]["tsumogiri"])

    def test_round_walls_preamble_and_abort_reasons(self):
        rounds = [dict(index=0, initialHands=[[], [], [], []], events=[])]
        for i in range(1, 6):
            rounds.append(dict(ms_round("9s", ms_event("LiuJu", type=i, seat=0)), index=i))
        rounds[2]["events"][0]["data"]["paishan"] = "local"
        rounds[3]["paishan"] = "direct"
        actions = [ms_event("NewRound", paishan=str(i)) for i in range(1, 6)]
        out = review._convert_majsoul(dict(rounds=rounds, actions=actions))["rounds"]
        self.assertEqual([r["paishan"] for r in out], ["1", "local", "direct", "4", "5"])
        self.assertEqual([r["events"][-2]["reason"] for r in out], ["yao9", "kaze4", "kan4", "reach4", "ron3"])
        out = review._convert_majsoul(dict(rounds=[dict(rounds[2], index=0)]))["rounds"]
        self.assertEqual((out[0]["idx"], out[0]["paishan"]), (0, "local"))

    def test_compressed_and_bom_replays_are_decoded_once(self):
        raw = json.dumps(dict(name=["A", "B", "C", "D"], log=[tenhou(52, 60)])).encode()
        expected = review.load_paipu_bytes(raw)
        for payload in (raw, b"\xef\xbb\xbf" + raw):
            compressed = gzip.compress(payload)
            self.assertEqual(review.detect_paipu_format(compressed), "tenhou_json")
            with patch.object(json, "loads", wraps=json.loads) as parse, \
                    patch.object(gzip, "decompress", wraps=gzip.decompress) as unpack:
                self.assertEqual(review.load_paipu_bytes(compressed), expected)
                parse.assert_called_once()
                unpack.assert_called_once()
        xml = gzip.compress(b"<mjloggm></mjloggm>")
        with patch.object(gzip, "decompress", wraps=gzip.decompress) as unpack:
            self.assertEqual(review.load_paipu_bytes(xml)["source"], "tenhou")
            unpack.assert_called_once()
        self.assertEqual(review.detect_paipu_format(xml[:5]), "unknown")

    def test_explicit_dealer_draw_can_be_inside_sorted_hand(self):
        for dealer in range(4):
            start, draw = _deal(oya=dealer)
            cut = dict(type="dahai", actor=dealer, pai=draw["pai"], tsumogiri=False)
            full = deepcopy(start)
            full["tehais"][dealer].insert(6, draw["pai"])
            events = [full, draw, cut]
            original = deepcopy(events)
            rd = review._convert_dojo_mjai(dict(rounds=[dict(events=events)]))["rounds"][0]
            self.assertEqual(review._review_round(rd)["events"][0], start)
            self.assertTrue(rd["events"][2]["tsumogiri"])
            self.assertEqual(events, original)
            expected = replay([start, draw, cut], 2, dealer)["init_state"]["wall"]
            self.assertEqual(replay(rd["events"], 2, dealer)["init_state"]["wall"], expected)

            ms = dict(index=1, ju=dealer, initialHands=full["tehais"], dorasStart=[start["dora_marker"]],
                      events=[ms_event("NewRound"), ms_event("DealTile", seat=dealer, tile="0p"),
                              ms_event("DiscardTile", seat=dealer, tile="0p", moqie=False)])
            converted = convert(ms)
            self.assertEqual(converted[0]["tehais"], start["tehais"])
            self.assertEqual([e for e in converted if e["type"] == "tsumo"], [draw])
            self.assertEqual(converted[3], dict(cut, tsumogiri=True))
            self.assertEqual(replay(converted, 3, dealer)["init_state"]["wall"], expected)

    def test_dealer_draw_must_match_tile_color(self):
        start, draw = _deal()
        self.assertEqual(draw["pai"], "5pr")
        start["tehais"][0].append("5p")
        with self.assertRaisesRegex(ValueError, "庄家首摸"):
            review._convert_dojo_mjai(dict(rounds=[dict(events=[start, draw])]))

    def test_review_dealer_draw_keeps_source_positions_across_rounds(self):
        start, draw = _deal(oya=2)
        cut = dict(type="dahai", actor=2, pai=draw["pai"], tsumogiri=True)
        embedded = deepcopy(start)
        embedded["tehais"][2].append(draw["pai"])
        logs = [[embedded, cut], [embedded, draw, cut], [start, draw, cut],
                [embedded, dict(cut, action_id=999)]]
        game = review._convert_dojo_mjai(dict(rounds=[dict(events=events) for events in logs]))
        original = deepcopy(game)
        rows = [native_cut("1m"), native_cut(draw["pai"], -20, drawn=True)]
        model = Mock()
        model.review_hanchan.return_value = {
            2: [dict(metadata=dict(event=3*i + 1), actions=rows) for i in range(len(logs))]}
        report = review.evaluate_game(game, 2, model)
        self.assertEqual(model.review_hanchan.call_args.args[0][:9], [start, draw, cut]*3)
        self.assertEqual(report["decisions"], 3)
        self.assertEqual([r["bad_moves"][0]["ev_idx"] for r in report["rounds"][:3]], [1, 2, 2])
        self.assertEqual([(u["round_idx"], u["ev_idx"]) for u in report["unscored"]], [(4, 1)])
        self.assertEqual([r["luck_factors"]["draw_count"] for r in report["rounds"]], [1]*4)
        self.assertEqual(game, original)

    def test_tenhou_json_explicit_draw_reach_and_red(self):
        for number, tile in [(51, "5mr"), (52, "5pr"), (53, "5sr"), (19, "9m")]:
            for cut in (60, number, "r60", f"r{number}"):
                events = json_events(tenhou(number, cut))
                event = next(e for e in events if e["type"] == "dahai")
                self.assertEqual((event["pai"], event["tsumogiri"]), (tile, True))
        self.assertFalse(json_events(tenhou(12, 12))[2]["tsumogiri"])
        self.assertTrue(json_events(tenhou(15, 15, hand=[51]+[12]*12))[2]["tsumogiri"])
        entry = tenhou(13, 13)
        entry[8:10] = [["c131112"], [23]]
        self.assertFalse(json_events(entry)[4]["tsumogiri"])
        entry = tenhou(13, 13)
        entry[8:10] = [["m13131313", 53], [0, 53]]
        self.assertTrue(json_events(entry)[5]["tsumogiri"])
        entry = tenhou(51, "151515a51", hand=[15]*3 + [12]*10)
        entry[5].append(52)
        entry[6].append(52)
        self.assertTrue(json_events(entry)[4]["tsumogiri"])
        self.assertEqual(json_events(tenhou(19, "r19", ["四家立直"]))[4]["type"], "reach_accepted")
        self.assertEqual(json_events(tenhou(19, "r19", ["三家和了"]))[4]["type"], "ryukyoku")

    def test_nine_terminals_only_scores_an_actual_self_decision(self):
        entry = tenhou(19, 60, ["九種九牌"])
        entry[6] = []
        events = json_events(entry)
        self.assertEqual((events[2]["reason"], events[2]["actor"]), ("yao9", 0))
        special = dict(idx=44, action_id=679, q=0., relative_pt=0., label="九种九牌",
                       mjai=dict(type="ryukyoku"))
        rows = dict(actions=[special, native_cut("9m", -1, drawn=True)])
        rd = dict(idx=1, events=events)
        self.assertEqual(review._score_decision(rd, 1, 0, 1, rows)["actual_idx"], 44)
        for reason in ("kaze4", "kan4", "reach4", "ron3"):
            events[2]["reason"] = reason
            self.assertIsNone(review._score_decision(rd, 1, 0, 1, rows))

    def test_target_nine_terminals_clears_pending_reactions_only_for_own_turn(self):
        # The next player also has a legal pon. In an old log with the
        # automatic draw omitted, stopping on that reaction is the wrong turn.
        slots = [52, 4, 5, 6, 7, 20, 21, 22, 23, 36, 37, 38, 39, 49]
        ids = [4, 5, 6, 0, 32, 36, 68, 72, 104, 108, 112, 116, 120, 124]
        events = _deal(fixed=zip(slots, ids)) + [
            dict(type="dahai", actor=0, pai="2m", tsumogiri=True),
            dict(type="ryukyoku", reason="yao9", actor=1)]
        self.assertEqual(len(replay(events, 3, 1)["steps"]), 2)
        events[-1] = dict(type="ryukyoku", reason="kaze4")
        self.assertEqual(len(replay(events, 3, 1)["steps"]), 1)

    def test_xml_uses_physical_copy_and_marks_only_nine_terminals(self):
        self.assertFalse(xml_events("<T1/><D0/>")[2]["tsumogiri"])
        self.assertTrue(xml_events("<T1/><d1/>")[2]["tsumogiri"])
        events = xml_events('<T53/><D0/><N who="1" m="167"/><E13/>')
        self.assertEqual(events[3]["type"], "chi")
        self.assertFalse(events[4]["tsumogiri"])
        for tid in (17, 16):
            events = xml_events(f'<T17/><REACH who="0" step="1"/><D{tid}/>')
            self.assertEqual(events[3]["tsumogiri"], tid == 17)
        events = xml_events('<T53/><N who="0" m="0"/><T135/><D135/>')
        self.assertTrue(events[4]["tsumogiri"])
        events = xml_events('<T53/><RYUUKYOKU type="yao9"/>')
        self.assertEqual((events[2]["reason"], events[2]["actor"]), ("yao9", 0))
        self.assertNotIn("actor", xml_events('<T53/><D53/><RYUUKYOKU type="kaze4"/>')[3])

    def test_legacy_dojo_and_saved_set_repair_without_mutation(self):
        events = _deal() + [dict(type="dahai", actor=0, pai="5pr", tsumogiri=False)]
        payload = dict(format="dojo_mjai", rounds=[dict(idx=1, events=events)])
        game = review.load_paipu_bytes(json.dumps(payload).encode())
        self.assertTrue(game["rounds"][0]["events"][2]["tsumogiri"])
        payload.update(kind="mistake_set", model_tag=review.MODEL_TAG, items=[dict(round_idx=1,ev_idx=2)],
                       pov_seat=0, source="dojo", room="", player_name="", is_hanchan=True,
                       wall_mode="original", wall_provenance="reconstructed")
        self.assertTrue(mistake_job(payload)["game"]["rounds"][0]["events"][2]["tsumogiri"])
        self.assertFalse(events[2]["tsumogiri"])

    def test_old_record_replay_and_scoring_keep_native_contract_strict(self):
        events = _deal()
        cut = dict(type="dahai", actor=0, pai="5pr", tsumogiri=False)
        obs = RiichiEnv(game_mode="4p-red-half", seed=0).reset(wall=list(range(136)))[0]
        with self.assertRaises(ValueError):
            resolve_legal(cut, obs)
        self.assertEqual(bridge._find_action_idx_for_ev(obs, cut)[1].tile, obs.drawn_tile)
        self.assertIsNone(bridge._find_action_idx_for_ev(obs, dict(cut,pai="5p")))
        spec = replay(events + [cut, dict(type="tsumo", actor=1, pai="5p")], 4, 1)
        self.assertTrue(spec["steps"])
        for reach in (False, True):
            rows = [native_cut("1m"), native_cut("5pr", -1, reach=reach, drawn=True)]
            with self.assertRaises(ValueError):
                resolve_actual(cut, rows)
            evs = events + ([dict(type="reach", actor=0)] if reach else []) + [cut]
            result = review._score_decision(dict(idx=1,events=evs),1,0,1,dict(actions=rows))
            self.assertEqual(result["actual_id"], rows[1]["action_id"])
            self.assertEqual(result["ev_idx"], 2)

    def test_ambiguous_origins_and_explicit_ids_never_guessed(self):
        wall = list(range(136))
        wall[0], wall[52] = 52, 0
        obs = RiichiEnv(game_mode="4p-red-half", seed=0).reset(wall=wall)[0]
        cut = dict(type="dahai", actor=0, pai="1m")
        self.assertIsNone(bridge._find_action_idx_for_ev(obs, cut))
        rows = [native_cut("1m", drawn=d) for d in (False, True)]
        with self.assertRaises(ValueError):
            resolve_actual(cut, rows, recorded=True)
        for drawn in (False, True):
            event = dict(cut, tsumogiri=drawn)
            self.assertEqual(bridge._find_action_idx_for_ev(obs, event)[1].tile == obs.drawn_tile, drawn)
            self.assertIs(resolve_actual(event, rows, recorded=True), rows[int(drawn)])
        with self.assertRaises(ValueError):
            resolve_actual(dict(cut, tsumogiri=False, action_id=2), rows, recorded=True)

    def test_synthetic_wall_implicit_draw_and_kan_random_boundary(self):
        events = _deal()
        implicit = deepcopy(events[:1])
        implicit[0]["tehais"][0].append(events[1]["pai"])
        for log in (implicit, implicit + events[1:]):
            wall = bridge._synthesize_wall_from_events(dict(events=log))
            self.assertEqual(tile136_to_mjai(wall[52]), "5pr")
            self.assertEqual(len(set(wall)), 136)
        events += [dict(type="ankan", actor=0, consumed=["1m"]*4),
                   dict(type="dora", dora_marker="C"), dict(type="tsumo", actor=0, pai="C")]
        original = replay(events, len(events), 0)["init_state"]["wall"]
        with patch.object(random, "shuffle", lambda a: a.reverse()):
            shuffled = replay(events, len(events), 0, "random")["init_state"]["wall"]
        self.assertEqual(shuffled, original[:53] + original[53:121][::-1] + original[121:])
        for tile, copies in (("5mr", 1), ("5m", 3)):
            used = set()
            for _ in range(copies):
                bridge._mjai_to_tid(tile, used)
            with self.assertRaises(ValueError):
                bridge._mjai_to_tid(tile, used)
