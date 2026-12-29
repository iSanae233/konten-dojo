"""Fixed-seed differential checks against physical RiichiEnv state, without models."""
from collections import Counter
import json
import random
import unittest

from riichienv import ActionType as AT, RiichiEnv
from riichienv.convert import tid_to_mjai

from backend.ai.satori_actions import resolve_legal
from backend.analysis.intent_analyzer import count_visible_tiles
from backend.analysis.public_replay import replay_public_world
from backend.engine.board_utils import reconstruct_kyoku_state, rotate_kyoku_state
from backend.engine.seat_history import public_history, visible_tile_counts
from backend.replay.recorded_actions import normalize_events


def _prefixes(seed):
    """Generate one hand. Prefer rare legal moves and vary calls and discards."""
    rng = random.Random(2847 + seed)
    env = RiichiEnv(seed=seed, game_mode="4p-red-half")
    obs = env.reset(oya=seed % 4)
    for step in range(175):
        events = env.mjai_log[1:]
        if not obs or env.done() or any(e["type"] in ("end_kyoku", "hora", "ryukyoku") for e in events):
            return
        yield step, env, obs, events
        choices = {}
        for seat, state in sorted(obs.items()):
            legal = state.legal_actions()
            rare = [a for a in legal if a.action_type in
                    (AT.RON, AT.TSUMO, AT.RIICHI, AT.KAKAN, AT.ANKAN, AT.DAIMINKAN)]
            calls = [a for a in legal if a.action_type in (AT.PON, AT.CHI)]
            ordinary = [a for a in legal if a.action_type in (AT.PASS, AT.DISCARD)]
            choices[seat] = rng.choice(rare or (calls if calls and rng.random() < .48 else ordinary) or legal)
        obs = env.step(choices)
    raise AssertionError(f"Hand did not finish within the step limit: seed={seed}")


def _move(action, obs):
    move = json.loads(action.to_mjai())
    if action.action_type == AT.DISCARD:
        move["tsumogiri"] = action.tile == obs.drawn_tile
    if "consumed" in move:
        move["consumed"].sort()
    return move


class GeneratedRoundTests(unittest.TestCase):
    # Include different dealers, open and closed kans, and a two-step riichi.
    seeds = (0, 1, 5, 10, 19, 26)

    def test_legal_moves_survive_reordered_menu_and_consumed_tiles(self):
        for seed in self.seeds:
            for step, _env, seats, _history in _prefixes(seed):
                for seat, obs in seats.items():
                    with self.subTest(seed=seed, step=step, seat=seat):
                        legal = obs.legal_actions()[::-1]
                        for action in legal:
                            expected = _move(action, obs)
                            request = dict(expected)
                            if "consumed" in request:
                                request["consumed"] = request["consumed"][::-1]
                            selected = resolve_legal(request, obs, legal=legal)
                            self.assertEqual(_move(selected, obs), expected)

    def test_reconstructed_and_public_views_match_native_state(self):
        for seed in self.seeds:
            for step, env, _, history in _prefixes(seed):
                with self.subTest(seed=seed, step=step):
                    events = normalize_events(history)
                    self.assertEqual(normalize_events(events), events)
                    snap = reconstruct_kyoku_state(events)
                    self.assertEqual(snap["live_left"], len(env.wall) - 14)
                    self.assertEqual(snap["scores"], env.scores())
                    self.assertEqual(snap["kyotaku"], env.riichi_sticks)
                    self.assertEqual(snap["riichi_declared"],
                                     [a or b for a, b in zip(env.riichi_declared, env.riichi_stage)])
                    hands = env.hands
                    for seat, hand in enumerate(hands):
                        self.assertCountEqual(snap["hands"][seat], map(tid_to_mjai, hand))
                    if step % 9 and not any(e["type"] in ("dora", "reach_accepted") for e in events[-2:]):
                        continue
                    # Claimed discards also appear in melds. Count by physical ID
                    # independently, adding indicators still inside the dead wall.
                    exposed = set(range(136)) - set(env.wall) - set(sum(hands, []))
                    exposed.update(env.dora_indicators)
                    for seat, hand in enumerate(hands):
                        history = public_history(events, seat)
                        self.assertEqual(public_history(history, seat), history)
                        view = rotate_kyoku_state(reconstruct_kyoku_state(history), seat)
                        self.assertCountEqual(view["human_hand"], map(tid_to_mjai, hand))
                        self.assertEqual(view["oya"], (env.oya - seat) % 4)
                        self.assertEqual(view["scores"], snap["scores"][seat:] + snap["scores"][:seat])
                        visible = exposed.union(hand)
                        self.assertEqual(visible_tile_counts(history, seat), Counter(map(tid_to_mjai, visible)))
                        kinds = Counter(t // 4 for t in visible)
                        self.assertEqual(count_visible_tiles(view), [kinds[k] for k in range(34)])

    def test_public_replay_accepts_valid_prefix_and_rejects_duplicate_or_swapped_draw(self):
        checked = 0
        for seed in self.seeds:
            for step, env, _, history in _prefixes(seed):
                if not step or step % 17 or history[-1]["type"] != "tsumo":
                    continue
                seat = history[-1]["actor"]
                with self.subTest(seed=seed, step=step):
                    replayed = replay_public_world(history, seat, random.Random(seed))
                    checked += 1
                    self.assertEqual(replayed.scores(), env.scores())
                    self.assertCountEqual(map(tid_to_mjai, replayed.hands[seat]), map(tid_to_mjai, env.hands[seat]))
                    for altered in (history + [history[-1]], history[:-2] + history[-2:][::-1]):
                        with self.assertRaises(ValueError):
                            replay_public_world(altered, seat, random.Random(seed))
        self.assertGreater(checked, 0)
