"""
Bridge between Majsoul paipu JSON and RiichiEnv unified replay specs (`init_state.wall` + `steps`).

Enables:
  - Play 1: Importing Majsoul mistakes into 何切 (single turn or full-game mistake queue)
  - Play 2: Taking over any Majsoul turn in 全局 with either exact original wall or randomized remaining wall
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import riichienv
from riichienv import ActionType

from backend.ai.satori_actions import resolve_legal
from backend.engine.board_utils import find_legal_idx
from backend.replay.review_paipu import is_hanchan, load_paipu_bytes
from backend.replay.recorded_actions import nine_terminals, split_dealer_hand


def paishan_to_wall_ids(ps_str: str) -> List[int]:
    """Convert a 272-char Majsoul `paishan` string into 136 unique riichienv tile IDs (0..135)."""
    if not ps_str or len(ps_str) != 272:
        raise ValueError(f"无效的雀魂牌山数据（长度 {len(ps_str or '')}，期望 272）")
    used = set()
    suit_base = {"m": 0, "p": 36, "s": 72, "z": 108}
    out: List[int] = []
    for i in range(0, 272, 2):
        t = ps_str[i : i + 2]
        num, suit = int(t[0]), t[1]
        if num == 0:
            tid = suit_base[suit] + 16  # red 5 -> offset 0 of tile 5 (16, 52, 88)
            if tid in used:
                raise ValueError(f"牌山中存在重复赤宝牌：{t}")
            used.add(tid)
            out.append(tid)
        else:
            base = suit_base[suit] + (num - 1) * 4
            start_off = 1 if (num == 5 and suit in "mps") else 0
            picked = None
            for off in range(start_off, 4):
                if (base + off) not in used:
                    picked = base + off
                    break
            if picked is None:
                raise ValueError(f"牌山中牌数超限：{t}")
            used.add(picked)
            out.append(picked)
    return out


def _find_pass_idx(obs) -> Optional[Tuple[int, Any]]:
    for idx, a in enumerate(obs.legal_actions()):
        if a.action_type == ActionType.PASS:
            return idx, a
    return None


def _is_reaction_phase(obs_map: dict) -> bool:
    return bool(obs_map) and all(_find_pass_idx(o) is not None for o in obs_map.values())


def _find_action_idx_for_ev(obs, ev: dict) -> Optional[Tuple[int, Any]]:
    try:
        action = resolve_legal(ev, obs)
    except ValueError:
        if ev["type"] != "dahai" or "tsumogiri" not in ev or "action_id" in ev:
            return None
        # resolve_legal collapses identical physical copies, but rejects
        # ambiguous hand/draw pairs even when the origin is omitted.
        try:
            action = resolve_legal({k: v for k, v in ev.items() if k != "tsumogiri"}, obs)
        except ValueError:
            return None
    return find_legal_idx(obs, action), action


def _mjai_to_tid(pai: str, used: set) -> int:
    suit_base = {"m": 0, "p": 36, "s": 72}
    z_map = {"E": 108, "S": 112, "W": 116, "N": 120, "P": 124, "F": 128, "C": 132}
    if pai in z_map:
        base = z_map[pai]
        for off in range(4):
            if (base + off) not in used:
                used.add(base + off)
                return base + off
        raise ValueError(f"字牌数量超限：{pai}")
    if pai.endswith("r"):
        tid = suit_base[pai[1]] + 16
        if tid not in used:
            used.add(tid)
            return tid
        raise ValueError(f"牌山中存在重复赤宝牌：{pai}")
    num, suit = int(pai[0]), pai[1]
    base = suit_base[suit] + (num - 1) * 4
    start_off = 1 if (num == 5 and suit in "mps") else 0
    for off in range(start_off, 4):
        if (base + off) not in used:
            used.add(base + off)
            return base + off
    raise ValueError(f"数牌数量超限：{pai}")


def _first_int(*values) -> int:
    return next((int(value) for value in values if value is not None), 0)


def _synthesize_wall_from_events(rd: dict) -> List[int]:
    """Synthesize a valid 136-tile riichienv wall from Tenhou/MJAI round events (when raw paishan is absent)."""
    evs = rd.get("events") or []
    if not evs or evs[0].get("type") != "start_kyoku":
        raise ValueError("该牌谱缺少开局事件，无法还原盘面")
    sk = evs[0]
    oya = _first_int(rd.get("oya"), sk.get("oya"))
    tehais = sk.get("tehais") or [[], [], [], []]
    implicit_draw = None
    if len(tehais[oya]) == 14:
        tehais = list(tehais)
        tehais[oya], implicit_draw = split_dealer_hand(tehais[oya], evs, oya)
    wall: List[Optional[int]] = [None] * 136
    used: set = set()

    # Deal order: 3 rounds x 4 tiles (0..47) + 1 round x 1 tile (48..51)
    for rel in range(4):
        seat = (oya + rel) % 4
        hand = list(tehais[seat])
        if len(hand) < 13:
            raise ValueError(f"座位 {seat} 起手牌不足 13 张")
        slots = [r * 16 + rel * 4 + j for r in range(3) for j in range(4)] + [48 + rel]
        for slot, pai in zip(slots, hand[:13]):
            wall[slot] = _mjai_to_tid(pai, used)

    # Dora indicators: wall[131], wall[129], wall[127], wall[125], wall[123]
    dora_slots = [131, 129, 127, 125, 123]
    dora_idx = 0
    dm0 = sk.get("dora_marker")
    if dm0:
        wall[dora_slots[dora_idx]] = _mjai_to_tid(dm0, used)
        dora_idx += 1

    # Some MJAI producers include the dealer draw in the starting hand,
    # sometimes also repeating it as an explicit tsumo.
    draw_cursor = 52
    if implicit_draw is not None:
        wall[52] = _mjai_to_tid(implicit_draw, used)
        draw_cursor += 1
    rinshan_cursor = 135
    after_kan = False
    for ev in evs[1:]:
        et = ev.get("type")
        if et == "dora" and dora_idx < len(dora_slots):
            dm = ev.get("dora_marker")
            if dm:
                wall[dora_slots[dora_idx]] = _mjai_to_tid(dm, used)
                dora_idx += 1
        elif et in ("ankan", "kakan", "daiminkan"):
            after_kan = True
        elif et == "tsumo":
            pai = ev.get("pai")
            if rinshan_cursor - draw_cursor < 14:
                raise ValueError("牌山摸牌数量超限")
            if after_kan:
                if rinshan_cursor < 132:
                    raise ValueError("岭上摸牌数量超限")
                slot = rinshan_cursor
                rinshan_cursor -= 1
                after_kan = False
            else:
                slot = draw_cursor
                draw_cursor += 1
            if pai and pai != "?":
                wall[slot] = _mjai_to_tid(pai, used)

    rem = [t for t in range(136) if t not in used]
    rng = random.Random(int(rd.get("idx", 0)) * 1009 + 42)
    rng.shuffle(rem)
    ri = 0
    for i in range(136):
        if wall[i] is None:
            wall[i] = rem[ri]
            ri += 1
    return wall  # type: ignore[return-value]


def build_majsoul_replay_spec(
    game_or_bytes: Any,
    round_idx: int,
    ev_idx: int,
    pov_seat: int,
    wall_mode: str = "original",
    game_mode: Optional[str] = None,
) -> dict:
    """Build a unified Dojo replay spec (`seed`, `game_mode`, `pov_seat`, `init_state`, `steps`)
    for a specific Majsoul round and exact MJAI event index `ev_idx`.

    - `wall_mode == "original"`: keeps the exact 136-tile Majsoul wall.
    - `wall_mode == "random"`: keeps all already-dealt/drawn tiles and dora/dead wall fixed,
      and shuffles the remaining unseen live wall tiles.
    """
    game = load_paipu_bytes(game_or_bytes) if isinstance(game_or_bytes, (bytes, bytearray)) else game_or_bytes
    rounds = game.get("rounds") or []
    rd = None
    for r in rounds:
        if int(r.get("idx", -1)) == int(round_idx):
            rd = r
            break
    if rd is None and 0 <= int(round_idx) < len(rounds):
        rd = rounds[int(round_idx)]
    if rd is None:
        raise ValueError(f"未找到指定小局（round_idx={round_idx}）")

    ps_str = rd.get("paishan") or ""
    if ps_str:
        wall = paishan_to_wall_ids(ps_str)
    else:
        wall = _synthesize_wall_from_events(rd)
    evs = rd.get("events") or []
    sk = evs[0] if evs else {}
    oya = _first_int(rd.get("oya"), sk.get("oya"))
    wind = {"E": 0, "S": 1, "W": 2, "N": 3}.get(sk.get("bakaze"))
    round_wind = _first_int(rd.get("round_wind"), rd.get("chang"), wind)
    scores = list(map(int, rd.get("scores_start") or sk.get("scores") or [25000]*4))
    honba = _first_int(rd.get("honba"), rd.get("ben"), sk.get("honba"))
    kyotaku = _first_int(rd.get("kyotaku"), rd.get("liqibang"), sk.get("kyotaku"))
    pov = int(pov_seat) % 4

    mode = "4p-red-half" if is_hanchan(game) else "4p-red-east"
    if game_mode in ("4p-red-half", "4p-red-east"):
        mode = game_mode
    env = riichienv.RiichiEnv(game_mode=mode, seed=0)
    obs_map = env.reset(
        oya=oya,
        wall=wall,
        round_wind=round_wind,
        scores=scores,
        honba=honba,
        kyotaku=kyotaku,
    )

    stop_idx = max(1, min(int(ev_idx), len(evs)))
    steps: List[Dict[str, int]] = []

    def _step_pass_all():
        nonlocal obs_map
        sr: Dict[str, int] = {}
        acts = {}
        for p, o in obs_map.items():
            res = _find_pass_idx(o)
            if res is None:
                return False
            sr[str(p)] = res[0]
            acts[p] = res[1]
        steps.append(sr)
        obs_map = env.step(acts)
        return True

    for i in range(1, stop_idx):
        ev = evs[i]
        et = ev["type"]
        if et == "tsumo":
            if _is_reaction_phase(obs_map):
                _step_pass_all()
            continue
        if et in ("reach_accepted", "dora", "none", "end_kyoku", "ryukyoku"):
            continue
        if et == "hora":
            break

        actor = int(ev.get("actor", -1))
        if et in ("dahai", "reach", "ankan", "kakan") and _is_reaction_phase(obs_map):
            _step_pass_all()

        if actor not in obs_map:
            raise ValueError(f"回放到第 {i} 步（{et}）时座位 {actor} 不在可操作状态")

        found = _find_action_idx_for_ev(obs_map[actor], ev)
        if found is None:
            raise ValueError(f"回放到第 {i} 步（{et}）时未匹配到合法动作")

        sr: Dict[str, int] = {str(actor): found[0]}
        acts = {actor: found[1]}
        for p, o in obs_map.items():
            if p != actor:
                pa = _find_pass_idx(o)
                if pa is not None:
                    sr[str(p)] = pa[0]
                    acts[p] = pa[1]
        steps.append(sr)
        obs_map = env.step(acts)

    # If the target event at stop_idx is a self-turn decision (dahai/reach/ankan/kakan),
    # make sure any skipped reaction phase right before it is cleared so `pov` is active!
    if stop_idx < len(evs):
        target_ev = evs[stop_idx]
        kind = target_ev.get("type")
        own_turn = kind in ("dahai", "reach", "ankan", "kakan") and target_ev.get("actor") == pov
        if kind == "ryukyoku" and target_ev.get("actor", pov) == pov:
            own_turn = nine_terminals(evs, stop_idx)
        if own_turn and _is_reaction_phase(obs_map):
            _step_pass_all()

    if pov not in obs_map:
        raise ValueError("还原到目标巡时，目标视角当前不可操作")

    final_wall = list(wall)
    if wall_mode == "random":
        # The engine draws from both ends. Each rinshan draw moves the
        # live/dead boundary back one slot. A pass may itself trigger a draw.
        unseen_start = 136 - len(env.wall) - env.rinshan_draw_count
        live_end = 122 - env.rinshan_draw_count
        if unseen_start < live_end - 1:
            tail = final_wall[unseen_start:live_end]
            random.shuffle(tail)
            final_wall[unseen_start:live_end] = tail

    init_state = {
        "oya": oya,
        "round_wind": round_wind,
        "scores": scores,
        "honba": honba,
        "kyotaku": kyotaku,
        "wall": final_wall,
    }
    return {
        "seed": 0,
        "game_mode": mode,
        "pov_seat": pov,
        "init_state": init_state,
        "steps": steps,
        "meta": {
            "source": game.get("source", "majsoul"),
            "wall_provenance": "original" if ps_str else "reconstructed",
            "is_hanchan": mode == "4p-red-half",
            "room": game.get("room") or "雀魂",
            "round_idx": rd.get("idx"),
            "round_label": rd.get("label") or "",
            "ev_idx": stop_idx,
            "wall_mode": wall_mode,
        },
    }
