#!/usr/bin/env python3
"""
魂天道场 · Satori 3.1 牌谱全自动复盘引擎 (review_paipu.py)

支持格式：
  1. 雀魂牌谱 JSON (魂天道场油猴脚本导出)
  2. 天凤牌谱 JSON (tenhou.net/6 格式)
  3. 天凤牌谱 XML / .mjlog (<mjloggm> 格式，支持 gzip 压缩)

特性：
  - 自动识别本家视角，无需手动选人
  - 统一复用魂天道场「操作分 + 运气分」评分体系
  - 为本地服务 `/api/review_all_seats` 提供四家总览与逐局恶手明细

用法：
  python -m backend.replay.review_paipu <牌谱路径> [--seat 0]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import List, Optional, Tuple


from backend.ai.satori_state import TurnCounter
from backend.ai.satori_scoring import decision_eligible, weighted_loss
from backend.ai.satori_actions import menu_label
from backend.replay.recorded_actions import nine_terminals, normalize_events, split_dealer_hand
from backend.engine.board_utils import (
    aggregate_game_luck,
    compute_kyoku_luck,
    compute_macro_play_bonus,
    compute_play_score,
    aggregate_play_score,
    menu_weight,
    LUCK_VERSION,
)
from backend.ai.satori_identity import MODEL_TAG
from backend.ai.satori_engine import (
    resolve_actual,
    SatoriModel,
    grade_q,
    TILE_NAMES_37,
    tile136_to_mjai,
)

# =====================================================================
# 1. Tile & Format Normalization (Majsoul + Tenhou JSON + Tenhou .mjlog)
# =====================================================================
Z_MAP = {"1z": "E", "2z": "S", "3z": "W", "4z": "N", "5z": "P", "6z": "F", "7z": "C"}
WIND_CN = ["东", "南", "西", "北"]


def ms_to_mjai(t: str) -> str:
    t = str(t).strip()
    if t in Z_MAP:
        return Z_MAP[t]
    if t == "0m":
        return "5mr"
    if t == "0p":
        return "5pr"
    if t == "0s":
        return "5sr"
    return t


def tenhou_int_to_mjai(n: int) -> str:
    if n == 51:
        return "5mr"
    if n == 52:
        return "5pr"
    if n == 53:
        return "5sr"
    if 11 <= n <= 19:
        return f"{n - 10}m"
    if 21 <= n <= 29:
        return f"{n - 20}p"
    if 31 <= n <= 39:
        return f"{n - 30}s"
    z_names = ["E", "S", "W", "N", "P", "F", "C"]
    if 41 <= n <= 47:
        return z_names[n - 41]
    raise ValueError(f"未知天凤牌编码：{n}")


def mjai_to_idx37(t: str) -> int:
    return TILE_NAMES_37.index(t)


def tile_rank(t: str) -> int:
    if t in ("5mr", "5pr", "5sr"):
        return 5
    return int(t[0])


def chi_action_idx(pai: str, consumed: List[str]) -> int:
    p = tile_rank(pai)
    cs = sorted(tile_rank(x) for x in consumed)
    if p < cs[0]:
        return 38
    if p > cs[1]:
        return 40
    return 39


def round_label(chang: int, ju: int, ben: int) -> str:
    w = WIND_CN[chang % 4]
    base = f"{w}{ju + 1}局"
    return f"{base}·{ben}本" if ben > 0 else base


def _parse_paipu(raw_bytes: bytes):
    """Keep the decoded payload so importing never unpacks or parses it twice."""
    if raw_bytes[:2] == b"\x1f\x8b":
        try:
            raw_bytes = gzip.decompress(raw_bytes)
        except (OSError, EOFError, zlib.error):
            return "unknown", None
    prefix = raw_bytes.removeprefix(b"\xef\xbb\xbf").lstrip()
    if prefix.startswith(b"<mjloggm") or (b"<mjloggm" in prefix[:300] and b"<INIT " in prefix):
        return "tenhou_xml", raw_bytes
    if prefix.startswith(b"{"):
        try:
            obj = json.loads(prefix)
        except (ValueError, RecursionError):
            return "unknown", None
        if obj.get("format") == "dojo_mjai" and isinstance(obj.get("rounds"), list):
            return "dojo_mjai", obj
        if "rounds" in obj and ("head" in obj or "uuid" in obj):
            return "majsoul", obj
        if isinstance(obj.get("log"), list) and "name" in obj:
            return "tenhou_json", obj
    return "unknown", None


def detect_paipu_format(raw_bytes: bytes) -> str:
    """Return 'dojo_mjai', 'majsoul', 'tenhou_json', 'tenhou_xml', or 'unknown'."""
    return _parse_paipu(raw_bytes)[0]


# =====================================================================
# 2. Unified MJAI Event Stream Converters
# =====================================================================
def is_hanchan(data, label=None, default=True):
    if isinstance(data.get("is_hanchan"), bool):
        return data["is_hanchan"]
    if data.get("game_mode") in ("4p-red-half", "4p-red-east"):
        return data["game_mode"] == "4p-red-half"
    if label is None:
        label = data.get("room") or data.get("game_mode") or ""
    if re.search("半[庄荘]|南[风風]", str(label)):
        return True
    if re.search("[东東][风風]|四麻[东東]", str(label)):
        return False
    return default


def _convert_majsoul(data: dict) -> dict:
    head = data.get("head") or {}
    players = [p.get("nickname") or f"席{i}" for i, p in enumerate(head.get("players") or [])]
    while len(players) < 4:
        players.append(f"席{len(players)}")

    pov_seat = 0
    acc_id = head.get("accountId") or head.get("account_id")
    if acc_id is not None:
        for p in head.get("players") or []:
            if p.get("accountId") == acc_id or p.get("account_id") == acc_id:
                pov_seat = int(p.get("seat", 0))
                break

    final_scores = [25000, 25000, 25000, 25000]
    for fr in head.get("finalResults") or []:
        s = int(fr.get("seat", 0))
        if 0 <= s < 4:
            final_scores[s] = int(fr.get("partPoint1", 25000))

    starts = [
        a.get("data") or {}
        for a in (data.get("actions") or [])
        if a.get("type") == "RecordNewRound"
    ]
    rounds_out = []
    # The exporter can include an index-0 preamble. Some older exports
    # instead number real hands from zero. Count only actual round starts.
    rounds = [r for r in data.get("rounds") or [] if any(r.get("initialHands") or [])
              or any(e.get("type") == "RecordNewRound" for e in r.get("events") or [])
              or int(r.get("index", 0)) != 0]
    for pos, rd in enumerate(rounds):
        ridx = int(rd.get("index", pos + 1))
        local = next((e.get("data") or {} for e in rd.get("events") or []
                      if e.get("type") == "RecordNewRound"), {})
        fallback = starts[pos] if len(starts) == len(rounds) else {}
        if any(k in fallback and int(fallback[k]) != int(rd.get(k, local.get(k, fallback[k])))
               for k in ("chang", "ju", "ben")):
            fallback = {}
        start = {**fallback, **local}
        ps_str = rd.get("paishan") or local.get("paishan") or fallback.get("paishan", "")
        chang, ju, ben, liqibang = (int(rd.get(k, start.get(k, 0))) for k in ("chang", "ju", "ben", "liqibang"))
        scores_start = list(map(int, rd.get("scoresStart") or start.get("scores") or [25000]*4))
        markers = rd.get("dorasStart") or start.get("doras") or [start.get("dora") or "1m"]
        doras_start = list(map(ms_to_mjai, markers))
        raw_hands = rd.get("initialHands") or []
        if not any(raw_hands):
            raw_hands = [start.get(f"tiles{s}", []) for s in range(4)]
        init_hands = [list(map(ms_to_mjai, h)) for h in raw_hands]
        if len(init_hands) != 4 or not all(init_hands):
            raise ValueError("雀魂四麻牌谱缺少四家起手牌")
        oya = ju % 4

        first_tsumo = None
        tehais = []
        for s in range(4):
            h = list(init_hands[s])
            if s == oya and len(h) == 14:
                first_tsumo = h.pop()
            tehais.append(h)

        mjai_evs: List[dict] = [{
            "type": "start_kyoku",
            "bakaze": "ESWN"[chang % 4],
            "dora_marker": doras_start[0],
            "kyoku": ju + 1,
            "honba": ben,
            "kyotaku": liqibang,
            "oya": oya,
            "scores": scores_start,
            "tehais": tehais,
        }]
        if first_tsumo is not None:
            mjai_evs.append({"type": "tsumo", "actor": oya, "pai": first_tsumo})

        emitted_doras = list(doras_start)
        pending_reach = None
        last_discard_seat = None
        deltas = [0, 0, 0, 0]
        ura_markers: List[str] = []
        hora_info: List[dict] = []

        for ev in rd.get("events") or []:
            et = ev.get("type")
            d = ev.get("data") or {}
            if pending_reach is not None and et in ("RecordDealTile", "RecordChiPengGang", "RecordNoTile",
                                                    "RecordLiuJu", "RecordHule"):
                if et != "RecordHule" and not (et == "RecordLiuJu" and int(d.get("type", 0)) == 5):
                    mjai_evs.append({"type": "reach_accepted", "actor": pending_reach})
                pending_reach = None

            if et == "RecordDealTile":
                s = int(d.get("seat", 0))
                tile = ms_to_mjai(d.get("tile", ""))
                draw = {"type": "tsumo", "actor": s, "pai": tile}
                if first_tsumo is not None and s == oya and len(mjai_evs) == 2:
                    # Keep saved decision indices stable when the exporter
                    # supplies both a 14-tile opening and a RecordDealTile.
                    tehais[oya], _ = split_dealer_hand(init_hands[oya], [mjai_evs[0], draw], oya)
                    mjai_evs[1] = {"type": "none"}
                nd = [ms_to_mjai(x) for x in (d.get("doras") or [])]
                if len(nd) > len(emitted_doras):
                    for dm in nd[len(emitted_doras):]:
                        mjai_evs.append({"type": "dora", "dora_marker": dm})
                    emitted_doras = nd
                mjai_evs.append(draw)

            elif et == "RecordDiscardTile":
                s = int(d.get("seat", 0))
                tile = ms_to_mjai(d.get("tile", ""))
                is_liqi = bool(d.get("isLiqi") or d.get("is_liqi") or d.get("isWliqi") or d.get("is_wliqi"))
                if is_liqi:
                    mjai_evs.append({"type": "reach", "actor": s})
                    pending_reach = s
                mjai_evs.append({"type": "dahai", "actor": s, "pai": tile, "tsumogiri": bool(d.get("moqie"))})
                nd = [ms_to_mjai(x) for x in (d.get("doras") or [])]
                if len(nd) > len(emitted_doras):
                    for dm in nd[len(emitted_doras):]:
                        mjai_evs.append({"type": "dora", "dora_marker": dm})
                    emitted_doras = nd
                last_discard_seat = s

            elif et == "RecordChiPengGang":
                s = int(d.get("seat", 0))
                op = int(d.get("type", 0))
                tiles = [ms_to_mjai(x) for x in (d.get("tiles") or [])]
                froms = list(d.get("froms") or [])
                pai = None
                target = last_discard_seat if last_discard_seat is not None else ((s + 3) % 4)
                consumed = []
                if not froms and last_discard_seat is not None:
                    last = next((e["pai"] for e in reversed(mjai_evs) if e["type"] == "dahai"), None)
                    if last not in tiles:
                        raise ValueError("雀魂鸣牌与上一张弃牌不符")
                    froms = [s] * len(tiles)
                    froms[tiles.index(last)] = target
                for t, f in zip(tiles, map(int, froms), strict=True):
                    if f != s and pai is None:
                        pai = t
                        target = int(f)
                    else:
                        consumed.append(t)
                if pai is None:
                    raise ValueError("雀魂鸣牌缺少来源牌")
                op_name = {0: "chi", 1: "pon", 2: "daiminkan"}.get(op, "pon")
                mjai_evs.append({"type": op_name, "actor": s, "target": target, "pai": pai, "consumed": consumed})

            elif et == "RecordAnGangAddGang":
                s = int(d.get("seat", 0))
                op = int(d.get("type", 3))
                tile = ms_to_mjai(d.get("tiles", ""))
                last_discard_seat = s  # includes robbing a concealed kan
                if op == 2:
                    mjai_evs.append({"type": "kakan", "actor": s, "pai": tile})
                else:
                    mjai_evs.append({"type": "ankan", "actor": s, "pai": tile})

            elif et == "RecordHule":
                ds = d.get("deltaScores") or d.get("delta_scores") or [0, 0, 0, 0]
                deltas = [int(x) for x in ds]
                for hu in d.get("hules") or []:
                    w = int(hu.get("seat", 0))
                    zimo = bool(hu.get("zimo"))
                    target = w if zimo else (last_discard_seat if last_discard_seat is not None else w)
                    li = [ms_to_mjai(x) for x in (hu.get("liDoras") or hu.get("li_doras") or [])]
                    if li:
                        ura_markers = li
                    hora_info.append({"actor": w, "target": target, "deltas": deltas, "ura_markers": li})
                    mjai_evs.append({"type": "hora", "actor": w, "target": target, "deltas": deltas, "ura_markers": li})

            elif et == "RecordNoTile":
                tot_ds = [0, 0, 0, 0]
                for sc in d.get("scores") or []:
                    ds = sc.get("deltaScores") or sc.get("delta_scores")
                    if ds and len(ds) >= 4:
                        for i in range(4):
                            tot_ds[i] += int(ds[i])
                deltas = tot_ds
                mjai_evs.append({"type": "ryukyoku", "deltas": deltas})

            elif et == "RecordLiuJu":
                reason = {1: "yao9", 2: "kaze4", 3: "kan4", 4: "reach4", 5: "ron3"}.get(int(d.get("type", 0)))
                draw = dict(type="ryukyoku", deltas=deltas)
                if reason:
                    draw["reason"] = reason
                if reason == "yao9":
                    last_draw = next((e["actor"] for e in reversed(mjai_evs) if e["type"] == "tsumo"), oya)
                    draw["actor"] = int(d.get("seat", last_draw))
                mjai_evs.append(draw)

        mjai_evs.append({"type": "end_kyoku"})
        rounds_out.append({
            "idx": ridx,
            "label": round_label(chang, ju, ben),
            "chang": chang,
            "ju": ju,
            "ben": ben,
            "liqibang": liqibang,
            "oya": oya,
            "scores_start": scores_start,
            "dora_markers": emitted_doras,
            "ura_markers": ura_markers,
            "deltas": deltas,
            "hora_info": hora_info,
            "paishan": ps_str,
            "round_wind": chang,
            "honba": ben,
            "kyotaku": liqibang,
            "events": normalize_events(mjai_evs),
        })

    config = head.get("config") or (head.get("rawHead") or {}).get("config") or {}
    mode = config.get("mode", head.get("mode"))
    if isinstance(mode, dict):
        mode = mode.get("mode")
    meta = config.get("meta") or {}
    mode_id = next((str(src[key]) for src in (meta, config, head)
                    for key in ("modeId", "mode_id") if src.get(key)), "")
    room = head.get("roomName") or head.get("room_name") or "雀魂四麻"
    if str(mode) in ("1", "2"):
        half = str(mode) == "2"
    elif mode_id in ("2", "5", "8", "11", "15"):
        half = False
    elif mode_id in ("3", "6", "9", "12", "16"):
        half = True
    else:
        half = is_hanchan(data, room)
    return {
        "source": "majsoul",
        "ms_uuid": data.get("uuid"),
        "is_hanchan": is_hanchan(head, default=half),
        "wall_provenance": "original" if rounds_out and all(r["paishan"] for r in rounds_out) else "reconstructed",
        "room": room,
        "players": players,
        "pov_seat": pov_seat,
        "final_scores": final_scores,
        "rounds": rounds_out,
    }


def _decode_tenhou_meld(m: int, actor: int) -> Tuple[str, int, str, List[str]]:
    from_who = m & 3
    target = (actor + from_who) % 4
    if m & (1 << 2):
        t = (m >> 10) & 63
        r = t % 3
        t //= 3
        t = (t // 7) * 9 + (t % 7)
        base = t * 4
        offs = [(m >> 3) & 3, (m >> 5) & 3, (m >> 7) & 3]
        tids = [base + 4 * i + offs[i] for i in range(3)]
        pai = tile136_to_mjai(tids[r])
        consumed = [tile136_to_mjai(tids[i]) for i in range(3) if i != r]
        return "chi", target, pai, consumed
    if m & (1 << 3):
        unused = (m >> 5) & 3
        t = (m >> 9) & 127
        r = t % 3
        t //= 3
        tids = [t * 4 + i for i in range(4) if i != unused]
        pai = tile136_to_mjai(tids[r])
        consumed = [tile136_to_mjai(tids[i]) for i in range(3) if i != r]
        return "pon", target, pai, consumed
    if m & (1 << 4):
        added = (m >> 5) & 3
        t = ((m >> 9) & 127) // 3
        pai = tile136_to_mjai(t * 4 + added)
        consumed = [tile136_to_mjai(t * 4 + i) for i in range(4) if i != added]
        return "kakan", actor, pai, consumed
    t = (m >> 8) & 255
    tile_base = (t // 4) * 4
    tids = [tile_base + i for i in range(4)]
    if from_who == 0:
        return "ankan", actor, tile136_to_mjai(t), [tile136_to_mjai(x) for x in tids]
    pai = tile136_to_mjai(t)
    consumed = [tile136_to_mjai(x) for x in tids if x != t]
    return "daiminkan", target, pai, consumed


def _convert_tenhou_xml(raw_bytes: bytes) -> dict:
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    root = ET.fromstring(raw_bytes.decode("utf-8", errors="ignore"))
    players = ["席0", "席1", "席2", "席3"]
    un = root.find("UN")
    if un is not None:
        for i in range(4):
            nv = un.attrib.get(f"n{i}")
            if nv:
                players[i] = urllib.parse.unquote(nv)

    rounds_out = []
    final_scores = [25000, 25000, 25000, 25000]
    cur_rd = None
    ridx = 0
    last_drawn_tid = [None] * 4

    for elem in root:
        tag = elem.tag
        if tag == "INIT":
            if cur_rd is not None:
                cur_rd["events"].append({"type": "end_kyoku"})
                rounds_out.append(cur_rd)
            ridx += 1
            seed_parts = [int(x) for x in elem.attrib["seed"].split(",")]
            kyoku_raw, ben, liqibang = seed_parts[0], seed_parts[1], seed_parts[2]
            dora_m = tile136_to_mjai(seed_parts[5])
            chang, ju = kyoku_raw // 4, kyoku_raw % 4
            oya = int(elem.attrib["oya"])
            scores_start = [int(x) * 100 for x in elem.attrib["ten"].split(",")]
            tehais = [[tile136_to_mjai(int(x)) for x in elem.attrib[f"hai{i}"].split(",") if x] for i in range(4)]
            cur_rd = {
                "idx": ridx,
                "label": round_label(chang, ju, ben),
                "chang": chang,
                "ju": ju,
                "ben": ben,
                "liqibang": liqibang,
                "round_wind": chang,
                "honba": ben,
                "kyotaku": liqibang,
                "oya": oya,
                "scores_start": scores_start,
                "dora_markers": [dora_m],
                "ura_markers": [],
                "deltas": [0, 0, 0, 0],
                "hora_info": [],
                "events": [{
                    "type": "start_kyoku",
                    "bakaze": "ESWN"[chang % 4],
                    "dora_marker": dora_m,
                    "kyoku": ju + 1,
                    "honba": ben,
                    "kyotaku": liqibang,
                    "oya": oya,
                    "scores": scores_start,
                    "tehais": tehais,
                }],
            }
            last_drawn_tid = [None] * 4

        elif cur_rd is None:
            continue

        elif len(tag) >= 2 and tag[0] in "TUVW" and tag[1:].isdigit():
            s = "TUVW".index(tag[0])
            last_drawn_tid[s] = int(tag[1:])
            pai = tile136_to_mjai(last_drawn_tid[s])
            cur_rd["events"].append({"type": "tsumo", "actor": s, "pai": pai})

        elif len(tag) >= 2 and tag[0].upper() in "DEFG" and tag[1:].isdigit():
            s = "DEFG".index(tag[0].upper())
            tid = int(tag[1:])
            tsumogiri = (tid == last_drawn_tid[s])
            last_drawn_tid[s] = None
            pai = tile136_to_mjai(tid)
            cur_rd["events"].append({"type": "dahai", "actor": s, "pai": pai, "tsumogiri": tsumogiri})

        elif tag == "N":
            s = int(elem.attrib["who"])
            last_drawn_tid[s] = None
            m = int(elem.attrib["m"])
            op, target, pai, consumed = _decode_tenhou_meld(m, s)
            ev = {"type": op, "actor": s, "consumed": consumed}
            if op in ("chi", "pon", "daiminkan"):
                ev["target"] = target
                ev["pai"] = pai
            elif op == "kakan":
                ev["pai"] = pai
            cur_rd["events"].append(ev)

        elif tag == "DORA":
            dm = tile136_to_mjai(int(elem.attrib["hai"]))
            cur_rd["dora_markers"].append(dm)
            cur_rd["events"].append({"type": "dora", "dora_marker": dm})

        elif tag == "REACH":
            s = int(elem.attrib["who"])
            step = int(elem.attrib["step"])
            cur_rd["events"].append({"type": "reach" if step == 1 else "reach_accepted", "actor": s})

        elif tag == "AGARI":
            w = int(elem.attrib["who"])
            from_w = int(elem.attrib["fromWho"])
            sc = [int(x) for x in elem.attrib["sc"].split(",")]
            deltas = [sc[i * 2 + 1] * 100 for i in range(4)]
            cur_rd["deltas"] = [cur_rd["deltas"][i] + deltas[i] for i in range(4)]
            ura = [tile136_to_mjai(int(x)) for x in elem.attrib.get("doraHaiUra", "").split(",") if x]
            if ura:
                cur_rd["ura_markers"] = ura
            cur_rd["hora_info"].append({"actor": w, "target": from_w, "deltas": deltas, "ura_markers": ura})
            cur_rd["events"].append({"type": "hora", "actor": w, "target": from_w, "deltas": deltas, "ura_markers": ura})
            if "owari" in elem.attrib:
                ow = [float(x) for x in elem.attrib["owari"].split(",")]
                final_scores = [int(ow[i * 2] * 100) for i in range(4)]

        elif tag == "RYUUKYOKU":
            sc = [int(x) for x in elem.attrib.get("sc", "0,0,0,0,0,0,0,0").split(",")]
            deltas = [sc[i * 2 + 1] * 100 for i in range(4)] if len(sc) >= 8 else [0, 0, 0, 0]
            cur_rd["deltas"] = deltas
            draw = dict(type="ryukyoku", deltas=deltas)
            if reason := elem.get("type"):
                draw["reason"] = reason
                if reason == "yao9":
                    seat = next((s for s, tid in enumerate(last_drawn_tid) if tid is not None), None)
                    if seat is not None:
                        draw["actor"] = seat
            cur_rd["events"].append(draw)
            if "owari" in elem.attrib:
                ow = [float(x) for x in elem.attrib["owari"].split(",")]
                final_scores = [int(ow[i * 2] * 100) for i in range(4)]

    if cur_rd is not None:
        cur_rd["events"].append({"type": "end_kyoku"})
        rounds_out.append(cur_rd)

    if final_scores == [25000, 25000, 25000, 25000] and rounds_out:
        last_r = rounds_out[-1]
        final_scores = [last_r["scores_start"][i] + last_r["deltas"][i] for i in range(4)]

    go = root.find("GO")
    return {
        "source": "tenhou",
        "is_hanchan": go is None or bool(int(go.get("type", "8")) & 8),
        "wall_provenance": "reconstructed",
        "room": "天凤四麻",
        "players": players,
        "pov_seat": 0,
        "final_scores": final_scores,
        "rounds": rounds_out,
    }


def _convert_tenhou_json(data: dict) -> dict:
    players = list(data.get("name") or ["席0", "席1", "席2", "席3"])
    while len(players) < 4:
        players.append(f"席{len(players)}")
    title_arr = data.get("title") or []
    room = str(title_arr if isinstance(title_arr, str) else title_arr[0]) if title_arr else "天凤四麻"

    rounds_out = []
    final_scores = [25000, 25000, 25000, 25000]

    for ridx, entry in enumerate(data.get("log") or [], 1):
        kyoku_raw, ben, liqibang = int(entry[0][0]), int(entry[0][1]), int(entry[0][2])
        chang, ju = kyoku_raw // 4, kyoku_raw % 4
        oya = ju % 4
        scores_start = [int(x) for x in entry[1]]
        doras = [tenhou_int_to_mjai(int(x)) for x in (entry[2] or [11])]
        uras = [tenhou_int_to_mjai(int(x)) for x in (entry[3] or [])]
        tehais = [[tenhou_int_to_mjai(int(x)) for x in entry[4 + s * 3]] for s in range(4)]
        draws = [list(entry[5 + s * 3]) for s in range(4)]
        discs = [list(entry[6 + s * 3]) for s in range(4)]
        result = entry[16] if len(entry) > 16 else []

        mjai_evs: List[dict] = [{
            "type": "start_kyoku",
            "bakaze": "ESWN"[chang % 4],
            "dora_marker": doras[0],
            "kyoku": ju + 1,
            "honba": ben,
            "kyotaku": liqibang,
            "oya": oya,
            "scores": scores_start,
            "tehais": tehais,
        }]

        d_ptr = [0, 0, 0, 0]
        k_ptr = [0, 0, 0, 0]
        cur_seat = oya
        last_discard_seat = None
        last_discard_tile = None
        pending_reach = None
        dora_idx = 1

        def parse_call_str(s_val: str, actor: int):
            if s_val.startswith("c"):
                nums = [int(s_val[i:i+2]) for i in range(1, len(s_val), 2)]
                tiles = [tenhou_int_to_mjai(x) for x in nums]
                return "chi", (actor + 3) % 4, tiles[0], tiles[1:]
            if "p" in s_val or "m" in s_val or "k" in s_val:
                marker = next(c for c in "pmk" if c in s_val)
                pos = s_val.index(marker) // 2
                tiles = [tenhou_int_to_mjai(int(x)) for x in re.findall(r"\d\d", s_val)]
                pai = tiles.pop(pos)
                if marker == "k":
                    return "kakan", actor, pai, tiles
                # 横置牌从左到右对应上家、对家、下家。明杠的下家牌在最右。
                offset = min(pos, 2) + 1
                op = "pon" if marker == "p" else "daiminkan"
                return op, (actor - offset) % 4, pai, tiles
            if "a" in s_val:
                nums = [int(x) for x in re.findall(r"\d\d", s_val)]
                tiles = [tenhou_int_to_mjai(x) for x in nums]
                return "ankan", actor, tiles[0], tiles
            return None, actor, "", []

        for _ in range(400):
            drawn_tile = None
            called = False
            if last_discard_seat is not None:
                for offset in (1, 2, 3):
                    s = (last_discard_seat + offset) % 4
                    if d_ptr[s] < len(draws[s]) and isinstance(draws[s][d_ptr[s]], str):
                        sv = draws[s][d_ptr[s]]
                        if sv.startswith("c") or ("p" in sv) or ("m" in sv):
                            op, target, pai, cons = parse_call_str(sv, s)
                            if target != last_discard_seat or pai != last_discard_tile:
                                continue
                            if pending_reach is not None:
                                mjai_evs.append({"type": "reach_accepted", "actor": pending_reach})
                                pending_reach = None
                            d_ptr[s] += 1
                            mjai_evs.append({"type": op, "actor": s, "target": target, "pai": pai, "consumed": cons})
                            cur_seat = s
                            called = True
                            if op == "daiminkan":
                                if k_ptr[s] < len(discs[s]) and discs[s][k_ptr[s]] in (0, "0"):
                                    k_ptr[s] += 1  # 明杠对应的空打牌位
                                if dora_idx < len(doras):
                                    mjai_evs.append({"type": "dora", "dora_marker": doras[dora_idx]})
                                    dora_idx += 1
                                if d_ptr[s] < len(draws[s]) and isinstance(draws[s][d_ptr[s]], int):
                                    drawn_tile = tenhou_int_to_mjai(draws[s][d_ptr[s]])
                                    mjai_evs.append({"type": "tsumo", "actor": s, "pai": drawn_tile})
                                    d_ptr[s] += 1
                            break
            if not called:
                if d_ptr[cur_seat] >= len(draws[cur_seat]) or not isinstance(draws[cur_seat][d_ptr[cur_seat]], int):
                    break
                if pending_reach is not None:
                    mjai_evs.append({"type": "reach_accepted", "actor": pending_reach})
                    pending_reach = None
                dv = draws[cur_seat][d_ptr[cur_seat]]
                d_ptr[cur_seat] += 1
                drawn_tile = tenhou_int_to_mjai(dv)
                mjai_evs.append({"type": "tsumo", "actor": cur_seat, "pai": drawn_tile})

            while k_ptr[cur_seat] < len(discs[cur_seat]):
                kv = discs[cur_seat][k_ptr[cur_seat]]
                k_ptr[cur_seat] += 1
                if isinstance(kv, str) and ("a" in kv or "k" in kv):
                    drawn_tile = None
                    op, _, pai, cons = parse_call_str(kv, cur_seat)
                    ev = {"type": op, "actor": cur_seat, "consumed": cons}
                    if op == "kakan":
                        ev["pai"] = pai
                    mjai_evs.append(ev)
                    if dora_idx < len(doras):
                        mjai_evs.append({"type": "dora", "dora_marker": doras[dora_idx]})
                        dora_idx += 1
                    if d_ptr[cur_seat] < len(draws[cur_seat]) and isinstance(draws[cur_seat][d_ptr[cur_seat]], int):
                        drawn_tile = tenhou_int_to_mjai(draws[cur_seat][d_ptr[cur_seat]])
                        d_ptr[cur_seat] += 1
                        mjai_evs.append({"type": "tsumo", "actor": cur_seat, "pai": drawn_tile})
                    continue

                is_riichi = isinstance(kv, str) and kv.startswith("r")
                val = int(kv[1:]) if is_riichi else int(kv)
                tsumogiri = (val == 60)
                if tsumogiri and not drawn_tile:
                    raise ValueError("天凤摸切标记 60 缺少对应摸牌")
                pai = drawn_tile if tsumogiri else tenhou_int_to_mjai(val)
                if is_riichi:
                    mjai_evs.append({"type": "reach", "actor": cur_seat})
                    pending_reach = cur_seat
                mjai_evs.append({"type": "dahai", "actor": cur_seat, "pai": pai, "tsumogiri": tsumogiri})
                last_discard_seat = cur_seat
                last_discard_tile = pai
                cur_seat = (cur_seat + 1) % 4
                break
            else:
                break

        deltas = [0, 0, 0, 0]
        hora_info = []
        if result and result[0] == "和了":
            for j in range(1, len(result), 2):
                if j + 1 < len(result):
                    ds = [int(x) for x in result[j]]
                    info = result[j + 1]
                    w, tgt = int(info[0]), int(info[1])
                    deltas = [deltas[i] + ds[i] for i in range(4)]
                    # Tenhou JSON only supplies one shared set of indicators.
                    reached = any(e["type"] == "reach" and e["actor"] == w for e in mjai_evs)
                    hora = {"actor": w, "target": tgt, "deltas": ds, "ura_markers": uras if reached else []}
                    hora_info.append(hora)
                    mjai_evs.append({"type": "hora", **hora})
        else:
            if len(result) >= 2 and isinstance(result[1], list):
                deltas = [int(x) for x in result[1]]
            reason = {"九種九牌": "yao9", "九种九牌": "yao9", "四風連打": "kaze4",
                      "四槓散了": "kan4", "四家立直": "reach4", "三家和了": "ron3"}.get(result[0] if result else "")
            if pending_reach is not None and reason != "ron3":
                mjai_evs.append(dict(type="reach_accepted", actor=pending_reach))
            draw = dict(type="ryukyoku", deltas=deltas)
            if reason:
                draw["reason"] = reason
            if reason == "yao9":
                draw["actor"] = cur_seat
            mjai_evs.append(draw)

        mjai_evs.append({"type": "end_kyoku"})
        final_scores = [scores_start[i] + deltas[i] for i in range(4)]
        rounds_out.append({
            "idx": ridx,
            "label": round_label(chang, ju, ben),
            "chang": chang,
            "ju": ju,
            "ben": ben,
            "liqibang": liqibang,
            "round_wind": chang,
            "honba": ben,
            "kyotaku": liqibang,
            "oya": oya,
            "scores_start": scores_start,
            "dora_markers": doras,
            "ura_markers": uras,
            "deltas": deltas,
            "hora_info": hora_info,
            "events": normalize_events(mjai_evs),
        })

    rule = data.get("rule") or {}
    display = str(rule.get("disp", "") if isinstance(rule, dict) else rule)
    rule_name = display or room
    half = "南" in rule_name or not re.search("[东東]", rule_name)
    return {
        "source": "tenhou",
        "is_hanchan": is_hanchan(data, default=half),
        "wall_provenance": "reconstructed",
        "room": room,
        "players": players,
        "pov_seat": 0,
        "final_scores": final_scores,
        "rounds": rounds_out,
    }


def _convert_dojo_mjai(data: dict) -> dict:
    players = list(data.get("players") or ["席0", "席1", "席2", "席3"])
    while len(players) < 4:
        players.append(f"席{len(players)}")
    rounds_out = []
    for i, rd in enumerate(data.get("rounds") or [], 1):
        evs = list(rd.get("events") or [])
        if not evs or evs[0].get("type") != "start_kyoku":
            continue
        sk = evs[0]
        chang = int(rd.get("chang", rd.get("round_wind", {"E": 0, "S": 1, "W": 2, "N": 3}.get(sk.get("bakaze", "E"), 0))))
        dealer = rd.get("oya", sk.get("oya"))
        ju = int(rd.get("ju", int(sk["kyoku"]) - 1 if "kyoku" in sk else dealer or 0))
        oya = int(dealer) if dealer is not None else ju
        ben = int(rd.get("ben", rd.get("honba", sk.get("honba", 0))))
        liqibang = int(rd.get("liqibang", rd.get("kyotaku", sk.get("kyotaku", 0))))
        scores = [int(x) for x in (rd.get("scores_start") or sk.get("scores") or [25000] * 4)]
        if not (0 <= chang < 4 and 0 <= ju < 4 and 0 <= oya < 4):
            raise ValueError("无效的场风、局数或庄家座位")
        # Review consumes MJAI, while replay reconstruction reads the round fields.
        evs[0] = dict(sk, bakaze="ESWN"[chang], kyoku=ju + 1, oya=oya,
                      honba=ben, kyotaku=liqibang, scores=scores)
        rounds_out.append({
            "idx": int(rd.get("idx", i)),
            "label": str(rd.get("label") or round_label(chang, ju, ben)),
            "chang": chang,
            "ju": ju,
            "ben": ben,
            "liqibang": liqibang,
            "round_wind": chang,
            "honba": ben,
            "kyotaku": liqibang,
            "oya": oya,
            "scores_start": scores,
            "dora_markers": list(rd.get("dora_markers") or ([sk["dora_marker"]] if sk.get("dora_marker") else [])),
            "ura_markers": list(rd.get("ura_markers") or []),
            "deltas": [int(x) for x in (rd.get("deltas") or [0, 0, 0, 0])],
            "hora_info": list(rd.get("hora_info") or [e for e in evs if e["type"] == "hora"]),
            "events": normalize_events(evs),
        })
    final_scores = [int(x) for x in (data.get("final_scores") or [25000, 25000, 25000, 25000])]
    if len(final_scores) < 4:
        final_scores = (final_scores + [25000] * 4)[:4]
    return {
        "source": "dojo",
        "is_hanchan": is_hanchan(data),
        "wall_provenance": "reconstructed",
        "room": str(data.get("room") or "道场全局"),
        "players": players[:4],
        "pov_seat": int(data.get("pov_seat", 0)) % 4,
        "final_scores": final_scores,
        "rounds": rounds_out,
    }


def load_paipu_bytes(raw_bytes: bytes) -> dict:
    fmt, payload = _parse_paipu(raw_bytes)
    if fmt == "dojo_mjai":
        return _convert_dojo_mjai(payload)
    if fmt == "majsoul":
        return _convert_majsoul(payload)
    if fmt == "tenhou_json":
        return _convert_tenhou_json(payload)
    if fmt == "tenhou_xml":
        return _convert_tenhou_xml(payload)
    raise ValueError("不支持的牌谱格式（支持雀魂 JSON / 天凤 JSON / 天凤 .mjlog/.xml / 道场 MJAI）")


# =====================================================================
# 3. Satori 3.1 Evaluation + Exact 魂天道场 Play Score & Luck Score
# =====================================================================
_MARKERS = ("dora", "reach_accepted", "none")


def _next_action(evs, i):
    i += 1
    while i < len(evs) and evs[i]["type"] in _MARKERS:
        i += 1
    return i


def _reaction(evs, i, pov, rows):
    """Exclude calls preempted by a higher priority reaction."""
    k = _next_action(evs, i)
    event = evs[k]
    can_win = any(a["idx"] == 43 for a in rows)
    if event["type"] == "hora":
        while k < len(evs) and evs[k]["type"] == "hora":
            if evs[k].get("actor") == pov:
                return evs[k]
            k += 1
        if not can_win:
            return None
    elif event["type"] in ("pon", "chi", "daiminkan"):
        if event.get("actor") == pov:
            return event
        if event["type"] != "chi" and not can_win:
            return None
    return {"type": "none"}


class _UnmatchedAction(ValueError):
    def __init__(self, offset, cause):
        super().__init__(f"无法匹配原生动作：{cause}")
        self.offset = offset


def _score_decision(rd, i, pov, turn, decision):
    rows = decision["actions"]
    evs = rd["events"]
    trigger = evs[i]
    own = trigger.get("actor") == pov
    j = _next_action(evs, i)
    if len(rows) <= 1 or j >= len(evs):
        return None
    following = None
    if not own and trigger["type"] in ("dahai", "kakan", "ankan"):
        move = _reaction(evs, i, pov, rows)
        if move is None:
            return None
        kind, offset = "call", i + 1
    elif own and trigger["type"] in ("tsumo", "chi", "pon"):
        move = evs[j]
        kind, offset = move["type"], j
        if kind == "ryukyoku":
            if (move.get("actor", pov) != pov or not nine_terminals(evs, j)
                    or not any(a["idx"] == 44 for a in rows)):
                return None
        elif move.get("actor") != pov:
            return None
        if kind == "reach":
            k = _next_action(evs, j)
            if k >= len(evs):
                return None
            following = evs[k]
    else:
        # A post-reach discard belongs to the preceding joint action.
        return None
    try:
        choice = resolve_actual(move, rows, following, recorded=True)
    except ValueError as exc:
        raise _UnmatchedAction(offset, exc) from exc
    if not decision_eligible(rows, choice, trigger["type"]):
        return None
    best = rows[0]
    loss, grade = grade_q(best["q"], choice["q"], choice.get("relative_pt"))
    if loss is None:
        raise ValueError("复盘需要完整的结果头和校准分数")
    return dict(turn=max(1, turn), kind=kind, actual_idx=choice["idx"], best_idx=best["idx"],
                action_id=choice["action_id"], actual_id=choice["action_id"],
                best_id=best["action_id"], actual_label=menu_label(choice, rows), best_label=menu_label(best, rows),
                q_loss=loss, weight=menu_weight(rows), is_best=grade == "ok", is_bad=grade == "bad",
                ev_idx=offset, round_idx=rd["idx"], relative_pt=choice.get("relative_pt"), model_tag=MODEL_TAG,
                p_deal_in_now=choice.get("p_deal_in_now"), conditional_loss=choice.get("conditional_loss"),
                opponents=choice.get("opponents", []))


def review_round_totals(events, seats, model, *, east_only=False):
    """Grade actual moves in a live round with the same action matching as replay."""
    rd = {"idx": 0, "events": events}
    reports = model.review_hanchan(events, seats=seats, need_outcome=True, east_only=east_only)
    totals = {}
    for seat in seats:
        decisions = hits = 0
        loss = weight = 0.0
        for decision in reports[seat]:
            try:
                move = _score_decision(rd, decision["metadata"]["event"], seat, 1, decision)
            except _UnmatchedAction:
                continue
            if move is not None:
                decisions += 1
                hits += move["is_best"]
                weight += move["weight"]
                loss += weighted_loss(move["q_loss"], move["weight"])
        totals[seat] = dict(decisions=decisions, top1_hits=hits, q_loss_sum=loss, weight_sum=weight)
    return totals


def _review_round(rd):
    """Give the model a 13-tile hand and one dealer draw, preserving the source log."""
    events = rd["events"]
    if not events or events[0]["type"] != "start_kyoku":
        return rd
    start = events[0]
    dealer = int(start.get("oya", 0))
    hands = list(start.get("tehais") or [])
    if len(hands) != 4 or len(hands[dealer] or []) != 14:
        return rd
    hands[dealer], draw = split_dealer_hand(hands[dealer], events, dealer)
    normalized = list(events)
    normalized[0] = dict(start, tehais=hands)
    if draw is not None:
        normalized.insert(1, dict(type="tsumo", actor=dealer, pai=draw))
    return dict(rd, events=normalized)


def _evaluate_seats(game, seats, model):
    seats = tuple(seats)
    events, locations = [], []
    rounds = [_review_round(rd) for rd in game["rounds"]]
    # Reports feed the replay bridge and saved mistakes, both indexed in the original logs.
    shifts = [len(rd["events"]) - len(src["events"]) for rd, src in zip(rounds, game["rounds"])]
    game = dict(game, rounds=rounds)
    reports = {p: [[] for _ in game["rounds"]] for p in seats}
    unscored = {p: [] for p in seats}
    for r, rd in enumerate(game["rounds"]):
        counters = [TurnCounter() for _ in range(4)]
        for i, event in enumerate(rd["events"]):
            actor, kind = event.get("actor"), event["type"]
            if actor is not None:
                counters[actor].advance(kind)
            locations.append((r, i, tuple(c.turn for c in counters)))
            events.append(event)
    reviewed = model.review_hanchan(events, seats=seats, need_outcome=True,
                                    east_only=not is_hanchan(game))
    for pov in seats:
        for decision in reviewed.pop(pov):
            r, i, turns = locations[decision["metadata"]["event"]]
            try:
                scored = _score_decision(game["rounds"][r], i, pov, turns[pov], decision)
            except _UnmatchedAction as exc:
                unscored[pov].append(dict(round_idx=game["rounds"][r]["idx"], ev_idx=exc.offset - shifts[r],
                                          turn=max(1, turns[pov]), reason=str(exc)))
                continue
            if scored is not None:
                if shifts[r]:
                    scored["ev_idx"] -= shifts[r]
                reports[pov][r].append(scored)
    results = [_summarize_game(game, s, reports[s]) for s in seats]
    for s, result in zip(seats, results):
        result["unscored"] = unscored[s]
    return results


def evaluate_game(game: dict, seat: Optional[int] = None, model: Optional[SatoriModel] = None) -> dict:
    if model is None:
        model = SatoriModel.get()
    pov = game["pov_seat"] if seat is None else int(seat) % 4
    return _evaluate_seats(game, [pov], model)[0]


def _summarize_game(game, pov, decisions_by_round):
    round_reports = []
    tot_decs = 0
    tot_best = 0
    tot_bad = 0
    round_totals = []
    tot_wins = 0
    tot_deal_ins = 0
    score_curve = []

    for rd, decs in zip(game["rounds"], decisions_by_round):
        evs = rd["events"]
        n_dec = len(decs)
        q_sum = sum(weighted_loss(d["q_loss"], d.get("weight", 1.0)) for d in decs)
        w_sum = sum(d.get("weight", 1.0) for d in decs)
        round_totals.append((q_sum, w_sum))
        play_sc = compute_play_score(q_sum, w_sum)
        bads = [d for d in decs if d["is_bad"]]

        # Shared with backend.engine.session.
        hora_info = rd["hora_info"]
        winners_set = {h["actor"] for h in hora_info}
        ron_losers = {h["target"] for h in hora_info if h["actor"] != h["target"]}
        delta = rd["deltas"][pov]
        if pov in winners_set:
            tot_wins += 1
        elif pov in ron_losers:
            tot_deal_ins += 1
        lk = compute_kyoku_luck(evs, pov, hora_info, rd["deltas"])
        luck_sc = lk["score"]
        tot_decs += n_dec
        tot_best += sum(1 for d in decs if d["is_best"])
        tot_bad += len(bads)
        score_curve.append(rd["scores_start"][pov])

        round_reports.append({
            "idx": rd["idx"],
            "label": rd["label"],
            "score_start": rd["scores_start"][pov],
            "delta": delta,
            "play_score": play_sc,
            "luck_score": luck_sc,
            "luck_tag": lk["tag"],
            "luck_version": LUCK_VERSION,
            "luck_factors": lk["luck_factors"],
            "luck_summary": lk["luck_summary"],
            "bad_moves": bads,
        })

    score_curve.append(game["final_scores"][pov])

    order = sorted(range(4), key=lambda s: (-game["final_scores"][s], s))
    pov_rank = order.index(pov) + 1
    standings = [
        {"rank": i + 1, "seat": s, "name": game["players"][s], "score": game["final_scores"][s], "is_pov": (s == pov)}
        for i, s in enumerate(order)
    ]

    game_luck = aggregate_game_luck(round_reports)
    overall_luck = game_luck["score"]
    macro_bonus, macro_tag = compute_macro_play_bonus(overall_luck, pov_rank, game["final_scores"][pov], tot_deal_ins)
    overall_play = aggregate_play_score(round_totals, macro_bonus)
    match_rate = round(100.0 * tot_best / tot_decs, 1) if tot_decs else 0.0

    return {
        "model_tag": MODEL_TAG,
        "source": game["source"],
        "is_hanchan": is_hanchan(game),
        "wall_provenance": game.get("wall_provenance", "reconstructed"),
        "room": game["room"],
        "pov_seat": pov,
        "pov_name": game["players"][pov],
        "pov_rank": pov_rank,
        "pov_score": game["final_scores"][pov],
        "overall_play": overall_play,
        "macro_bonus": macro_bonus,
        "macro_tag": macro_tag,
        "overall_luck": overall_luck,
        "overall_luck_tag": game_luck["tag"],
        "luck_version": LUCK_VERSION,
        "luck_factors": game_luck["luck_factors"],
        "luck_summary": game_luck["luck_summary"],
        "match_rate": match_rate,
        "decisions": tot_decs,
        "best_count": tot_best,
        "bad_moves": tot_bad,
        "wins": tot_wins,
        "deal_ins": tot_deal_ins,
        "standings": standings,
        "score_curve": score_curve,
        "rounds": round_reports,
    }


def evaluate_all_seats(raw_or_game, model: Optional[SatoriModel] = None) -> dict:
    """Evaluate all 4 seats of a Majsoul/Tenhou paipu for the Tampermonkey companion & Dojo URL import."""
    game = raw_or_game if isinstance(raw_or_game, dict) else load_paipu_bytes(raw_or_game)
    if model is None:
        model = SatoriModel.get()
    seats_out = []
    for s, rep in enumerate(_evaluate_seats(game, range(4), model)):
        seats_out.append({
            "seat": s,
            "name": rep["pov_name"],
            "rank": rep["pov_rank"],
            "score": rep["pov_score"],
            "overall_play": rep["overall_play"],
            "macro_bonus": rep["macro_bonus"],
            "macro_tag": rep["macro_tag"],
            "overall_luck": rep["overall_luck"],
            "overall_luck_tag": rep["overall_luck_tag"],
            "luck_version": LUCK_VERSION,
            "luck_factors": rep["luck_factors"],
            "luck_summary": rep["luck_summary"],
            "match_rate": rep["match_rate"],
            "decisions": rep["decisions"],
            "unscored": rep["unscored"],
            "best_count": rep["best_count"],
            "bad_moves": rep["bad_moves"],
            "wins": rep["wins"],
            "deal_ins": rep["deal_ins"],
            "rounds": rep["rounds"],
        })
    seats_out.sort(key=lambda x: x["rank"])
    return {
        "model_tag": MODEL_TAG,
        "source": game["source"],
        "is_hanchan": is_hanchan(game),
        "wall_provenance": game.get("wall_provenance", "reconstructed"),
        "room": game["room"],
        "pov_seat": game["pov_seat"],
        "num_rounds": len(game["rounds"]),
        "seats": seats_out,
        "luck_version": LUCK_VERSION,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="雀魂 / 天凤牌谱 Satori 3.1 全自动复盘工具")
    parser.add_argument("input", type=Path, help="牌谱文件路径（支持雀魂 JSON / 天凤 JSON / 天凤 .mjlog/.xml）")
    parser.add_argument("--seat", type=int, default=None, help="可选覆盖座位号 0-3（默认自动识别本家）")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"找不到牌谱文件：{args.input}", file=sys.stderr)
        return 1

    game = load_paipu_bytes(args.input.read_bytes())
    report = evaluate_game(game, seat=args.seat)
    mb_str = f" ({report['macro_tag']}{report['macro_bonus']:+d})" if report.get("macro_bonus") else ""
    print(
        f"复盘完成：{report['pov_name']}（{report['pov_rank']}位 {report['pov_score']}点） | "
        f"操作={report['overall_play']}分{mb_str} | 运气={report['overall_luck']}（{report['overall_luck_tag']}） | "
        f"妙手率={report['match_rate']}% | 恶手={report['bad_moves']}/{report['decisions']}"
    )
    for r in report["rounds"]:
        dt = f"{r['delta']:+d}" if r["delta"] != 0 else "±0"
        print(f"  {r['label']:<8} {dt:>7} | 操作 {str(r['play_score']):>3} | 运气 {r['luck_score']:>2}（{r['luck_tag']}） | 恶手 {len(r['bad_moves'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
