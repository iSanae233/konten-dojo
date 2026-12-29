"""Repair only origins forced by the recorded tiles. Never renumber decisions."""

from backend.ai.satori_actions import mjai_to_deaka


def split_dealer_hand(hand, events, dealer):
    """Return the standing hand and any draw missing from the event stream."""
    standing = list(hand)
    first = next((e for e in events[1:] if e["type"] not in ("none", "dora", "reach_accepted")), {})
    if first.get("type") != "tsumo" or first.get("actor") != dealer:
        return standing[:-1], standing[-1]
    # Some exporters sort all fourteen tiles, then repeat the draw explicitly.
    # A matching red five must never be replaced with an ordinary copy.
    tile = first.get("pai")
    if tile and tile != "?" and tile != standing[-1]:
        if tile not in standing:
            if "?" not in standing:
                raise ValueError("庄家首摸与起手牌不一致")
            tile = "?"
        standing.remove(tile)
    else:
        standing.pop()
    return standing, None


def normalize_events(events):
    """Track standing tiles separately from the draw, including replacement draws."""
    if not events or events[0].get("type") != "start_kyoku":
        return events
    start = events[0]
    hands = [list(h or []) for h in start.get("tehais") or []]
    if len(hands) != 4:
        return events
    drawn = [None] * 4
    pons = [{} for _ in hands]
    dealer = int(start.get("oya", 0))
    if dealer not in range(4):
        raise ValueError("无效的亲家座位")
    if len(hands[dealer]) == 14:
        hands[dealer], drawn[dealer] = split_dealer_hand(hands[dealer], events, dealer)
    result = list(events)
    for i, ev in enumerate(events):
        kind, seat = ev["type"], ev.get("actor")
        if seat not in range(4):
            continue
        hand = hands[seat]
        tile = ev.get("pai")
        if kind == "tsumo":
            drawn[seat] = tile
        elif kind == "dahai":
            draw = drawn[seat]
            # Both origins can be legal for identical copies. Preserve the
            # recorded choice in that case. A red five is a different face.
            if tile and tile != "?" and "?" not in hand and draw != "?":
                in_hand, in_draw = tile in hand, tile == draw
                if in_hand != in_draw and ev.get("tsumogiri") != in_draw:
                    result[i] = dict(ev, tsumogiri=in_draw)
            if draw is not None:
                hand.append(draw)
            if tile in hand:
                hand.remove(tile)
            drawn[seat] = None
        elif kind in ("chi", "pon", "daiminkan", "ankan", "kakan"):
            if kind in ("ankan", "kakan") and drawn[seat] is not None:
                hand.append(drawn[seat])
            drawn[seat] = None
            used = ev.get("consumed") or []
            if not tile and (kind in ("pon", "kakan") or (kind == "ankan" and not used)):
                raise ValueError(f"第 {i} 步 {kind} 缺少牌名")
            if kind == "pon":
                pons[seat][mjai_to_deaka(tile)] = [tile, *used]
            elif kind == "ankan" and not used:
                used = [t for t in hand if mjai_to_deaka(t) == mjai_to_deaka(tile)]
                if len(used) != 4:
                    raise ValueError(f"第 {i} 步暗杠 {tile} 未找到四张同种牌")
                result[i] = dict(type="ankan", actor=seat, consumed=used)
            elif kind == "kakan":
                # The original triplet has already left the hand.
                base = mjai_to_deaka(tile)
                triplet = pons[seat].pop(base, None)
                candidates = [t for t in hand if mjai_to_deaka(t) == base]
                if triplet and len(candidates) == 1:
                    tile = candidates[0]
                    result[i] = dict(ev, pai=tile, consumed=triplet)
                used = [tile]
            for t in used:
                if t in hand:
                    hand.remove(t)
    return result


def nine_terminals(events, index):
    """Only nine terminals is a self-turn decision among abortive draws."""
    event = events[index]
    if event.get("reason") in ("yao9", "kyushu_kyuhai", "kyushukyuhai"):
        return True
    if event.get("reason"):
        return False
    # Older exports omitted the reason. An exhaustive draw follows a discard,
    # not an uninterrupted self draw.
    for i in range(index - 1, 0, -1):
        if events[i]["type"] not in ("dora", "reach_accepted", "none"):
            return events[i]["type"] == "tsumo"
    return False
