"""Colonist game-file format: schema, coordinate mapping, and canonical events.

Event codes and enums are taken from the public 43k sample (OrgadYron /
catan_43k_games_dataset), not from the incomplete public README. `SCHEMA` is the
single place to change when a new export differs.

Coordinate conventions are not guessed: `calibrate` tries each supported
convention and keeps the one under which the most games replay legally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from colonist_rl import catan_engine as ce

C = ce.constants()
TOPO = ce.topology_arrays()

# Empirically derived from the 220-game sample. Engine resources: 0 wood, 1 brick,
# 2 sheep, 3 wheat, 4 ore; desert tile = 5; harbor 5 = generic 3:1.
SCHEMA = {
    "resource": {1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
    "tile_type": {0: 5, 1: 0, 2: 1, 3: 2, 4: 3, 5: 4},
    "port_type": {1: 5, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4},
    # Dev: 11 knight, 12 VP, 13 monopoly, 14 road building, 15 year of plenty.
    # Bank face-down placeholder is 10 and is not a real card type.
    "dev_card": {11: 0, 12: 1, 13: 4, 14: 2, 15: 3},
    "building_settlement": 1,
    "building_city": 2,
    "piece_road": 0,
    "piece_settlement": 2,
    "piece_city": 3,
    "piece_robber": 5,
    "log_dice": 10,
    "log_bank_trade": 116,
    "log_player_trade": 115,
    "log_trade_offer": 118,
    "log_trade_counter": 117,
    "log_dev_played": 20,
    "log_dev_bought": 1,
    "log_discard": 55,
    "log_monopoly": 86,
    "log_steal": 16,
    "log_steal_lose": 14,
    "log_steal_gain": 15,
    "log_yop": 21,
    "log_winner": 45,
    "log_setup_build": 4,
    "log_build": 5,
    "log_robber": 11,
    "log_turn": 44,
    "trade_resp_pending": 0,
    "trade_resp_accept": 1,
    "trade_resp_reject": 2,
    "trade_resp_counter": 3,
    # Non-base resource ids seen in offers (e.g. gold / wild); skip those trades.
    "skip_resource_ids": {6, 7, 8, 9},
}

BASE_INIT_KEYS = {
    "mapState",
    "bankState",
    "diceState",
    "tradeState",
    "currentState",
    "gameLogState",
    "playerStates",
    "gameChatState",
    "mechanicCityState",
    "mechanicRoadState",
    "mechanicRobberState",
    "mechanicSettlementState",
    "mechanicLargestArmyState",
    "mechanicLongestRoadState",
    "mechanicDevelopmentCardsState",
}

CK_INIT_KEYS = {
    "mechanicKnightState",
    "mechanicCityWallState",
    "mechanicMerchantState",
    "mechanicEventDiceState",
    "mechanicProgressCardsState",
    "mechanicCityImprovementsState",
    "mechanicBarbarianInvasionState",
}

SQ3 = math.sqrt(3.0)
AX_DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]  # E, NE, NW, W, SW, SE
CORNER_ANGLES = [90, 30, -30, -90, -150, 150]  # N, NE, SE, S, SW, NW (y up)


def first(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


# ---------------------------------------------------------------- coordinate conventions


def to_axial(system: str, x: int, y: int) -> tuple[int, int]:
    if system == "axial":
        return x, y
    if system == "axial_yx":
        return y, x
    if system == "oddr":
        return x - (y - (y & 1)) // 2, y
    if system == "evenr":
        return x - (y + (y & 1)) // 2, y
    if system == "oddq":
        return x, y - (x - (x & 1)) // 2
    if system == "evenq":
        return x, y - (x + (x & 1)) // 2
    raise ValueError(system)


def from_axial(system: str, q: int, r: int) -> tuple[int, int]:
    for x in range(-12, 13):
        for y in range(-12, 13):
            if to_axial(system, x, y) == (q, r):
                return x, y
    raise ValueError("no inverse")


HEX_SYSTEMS = ["axial", "axial_yx", "oddr", "evenr", "oddq", "evenq"]


def hex_center(q: float, r: float) -> np.ndarray:
    return np.array([SQ3 * (q + r / 2.0), -1.5 * r])  # y up


def corner_pos(q, r, k: int) -> np.ndarray:
    a = math.radians(CORNER_ANGLES[k])
    return hex_center(q, r) + np.array([math.cos(a), math.sin(a)])


def edge_mid(q, r, d: int) -> np.ndarray:
    dq, dr = AX_DIRS[d]
    return (hex_center(q, r) + hex_center(q + dq, r + dr)) / 2.0


@dataclass(frozen=True)
class Convention:
    system: str
    corners: tuple[int, int]  # corner direction for z = 0 and z = 1
    edges: tuple[int, int, int]  # edge direction for z = 0, 1, 2

    def label(self) -> str:
        return f"{self.system}/c{self.corners}/e{self.edges}"


def all_conventions(systems=None) -> list[Convention]:
    out = []
    corner_opts = [(k, (k + 3) % 6) for k in range(6)]
    edge_opts = []
    for k in range(6):
        tri = [k, (k + 1) % 6, (k + 2) % 6]
        edge_opts.append(tuple(tri))
        edge_opts.append(tuple(reversed(tri)))
    for s in systems or HEX_SYSTEMS:
        for c in corner_opts:
            for e in edge_opts:
                out.append(Convention(s, c, e))
    return out


DEFAULT_CONVENTION = Convention("axial", (0, 3), (2, 3, 4))


class Frame:
    """Similarity transform from the Colonist plane to the engine plane, found from the tiles."""

    def __init__(self, land_axial: list[tuple[int, int]]):
        pts = np.array([hex_center(q, r) for q, r in land_axial])
        self.offset = pts.mean(0)
        eng = np.asarray(TOPO["tile_xy"], dtype=np.float64)
        eng_c = eng - eng.mean(0)
        self.eng_offset = eng.mean(0)
        src = pts - self.offset
        scale = np.sqrt((eng_c**2).sum(1)).max() / max(1e-9, np.sqrt((src**2).sum(1)).max())
        best = None
        for refl in (False, True):
            for k in range(12):
                th = math.radians(30 * k)
                R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                if refl:
                    R = R @ np.array([[1, 0], [0, -1]])
                m = (src @ R.T) * scale
                d = np.sqrt(((m[:, None, :] - eng_c[None]) ** 2).sum(-1))
                err = d.min(1).max()
                if best is None or err < best[0]:
                    best = (err, R, scale, d.argmin(1))
        self.err, self.R, self.scale, tile_match = best
        self.ok = self.err < 0.05 * np.sqrt((eng_c**2).sum(1)).max() and len(set(tile_match.tolist())) == len(land_axial)
        self.tile_of = {land_axial[i]: int(tile_match[i]) for i in range(len(land_axial))}
        vx = np.asarray(TOPO["vertex_xy"], dtype=np.float64)
        self.vertex_xy = vx
        ev = np.asarray(TOPO["edge_vertices"])
        self.edge_xy = (vx[ev[:, 0]] + vx[ev[:, 1]]) / 2.0
        self.unit = scale

    def to_engine(self, p: np.ndarray) -> np.ndarray:
        return ((p - self.offset) @ self.R.T) * self.scale + self.eng_offset

    def nearest(self, p: np.ndarray, table: np.ndarray) -> int | None:
        q = self.to_engine(p)
        d = np.sqrt(((table - q) ** 2).sum(1))
        i = int(d.argmin())
        return i if d[i] < 0.25 * self.unit else None


class Mapper:
    """Map Colonist hex / corner / edge coordinates to engine indices under one convention."""

    def __init__(self, conv: Convention, land_xy: list[tuple[int, int]]):
        self.conv = conv
        self.frame = Frame([to_axial(conv.system, x, y) for x, y in land_xy])
        self.ok = self.frame.ok

    def tile(self, x: int, y: int) -> int | None:
        return self.frame.tile_of.get(to_axial(self.conv.system, x, y))

    def vertex(self, x: int, y: int, z: int) -> int | None:
        if z not in (0, 1):
            return None
        q, r = to_axial(self.conv.system, x, y)
        return self.frame.nearest(corner_pos(q, r, self.conv.corners[z]), self.frame.vertex_xy)

    def edge(self, x: int, y: int, z: int) -> int | None:
        if z not in (0, 1, 2):
            return None
        q, r = to_axial(self.conv.system, x, y)
        return self.frame.nearest(edge_mid(q, r, self.conv.edges[z]), self.frame.edge_xy)


# ---------------------------------------------------------------- raw file -> canonical events


def _cards(lst) -> list[int]:
    out = [0] * 5
    for c in lst or []:
        if int(c) in SCHEMA["skip_resource_ids"]:
            raise ReplayError("trade", f"unsupported resource id {c}")
        r = SCHEMA["resource"].get(int(c))
        if r is not None:
            out[r] += 1
    return out


def _res_list(lst) -> list[int]:
    out = []
    for c in lst or []:
        if int(c) in SCHEMA["skip_resource_ids"]:
            raise ReplayError("trade", f"unsupported resource id {c}")
        if int(c) in SCHEMA["resource"]:
            out.append(SCHEMA["resource"][int(c)])
    return out


def _has_skip_resources(lst) -> bool:
    return any(int(c) in SCHEMA["skip_resource_ids"] for c in (lst or []))


@dataclass
class RawGame:
    colors: list[int]
    seat_of: dict[int, int]
    hexes: dict[str, dict]
    corners: dict[str, dict]
    edges: dict[str, dict]
    ports: list[dict]
    events: list[dict]
    winner_color: int | None
    final_vp: dict[int, int]
    vp_cards: dict[int, int]
    total_turns: int | None
    game_id: str | None = None
    settings: dict = field(default_factory=dict)


def parse_raw(doc: dict) -> RawGame:
    data = doc.get("data", doc)
    colors = [int(c) for c in data["playOrder"]]
    eh = data["eventHistory"]
    init = eh.get("initialState", {})
    ms = init.get("mapState", {})
    end = eh.get("endGameState", {})
    winner, final_vp, vp_cards = None, {}, {}
    for cs, p in (end.get("players") or {}).items():
        col = int(first(p, "color", default=cs))
        vps = p.get("victoryPoints") or {}
        # End-state keys vary; treat values as settlement count, city count, then flag-like
        # extras. Exact VP matching uses the engine after replay.
        s = int(vps.get("0", 0))
        c = int(vps.get("1", 0))
        a = int(vps.get("2", 0))
        r = int(vps.get("3", 0))
        vp = int(vps.get("4", 0))
        final_vp[col] = s + 2 * c + 2 * min(a, 1) + 2 * min(r, 1) + vp
        vp_cards[col] = vp
        if p.get("winningPlayer"):
            winner = col
    ports = list((ms.get("portEdgeStates") or {}).values())
    return RawGame(
        colors=colors,
        seat_of={c: i for i, c in enumerate(colors)},
        hexes=ms.get("tileHexStates") or {},
        corners=ms.get("tileCornerStates") or {},
        edges=ms.get("tileEdgeStates") or {},
        ports=ports,
        events=eh.get("events") or [],
        winner_color=winner,
        final_vp=final_vp,
        vp_cards=vp_cards,
        total_turns=first(eh, "totalTurnCount", default=end.get("totalTurnCount")),
        game_id=str(first(data, "databaseGameId", default="")),
        settings=dict(data.get("gameSettings") or {}),
    )


def filter_reason(doc: dict) -> str | None:
    """Return a reject reason, or None when the game is kept for base 4-player replay."""
    data = doc.get("data", doc)
    colors = data.get("playOrder") or []
    if len(colors) != 4:
        return "not_4p"
    gs = data.get("gameSettings") or {}
    if int(gs.get("extensionSetting", 0) or 0) != 0:
        return "extension"
    if int(gs.get("modeSetting", 0) or 0) != 0:
        return "mode"
    if int(gs.get("mapSetting", 0) or 0) != 0:
        return "map"
    if int(gs.get("scenarioSetting", 0) or 0) != 0:
        return "scenario"
    if int(gs.get("maxPlayers", 4) or 4) != 4:
        return "max_players"
    eh = data.get("eventHistory") or {}
    init = eh.get("initialState") or {}
    if CK_INIT_KEYS.intersection(init):
        return "cities_knights"
    if eh.get("botUserNames"):
        return "bots"
    if any(u.get("isBot") for u in (data.get("playerUserStates") or [])):
        return "bots"
    end = eh.get("endGameState") or {}
    players = end.get("players") or {}
    if not any(p.get("winningPlayer") for p in players.values()):
        return "no_winner"
    ms = init.get("mapState") or {}
    land = 0
    for h in (ms.get("tileHexStates") or {}).values():
        t = first(h, "type", "tileType")
        if t is not None and int(t) in SCHEMA["tile_type"]:
            land += 1
    if land != 19:
        return "board"
    return None


def land_hexes(raw: RawGame) -> list[tuple[str, int, int, int, int]]:
    """(hex id, x, y, engine resource, number) for land tiles."""
    out = []
    for hid, h in raw.hexes.items():
        t = first(h, "type", "tileType")
        if t is None or int(t) not in SCHEMA["tile_type"]:
            continue
        out.append((hid, int(h["x"]), int(h["y"]), SCHEMA["tile_type"][int(t)], int(first(h, "diceNumber", "number", default=0) or 0)))
    return out


def build_board(raw: RawGame, mapper: Mapper):
    tile_res = [0] * 19
    tile_num = [0] * 19
    hex_tile = {}
    for hid, x, y, res, num in land_hexes(raw):
        t = mapper.tile(x, y)
        if t is None:
            raise ReplayError("board", f"hex {hid} off board")
        tile_res[t] = res
        tile_num[t] = 0 if res == 5 else num
        hex_tile[str(hid)] = t
    ports = []
    for p in raw.ports:
        k = SCHEMA["port_type"].get(int(first(p, "type", "portType", default=-1)))
        if k is None:
            continue
        e = mapper.edge(int(p["x"]), int(p["y"]), int(p["z"]))
        if e is None:
            raise ReplayError("board", "harbor edge off board")
        ports.append((e, k))
    return tile_res, tile_num, ports, hex_tile


class ReplayError(Exception):
    def __init__(self, kind: str, msg: str = "", progress: int = 0):
        super().__init__(f"{kind}: {msg}")
        self.kind = kind
        self.progress = progress


def _sorted_logs(sc: dict) -> list[dict]:
    items = []
    for k, v in (sc.get("gameLogState") or {}).items():
        text = (v or {}).get("text") or {}
        try:
            kid = int(k)
        except (TypeError, ValueError):
            kid = 0
        items.append((kid, text))
    items.sort(key=lambda kv: kv[0])
    return [t for _, t in items]


def canonical_events(raw: RawGame, mapper: Mapper, hex_tile: dict) -> list[dict]:
    """Turn raw Colonist events into engine-level events in seat indices and engine coordinates."""
    seat = raw.seat_of
    corner_xyz = {str(k): (int(v["x"]), int(v["y"]), int(v["z"])) for k, v in raw.corners.items() if "x" in v}
    edge_xyz = {str(k): (int(v["x"]), int(v["y"]), int(v["z"])) for k, v in raw.edges.items() if "x" in v}
    corner_state: dict[str, tuple] = {}
    edge_state: dict[str, int] = {}
    out: list[dict] = []
    turns = None
    cur_color = None
    known_offers: dict[str, dict] = {}

    def sid(color):
        if color is None or int(color) not in seat:
            raise ReplayError("schema", f"unknown player color {color}")
        return seat[int(color)]

    for ev in raw.events:
        sc = ev.get("stateChange") or {}
        cs = sc.get("currentState") or {}
        logs = _sorted_logs(sc)

        # Turn change / end of previous turn.
        ct = cs.get("completedTurns")
        tc = cs.get("currentTurnPlayerColor")
        turn_changed = False
        if ct is not None and turns is not None and ct > turns:
            turn_changed = True
        if tc is not None and cur_color is not None and int(tc) != cur_color:
            turn_changed = True
        if turn_changed and cur_color is not None and int(cur_color) in seat:
            out.append({"k": "end", "p": sid(cur_color)})
        if ct is not None:
            turns = ct
        if tc is not None:
            cur_color = int(tc)

        # Order inside one stateChange must match the engine: dice → discard →
        # (dev play) → robber → steal → bank/buy → builds → trade → yop/mono.
        for t in logs:
            if t.get("type") == SCHEMA["log_dice"]:
                d1 = first(t, "firstDice", "dice1")
                d2 = first(t, "secondDice", "dice2")
                if d1 is None or d2 is None:
                    raise ReplayError("schema", "dice log missing faces")
                p = first(t, "playerColor", default=cur_color)
                out.append({"k": "dice", "d": [int(d1), int(d2)], "p": sid(p) if p is not None else -1})

        for t in logs:
            if t.get("type") == SCHEMA["log_discard"]:
                out.extend(_log_event(t, sid))

        for t in logs:
            if t.get("type") == SCHEMA["log_dev_played"]:
                out.extend(_log_event(t, sid))

        rob = (sc.get("mechanicRobberState") or {}).get("locationTileIndex")
        if rob is None:
            rob_log = next((t for t in logs if t.get("type") == SCHEMA["log_robber"]), None)
            # Robber tile is usually only in mechanicRobberState; log carries tileInfo only.
            _ = rob_log
        if rob is not None:
            tile = hex_tile.get(str(rob))
            if tile is None:
                raise ReplayError("schema", f"robber on unknown hex {rob}")
            rob_p = cur_color
            for t in logs:
                if t.get("type") in (SCHEMA["log_robber"], SCHEMA["log_dev_played"]):
                    if first(t, "playerColor") is not None:
                        rob_p = first(t, "playerColor")
                        break
            out.append({"k": "robber", "t": tile, "p": sid(rob_p) if rob_p is not None and int(rob_p) in seat else -1})

        steal_log = next((t for t in logs if t.get("type") == SCHEMA["log_steal"]), None)
        if steal_log is not None:
            thief = first(steal_log, "playerColorThief", "playerColor")
            victim = first(steal_log, "playerColorVictim", "victimColor")
            gain = next((t for t in logs if t.get("type") == SCHEMA["log_steal_gain"]), None)
            lose = next((t for t in logs if t.get("type") == SCHEMA["log_steal_lose"]), None)
            cards = _res_list((gain or {}).get("cardEnums") or (lose or {}).get("cardEnums"))
            if victim is not None and thief is not None:
                out.append({"k": "steal", "p": sid(thief), "victim": sid(victim), "r": cards[0] if cards else None})

        for t in logs:
            if t.get("type") in (SCHEMA["log_bank_trade"], SCHEMA["log_dev_bought"]):
                out.extend(_log_event(t, sid))

        mstate = sc.get("mapState") or {}
        for cid, c in (mstate.get("tileCornerStates") or {}).items():
            bt = c.get("buildingType")
            owner = c.get("owner")
            prev = corner_state.get(str(cid))
            # City upgrades often omit owner and only set buildingType=2.
            if owner is None and prev is not None:
                owner = prev[0]
            if owner is None or bt is None:
                continue
            new_state = (owner, bt)
            corner_state[str(cid)] = new_state
            if prev == new_state:
                continue
            xyz = corner_xyz.get(str(cid)) or ((int(c["x"]), int(c["y"]), int(c["z"])) if "x" in c else None)
            if xyz is None:
                raise ReplayError("schema", f"corner {cid} has no coordinates")
            v = mapper.vertex(*xyz)
            if v is None:
                raise ReplayError("coords", f"corner {cid} off board")
            if prev is not None and int(bt) == SCHEMA["building_city"] and int(prev[1]) == SCHEMA["building_settlement"]:
                kind = "city"
            elif int(bt) == SCHEMA["building_city"] and (prev is None or int(prev[1]) != SCHEMA["building_city"]):
                kind = "city"
            else:
                kind = "settle"
            out.append({"k": kind, "p": sid(owner), "v": v})
        for eid, e in (mstate.get("tileEdgeStates") or {}).items():
            owner = e.get("owner")
            if owner is None or edge_state.get(str(eid)) == owner:
                continue
            edge_state[str(eid)] = owner
            xyz = edge_xyz.get(str(eid)) or ((int(e["x"]), int(e["y"]), int(e["z"])) if "x" in e else None)
            if xyz is None:
                raise ReplayError("schema", f"edge {eid} has no coordinates")
            ed = mapper.edge(*xyz)
            if ed is None:
                raise ReplayError("coords", f"edge {eid} off board")
            out.append({"k": "road", "p": sid(owner), "e": ed})

        # Domestic trade state diffs + completion logs.
        ts = sc.get("tradeState") or {}
        for oid, off in (ts.get("activeOffers") or {}).items():
            if not off:
                continue
            if off.get("creator") is not None and off.get("offeredResources") is not None:
                if _has_skip_resources(off.get("offeredResources")) or _has_skip_resources(off.get("wantedResources")):
                    known_offers[str(oid)] = {"skip": True}
                    continue
                try:
                    give = _cards(off.get("offeredResources"))
                    get = _cards(off.get("wantedResources"))
                except ReplayError:
                    known_offers[str(oid)] = {"skip": True}
                    continue
                known_offers[str(oid)] = {
                    "skip": False,
                    "creator": sid(off["creator"]),
                    "give": give,
                    "get": get,
                    "responses": {int(k): int(v) for k, v in (off.get("playerResponses") or {}).items()},
                    "counter_of": off.get("counterOfferInResponseToTradeId"),
                }
                out.append(
                    {
                        "k": "offer",
                        "id": str(oid),
                        "p": sid(off["creator"]),
                        "give": give,
                        "get": get,
                        "counter_of": off.get("counterOfferInResponseToTradeId"),
                    }
                )
            # Partial response updates (creator/resources often omitted).
            pr = off.get("playerResponses") or {}
            if pr and str(oid) in known_offers and not known_offers[str(oid)].get("skip"):
                prev = known_offers[str(oid)].setdefault("responses", {})
                for col_s, resp in pr.items():
                    col = int(col_s)
                    resp = int(resp)
                    if prev.get(col) == resp:
                        continue
                    prev[col] = resp
                    if col not in seat:
                        continue
                    if resp == SCHEMA["trade_resp_pending"]:
                        continue
                    out.append(
                        {
                            "k": "trespond",
                            "id": str(oid),
                            "p": seat[col],
                            "resp": resp,
                            "offer_p": known_offers[str(oid)]["creator"],
                            "give": known_offers[str(oid)]["give"],
                            "get": known_offers[str(oid)]["get"],
                        }
                    )

        handled = {
            SCHEMA["log_dice"],
            SCHEMA["log_discard"],
            SCHEMA["log_dev_played"],
            SCHEMA["log_robber"],
            SCHEMA["log_steal"],
            SCHEMA["log_steal_lose"],
            SCHEMA["log_steal_gain"],
            SCHEMA["log_bank_trade"],
            SCHEMA["log_dev_bought"],
        }
        for t in logs:
            if t.get("type") not in handled:
                out.extend(_log_event(t, sid))

    return out


def _log_event(t: dict, sid) -> list[dict]:
    ty = t.get("type")
    if ty == SCHEMA["log_bank_trade"]:
        if _has_skip_resources(first(t, "givenCardEnums", "offeredCards")) or _has_skip_resources(
            first(t, "receivedCardEnums", "wantedCards")
        ):
            return []
        p = sid(first(t, "playerColor"))
        return [
            {
                "k": "bank",
                "p": p,
                "give": _cards(first(t, "givenCardEnums", "offeredCards")),
                "get": _cards(first(t, "receivedCardEnums", "wantedCards")),
            }
        ]
    if ty == SCHEMA["log_player_trade"]:
        if _has_skip_resources(first(t, "givenCardEnums", "offeredCards")) or _has_skip_resources(
            first(t, "receivedCardEnums", "wantedCards")
        ):
            return []
        a = sid(first(t, "playerColor"))
        b = sid(first(t, "acceptingPlayerColor", "tradePartnerColor", "playerColorAccepting"))
        return [
            {
                "k": "ptrade",
                "a": a,
                "b": b,
                "give": _cards(first(t, "givenCardEnums", "offeredCards")),
                "get": _cards(first(t, "receivedCardEnums", "wantedCards")),
            }
        ]
    if ty == SCHEMA["log_dev_played"]:
        card = SCHEMA["dev_card"].get(int(first(t, "cardEnum", default=-1)))
        if card is None or card == 1:
            return []
        return [{"k": "play", "p": sid(first(t, "playerColor")), "card": card}]
    if ty == SCHEMA["log_dev_bought"]:
        return [{"k": "buy_dev", "p": sid(first(t, "playerColor"))}]
    if ty == SCHEMA["log_discard"]:
        return [{"k": "discard", "p": sid(first(t, "playerColor")), "cards": _res_list(first(t, "cardEnums", "cards"))}]
    if ty == SCHEMA["log_monopoly"]:
        return [{"k": "mono", "p": sid(first(t, "playerColor")), "r": SCHEMA["resource"][int(first(t, "cardEnum"))]}]
    if ty == SCHEMA["log_steal"]:
        thief = first(t, "playerColorThief", "playerColor")
        victim = first(t, "playerColorVictim", "victimColor")
        if victim is None or thief is None:
            return []
        return [{"k": "steal", "p": sid(thief), "victim": sid(victim), "r": None}]
    if ty == SCHEMA["log_steal_lose"]:
        # Paired with steal_gain; resource is filled when both are seen in order via steal event.
        return []
    if ty == SCHEMA["log_steal_gain"]:
        return []
    if ty == SCHEMA["log_yop"]:
        return [{"k": "yop", "p": sid(first(t, "playerColor")), "r": _res_list(first(t, "cardEnums", "cards"))}]
    # Trade offers come from tradeState diffs (they carry offer ids and responses).
    return []


def resolve_dev_buys(events: list[dict], vp_cards_by_seat: dict[int, int], bought_types: dict[int, list[int]] | None = None) -> None:
    """Fill the hidden card type of each purchase, so that later plays are legal.

    A played card is matched to the earliest unmatched purchase by the same seat in an earlier turn.
    Unmatched purchases become VP cards up to the final VP-card count, then any type still in the deck.
    When `bought_types` is set (seat -> card types in buy order from the log), those are preferred.
    """
    turn = 0
    open_buys: dict[int, list[tuple[int, dict]]] = {s: [] for s in range(4)}
    left = [14, 5, 2, 2, 2]
    buy_i = {s: 0 for s in range(4)}
    for ev in events:
        if ev["k"] == "end":
            turn += 1
        elif ev["k"] == "buy_dev":
            ev["card"] = None
            if bought_types and buy_i[ev["p"]] < len(bought_types.get(ev["p"], [])):
                ev["card"] = bought_types[ev["p"]][buy_i[ev["p"]]]
                buy_i[ev["p"]] += 1
                left[ev["card"]] -= 1
            else:
                open_buys[ev["p"]].append((turn, ev))
        elif ev["k"] == "play":
            if any(b[1].get("card") == ev["card"] for b in open_buys[ev["p"]]):
                # Prefer unmatched None buys; if card already assigned via bought_types, skip.
                pass
            cand = [b for b in open_buys[ev["p"]] if b[0] < turn and b[1].get("card") is None]
            if cand:
                b = cand[0]
                open_buys[ev["p"]].remove(b)
                b[1]["card"] = ev["card"]
                left[ev["card"]] -= 1
            elif not any(True for e in events if e.get("k") == "buy_dev" and e.get("p") == ev["p"] and e.get("card") == ev["card"]):
                # Purchase already typed via bought_types.
                pass
    for s, buys in open_buys.items():
        n_vp = vp_cards_by_seat.get(s, 0)
        for _, ev in buys:
            if ev.get("card") is not None:
                continue
            if n_vp > 0 and left[1] > 0:
                ev["card"] = 1
                left[1] -= 1
                n_vp -= 1
            else:
                order = [0, 2, 3, 4, 1]
                k = next((x for x in order if left[x] > 0), 0)
                ev["card"] = k
                left[k] -= 1


def extract_bought_dev_types(raw: RawGame) -> dict[int, list[int]]:
    """Seat -> list of engine card types in purchase order.

    On each bank-length drop, the buy log names the seat and the seat's hand snapshot
    lists face-up cards; the multiset difference versus that seat's previous hand is the buy.
    """
    seat = raw.seat_of
    out: dict[int, list[int]] = {s: [] for s in range(4)}
    prev_bank_len = None
    prev_hand: dict[int, list[int]] = {c: [] for c in seat}
    for ev in raw.events:
        sc = ev.get("stateChange") or {}
        mdev = sc.get("mechanicDevelopmentCardsState")
        if not mdev:
            continue
        logs = _sorted_logs(sc)
        bank = (mdev.get("bankDevelopmentCards") or {}).get("cards")
        new_hands: dict[int, list[int]] = {}
        bought_turn: dict[int, list[int]] = {}
        for col_s, ps in (mdev.get("players") or {}).items():
            col = int(col_s)
            if col not in seat:
                continue
            cards = (ps.get("developmentCards") or {}).get("cards")
            if cards is not None:
                new_hands[col] = [SCHEMA["dev_card"][c] for c in cards if c in SCHEMA["dev_card"]]
            bt = ps.get("developmentCardsBoughtThisTurn") or []
            if bt:
                bought_turn[col] = [SCHEMA["dev_card"][c] for c in bt if c in SCHEMA["dev_card"]]
        # First bank snapshot seeds the length so the next drop counts as a buy.
        if bank is not None and prev_bank_len is None:
            prev_bank_len = len(bank)
            for col, typed in new_hands.items():
                prev_hand[col] = typed
            # If this snapshot is already a buy (bank < 25 and buy log present), record it.
            if len(bank) < 25:
                for t in logs:
                    if t.get("type") == SCHEMA["log_dev_bought"]:
                        col = int(first(t, "playerColor"))
                        if col in bought_turn and bought_turn[col]:
                            out[seat[col]].append(bought_turn[col][-1])
                        elif col in new_hands and new_hands[col]:
                            out[seat[col]].append(new_hands[col][-1])
            continue
        if bank is not None and prev_bank_len is not None and len(bank) < prev_bank_len:
            buyer_col = None
            for t in logs:
                if t.get("type") == SCHEMA["log_dev_bought"]:
                    buyer_col = first(t, "playerColor")
                    break
            if buyer_col is not None and int(buyer_col) in seat:
                col = int(buyer_col)
                if col in bought_turn and bought_turn[col]:
                    out[seat[col]].append(bought_turn[col][-1])
                else:
                    typed = new_hands.get(col, prev_hand.get(col, []))
                    old = list(prev_hand.get(col, []))
                    old_counts = {k: old.count(k) for k in set(old)}
                    added = []
                    for card in typed:
                        if old_counts.get(card, 0) > 0:
                            old_counts[card] -= 1
                        else:
                            added.append(card)
                    if added:
                        out[seat[col]].append(added[-1])
                    elif typed:
                        out[seat[col]].append(typed[-1])
        if bank is not None:
            prev_bank_len = len(bank)
        for col, typed in new_hands.items():
            prev_hand[col] = typed
    return out


# ---------------------------------------------------------------- synthetic files (tests)


def inverse_maps(conv: Convention):
    """Engine index -> Colonist (x, y, z) under `conv` for tiles, corners, and edges."""
    eng_tiles = np.asarray(TOPO["tile_xy"])
    land = [(q, r) for q in range(-2, 3) for r in range(-2, 3) if abs(q + r) <= 2]
    land_xy = [from_axial(conv.system, q, r) for q, r in land]
    m = Mapper(conv, land_xy)
    assert m.ok
    tile_xy = {m.tile(x, y): (x, y) for x, y in land_xy}
    corner = {}
    edge = {}
    for q in range(-4, 5):
        for r in range(-4, 5):
            if abs(q + r) > 4:
                continue
            try:
                x, y = from_axial(conv.system, q, r)
            except ValueError:
                continue
            for z in (0, 1):
                v = m.vertex(x, y, z)
                if v is not None and v not in corner:
                    corner[v] = (x, y, z)
            for z in (0, 1, 2):
                e = m.edge(x, y, z)
                if e is not None and e not in edge:
                    edge[e] = (x, y, z)
    assert len(tile_xy) == 19 and len(corner) == 54 and len(edge) == 72, (len(tile_xy), len(corner), len(edge))
    _ = eng_tiles
    return tile_xy, corner, edge
