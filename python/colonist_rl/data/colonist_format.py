"""Colonist game-file format: schema assumptions, coordinate mapping, and canonical events.

The public README of the 43k dataset gives only part of the schema. Every assumption about key
names and enums is in `SCHEMA`, so that a change to match the real files is made in one place.
Coordinate conventions are not guessed: `calibrate` tries each supported convention and keeps the
one under which the most games replay legally.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from colonist_rl import catan_engine as ce

C = ce.constants()
TOPO = ce.topology_arrays()

SCHEMA = {
    # Colonist resource enum -> engine resource (engine: 0 wood, 1 brick, 2 sheep, 3 wheat, 4 ore).
    "resource": {1: 1, 2: 2, 3: 3, 4: 4, 5: 0},
    # Colonist tile type -> engine resource (5 = desert). Types outside this map are sea tiles.
    "tile_type": {0: 5, 1: 1, 2: 2, 3: 3, 4: 4, 5: 0},
    # Colonist port type -> engine harbor kind (5 = generic 3:1).
    "port_type": {1: 5, 2: 1, 3: 2, 4: 3, 5: 4, 6: 0},
    # Colonist dev card enum -> engine dev card (0 knight, 1 VP, 2 road building, 3 YoP, 4 monopoly).
    "dev_card": {10: 0, 11: 0, 12: 4, 13: 1, 14: 2, 15: 3},
    "building_settlement": 1,
    "building_city": 2,
    "log_bank_trade": 14,
    "log_player_trade": 15,
    "log_dev_played": 20,
    "log_dev_bought": 22,
    "log_discard": 55,
    "log_monopoly": 86,
    "log_steal": (16, 17),
    "log_yop": (21, 47, 116),
    "log_winner": 45,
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
        r = SCHEMA["resource"].get(int(c))
        if r is not None:
            out[r] += 1
    return out


def _res_list(lst) -> list[int]:
    return [SCHEMA["resource"][int(c)] for c in (lst or []) if int(c) in SCHEMA["resource"]]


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
        # README: keys are 0 settlements, 1 cities, 2 largest army, 3 longest road, 4 VP cards.
        s = int(vps.get("0", 0)) + 2 * int(vps.get("1", 0)) + 2 * int(vps.get("2", 0)) + 2 * int(vps.get("3", 0)) + int(vps.get("4", 0))
        final_vp[col] = s
        vp_cards[col] = int(vps.get("4", 0))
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
    )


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
    def __init__(self, kind: str, msg: str = ""):
        super().__init__(f"{kind}: {msg}")
        self.kind = kind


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

    def sid(color):
        if color is None or int(color) not in seat:
            raise ReplayError("schema", f"unknown player color {color}")
        return seat[int(color)]

    for ev in raw.events:
        sc = ev.get("stateChange") or {}
        cs = sc.get("currentState") or {}
        # Turn change.
        ct = cs.get("completedTurns")
        tc = cs.get("currentTurnPlayerColor")
        if (ct is not None and turns is not None and ct > turns) or (tc is not None and cur_color is not None and int(tc) != cur_color):
            out.append({"k": "end", "p": sid(cur_color) if cur_color is not None else -1})
        if ct is not None:
            turns = ct
        if tc is not None:
            cur_color = int(tc)
        # Dice.
        ds = sc.get("diceState") or {}
        if ds.get("diceThrown") and ds.get("dice1") is not None:
            out.append({"k": "dice", "d": [int(ds["dice1"]), int(ds["dice2"])], "p": sid(cur_color) if cur_color is not None else -1})
        logs = [(int(k) if str(k).isdigit() else 0, v.get("text") or {}) for k, v in (sc.get("gameLogState") or {}).items()]
        logs.sort(key=lambda kv: kv[0])
        early = (SCHEMA["log_dev_played"], SCHEMA["log_dev_bought"], SCHEMA["log_bank_trade"], SCHEMA["log_player_trade"], SCHEMA["log_discard"])
        for _, t in logs:
            if t.get("type") in early:
                out.extend(_log_event(t, sid))
        mstate = sc.get("mapState") or {}
        rob = (sc.get("mechanicRobberState") or {}).get("locationTileIndex")
        if rob is not None:
            tile = hex_tile.get(str(rob))
            if tile is None:
                raise ReplayError("schema", f"robber on unknown hex {rob}")
            out.append({"k": "robber", "t": tile, "p": sid(cur_color) if cur_color is not None else -1})
        for cid, c in (mstate.get("tileCornerStates") or {}).items():
            owner, bt = c.get("owner"), c.get("buildingType")
            if owner is None or bt is None:
                continue
            prev = corner_state.get(str(cid))
            corner_state[str(cid)] = (owner, bt)
            if prev == (owner, bt):
                continue
            xyz = corner_xyz.get(str(cid)) or ((int(c["x"]), int(c["y"]), int(c["z"])) if "x" in c else None)
            if xyz is None:
                raise ReplayError("schema", f"corner {cid} has no coordinates")
            v = mapper.vertex(*xyz)
            if v is None:
                raise ReplayError("coords", f"corner {cid} off board")
            kind = "city" if int(bt) == SCHEMA["building_city"] else "settle"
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
        for _, t in logs:
            if t.get("type") not in early:
                out.extend(_log_event(t, sid))
    return out


def _log_event(t: dict, sid) -> list[dict]:
    ty = t.get("type")
    if ty == SCHEMA["log_bank_trade"]:
        p = sid(first(t, "playerColor"))
        return [{"k": "bank", "p": p, "give": _cards(first(t, "givenCardEnums", "offeredCards")), "get": _cards(first(t, "receivedCardEnums", "wantedCards"))}]
    if ty == SCHEMA["log_player_trade"]:
        a = sid(first(t, "playerColor"))
        b = sid(first(t, "acceptingPlayerColor", "tradePartnerColor", "playerColorAccepting"))
        return [{"k": "ptrade", "a": a, "b": b, "give": _cards(first(t, "givenCardEnums", "offeredCards")), "get": _cards(first(t, "receivedCardEnums", "wantedCards"))}]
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
    if ty in SCHEMA["log_steal"]:
        thief = first(t, "playerColorThief", "playerColor")
        victim = first(t, "playerColorVictim", "victimColor")
        if victim is None:
            return []
        cards = _res_list(first(t, "cardEnums", default=[first(t, "cardEnum")] if first(t, "cardEnum") is not None else []))
        return [{"k": "steal", "p": sid(thief), "victim": sid(victim), "r": cards[0] if cards else None}]
    if ty in SCHEMA["log_yop"]:
        return [{"k": "yop", "p": sid(first(t, "playerColor")), "r": _res_list(first(t, "cardEnums", "cards"))}]
    return []


def resolve_dev_buys(events: list[dict], vp_cards_by_seat: dict[int, int]) -> None:
    """Fill the hidden card type of each purchase, so that later plays are legal.

    A played card is matched to the earliest unmatched purchase by the same seat in an earlier turn.
    Unmatched purchases become VP cards up to the final VP-card count, then any type still in the deck.
    """
    turn = 0
    open_buys: dict[int, list[tuple[int, dict]]] = {s: [] for s in range(4)}
    left = [14, 5, 2, 2, 2]
    for ev in events:
        if ev["k"] == "end":
            turn += 1
        elif ev["k"] == "buy_dev":
            ev["card"] = None
            open_buys[ev["p"]].append((turn, ev))
        elif ev["k"] == "play":
            cand = [b for b in open_buys[ev["p"]] if b[0] < turn]
            if not cand:
                raise ReplayError("dev", "card played without an earlier purchase")
            b = cand[0]
            open_buys[ev["p"]].remove(b)
            b[1]["card"] = ev["card"]
            left[ev["card"]] -= 1
    for s, buys in open_buys.items():
        n_vp = vp_cards_by_seat.get(s, 0)
        for _, ev in buys:
            if n_vp > 0 and left[1] > 0:
                ev["card"] = 1
                left[1] -= 1
                n_vp -= 1
            else:
                k = int(np.argmax([left[0], 0, left[2], left[3], left[4]]))
                ev["card"] = k
                left[k] -= 1


# ---------------------------------------------------------------- synthetic files (tests)


def inverse_maps(conv: Convention):
    """Engine index -> Colonist (x, y, z) under `conv` for tiles, corners, and edges."""
    eng_tiles = np.asarray(TOPO["tile_xy"])
    # Engine cube coordinates are not exported; recover axial coordinates by fitting the frame.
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
