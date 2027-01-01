"""Validate the 43k Colonist games by replay through the Rust engine and export imitation samples.

Each game is converted to canonical events (see `colonist_format`) and replayed with the engine's
legality checks. A game is accepted only when every action is legal, the engine winner equals the
recorded winner, and the winner's VP total matches. Samples are taken from the acting seat's view
only (hidden information stays hidden).

Legal note: Colonist.io terms forbid scraping or using their platform data to train AI without
written permission from Colonist. This loader is for optional local research only when you have
rights to the files; do not use it to circumvent those terms.

Usage:
    python -m colonist_rl.data.dataset_43k --games data/games --out data/43k_samples.npz
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from colonist_rl import catan_engine as ce
from colonist_rl.data.colonist_format import (
    DEFAULT_CONVENTION,
    SCHEMA,
    Convention,
    Mapper,
    RawGame,
    ReplayError,
    all_conventions,
    build_board,
    canonical_events,
    inverse_maps,
    land_hexes,
    parse_raw,
    resolve_dev_buys,
)

C = ce.constants()
OBS_KEYS = ["tiles", "verts", "edges", "glob", "priv"]
PLAY_ACTION = {0: C["A_KNIGHT"], 2: C["A_PLAY_ROAD_BUILDING"], 3: C["A_PLAY_YEAR_OF_PLENTY"], 4: C["A_PLAY_MONOPOLY"]}
EXPECT = {
    "dice": {"PreRoll"},
    "settle": {"SetupSettlement", "Main"},
    "road": {"SetupRoad", "Main", "RoadBuilding"},
    "city": {"Main"},
    "robber": {"MoveRobber"},
    "steal": {"Steal"},
    "discard": {"Discard"},
    "bank": {"Main"},
    "ptrade": {"Main", "PreRoll"},
    "buy_dev": {"Main"},
    "play": {"PreRoll", "Main"},
    "yop": {"YearOfPlenty"},
    "mono": {"Monopoly"},
}


def trade_index(give: int, get: int) -> int:
    return C["A_TRADE"] + give * 4 + (get - 1 if get > give else get)


class Replayer:
    def __init__(self, raw: RawGame, conv: Convention, sample_rate: float = 0.0, seed: int = 0):
        land = land_hexes(raw)
        if len(land) != 19:
            raise ReplayError("board", f"{len(land)} land hexes")
        mapper = Mapper(conv, [(x, y) for _, x, y, _, _ in land])
        if not mapper.ok:
            raise ReplayError("coords", "hexes do not fit the board")
        tile_res, tile_num, ports, hex_tile = build_board(raw, mapper)
        self.raw = raw
        self.events = canonical_events(raw, mapper, hex_tile)
        resolve_dev_buys(self.events, {raw.seat_of[c]: n for c, n in raw.vp_cards.items() if c in raw.seat_of})
        self.g = ce.Game.from_board(tile_res, tile_num, ports, seed, False, False)
        self.sample_rate = sample_rate
        self.rng = random.Random(seed)
        self.samples: list[tuple[dict, int, int]] = []
        self.done = 0
        self.notes = Counter()

    # -- engine helpers
    def do(self, a: int, seat: int | None = None, record: bool = True):
        g = self.g
        if seat is not None and seat >= 0 and g.acting_seat() != seat:
            raise ReplayError("seat", f"{ce.describe_action(a)} by seat {seat}, engine wants {g.acting_seat()} in {g.phase()}")
        if not g.is_legal(a):
            raise ReplayError("illegal", f"{ce.describe_action(a)} by seat {g.acting_seat()} in {g.phase()}")
        if record and self.sample_rate > 0 and g.num_legal() > 1 and self.rng.random() < self.sample_rate:
            s = g.acting_seat()
            self.samples.append((g.observe(s), a, s))
        g.apply(a)

    def hands(self) -> list[list[int]]:
        return json.loads(self.g.state_json())["hands"]

    def settle_forced(self, kind: str, p: int):
        """Play single forced moves that the log does not show, until the engine reaches a phase that
        fits the next event."""
        g = self.g
        for _ in range(8):
            ph = g.phase()
            if ph in EXPECT[kind]:
                if kind == "dice" and p >= 0 and g.acting_seat() != p:
                    raise ReplayError("seat", f"dice for seat {p}, engine wants {g.acting_seat()}")
                return
            if kind == "dice" and ph == "Main" and p >= 0 and g.acting_seat() != p:
                self.do(C["A_END_TURN"])
                self.notes["implicit_end_turn"] += 1
                continue
            legal = g.legal_actions()
            if len(legal) == 1 and legal[0] != C["A_ROLL"]:
                if ph == "Steal":
                    self.notes["steal_unlogged"] += 1
                self.do(legal[0], record=False)
                continue
            if ph == "PreRoll":
                raise ReplayError("missing_dice", f"{kind} before a roll")
            raise ReplayError("desync", f"{kind} event in phase {ph}")
        raise ReplayError("desync", f"{kind}: no progress")

    # -- main loop
    def run(self):
        ev = self.events
        i = 0
        g = self.g
        while i < len(ev):
            e = ev[i]
            k = e["k"]
            if g.is_over():
                break
            if k == "end":
                ph = g.phase()
                if ph in ("SetupSettlement", "SetupRoad", "PreRoll"):
                    i += 1
                    continue
                while g.phase() != "Main":
                    legal = g.legal_actions()
                    if len(legal) != 1:
                        raise ReplayError("desync", f"turn end in phase {g.phase()}")
                    self.do(legal[0], record=False)
                self.do(C["A_END_TURN"])
                i += 1
                continue
            if k == "ptrade":
                try:
                    g.external_trade(e["a"], e["b"], e["give"], e["get"])
                except ValueError as err:
                    raise ReplayError("trade", str(err))
                i += 1
                continue
            self.settle_forced(k, e.get("p", -1))
            if k == "dice":
                g.force_dice(*e["d"])
                self.do(C["A_ROLL"], e["p"])
            elif k == "settle":
                self.do(C["A_SETTLE"] + e["v"], e["p"])
            elif k == "city":
                self.do(C["A_CITY"] + e["v"], e["p"])
            elif k == "road":
                self.do(C["A_ROAD"] + e["e"], e["p"])
            elif k == "robber":
                self.do(C["A_ROBBER"] + e["t"], e["p"])
            elif k == "steal":
                rel = (e["victim"] - e["p"]) % 4
                if rel == 0:
                    raise ReplayError("schema", "steal from self")
                if e["r"] is not None:
                    g.force_steal(e["r"])
                else:
                    self.notes["steal_hidden"] += 1
                self.do(C["A_STEAL"] + rel - 1, e["p"])
            elif k == "discard":
                lists: dict[int, list[int]] = {}
                j = i
                while j < len(ev) and ev[j]["k"] == "discard":
                    lists.setdefault(ev[j]["p"], []).extend(ev[j]["cards"])
                    j += 1
                while g.phase() == "Discard":
                    s = g.acting_seat()
                    if not lists.get(s):
                        raise ReplayError("discard", f"seat {s} must discard but the log has no cards")
                    self.do(C["A_DISCARD"] + lists[s].pop(0), s)
                if any(lists.values()):
                    raise ReplayError("discard", "more discards logged than the engine asks for")
                i = j
                continue
            elif k == "bank":
                self.bank_trade(e)
            elif k == "buy_dev":
                g.force_dev(e["card"])
                self.do(C["A_BUY_DEV"], e["p"])
            elif k == "play":
                self.do(PLAY_ACTION[e["card"]], e["p"])
            elif k == "yop":
                for r in e["r"]:
                    if g.phase() != "YearOfPlenty":
                        raise ReplayError("desync", "extra Year of Plenty pick")
                    self.do(C["A_CHOOSE"] + r, e["p"])
            elif k == "mono":
                self.do(C["A_CHOOSE"] + e["r"], e["p"])
            self.done += 1
            i += 1
        return self.verdict()

    def bank_trade(self, e):
        p = e["p"]
        give, get = list(e["give"]), list(e["get"])
        for r_get in range(5):
            for _ in range(get[r_get]):
                opts = [x for x in range(5) if give[x] > 0 and x != r_get and self.g.is_legal(trade_index(x, r_get))]
                if not opts:
                    raise ReplayError("trade", "bank trade not legal for the engine")
                x = max(opts, key=lambda r: give[r])
                before = self.hands()[p][x]
                self.do(trade_index(x, r_get), p)
                give[x] -= before - self.hands()[p][x]
        if any(v != 0 for v in give):
            raise ReplayError("trade", f"bank trade cost differs from the log ({give})")

    def verdict(self) -> dict:
        g, raw = self.g, self.raw
        if raw.winner_color is None:
            raise ReplayError("no_winner", "file has no winner")
        ws = raw.seat_of.get(raw.winner_color)
        if not g.is_over():
            raise ReplayError("not_finished", f"engine VP {g.vp()} at the end of the log")
        if g.winner() != ws:
            raise ReplayError("winner_mismatch", f"engine {g.winner()} file {ws}")
        if raw.final_vp.get(raw.winner_color) not in (None, 0) and raw.final_vp[raw.winner_color] != g.vp()[ws]:
            raise ReplayError("vp_mismatch", f"engine {g.vp()[ws]} file {raw.final_vp[raw.winner_color]}")
        return {"winner": ws, "vp": g.vp(), "events": self.done}


def replay_doc(doc: dict, conv: Convention, sample_rate: float = 0.0, seed: int = 0):
    raw = parse_raw(doc)
    if len(raw.colors) != 4:
        raise ReplayError("players", f"{len(raw.colors)} players")
    rp = Replayer(raw, conv, sample_rate, seed)
    res = rp.run()
    return rp, res


def calibrate(docs: list[dict], conventions=None) -> tuple[Convention, list[tuple[str, int, int]]]:
    """Choose the coordinate convention under which the most games replay."""
    scores = []
    first_land = None
    for d in docs:
        try:
            first_land = [(x, y) for _, x, y, _, _ in land_hexes(parse_raw(d))]
            break
        except Exception:
            continue
    for conv in conventions or all_conventions():
        if first_land is not None and not Mapper(conv, first_land).ok:
            continue
        ok = progress = 0
        for d in docs:
            try:
                rp, _ = replay_doc(d, conv)
                ok += 1
                progress += rp.done
            except ReplayError as err:
                progress += getattr(err, "progress", 0)
            except Exception:
                pass
        scores.append((conv, ok, progress))
    if not scores:
        raise ReplayError("coords", "no convention fits the hexes")
    scores.sort(key=lambda s: (s[1], s[2]), reverse=True)
    return scores[0][0], [(c.label(), o, p) for c, o, p in scores[:5]]


# ---------------------------------------------------------------- batch processing


def _work(job):
    path, conv, sample_rate, seed = job
    try:
        doc = json.loads(Path(path).read_text())
        rp, res = replay_doc(doc, conv, sample_rate, seed)
    except ReplayError as err:
        return {"path": str(path), "ok": False, "kind": err.kind, "msg": str(err)}
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as err:
        return {"path": str(path), "ok": False, "kind": "schema", "msg": f"{type(err).__name__}: {err}"}
    out = {"path": str(path), "ok": True, "notes": dict(rp.notes), "turns": rp.raw.total_turns, **res}
    if rp.samples:
        arr = {k: np.concatenate([s[0][k] for s in rp.samples]).astype(np.float16) for k in OBS_KEYS}
        arr["mask"] = np.concatenate([s[0]["mask"] for s in rp.samples])
        arr["action"] = np.array([s[1] for s in rp.samples], dtype=np.int16)
        arr["winner_rel"] = np.array([(res["winner"] - s[2]) % 4 for s in rp.samples], dtype=np.int8)
        out["samples"] = arr
    return out


def run(games_dir: str, out: str, report: str, sample_rate: float, limit: int | None, workers: int, calib_games: int, seed: int):
    files = sorted(Path(games_dir).glob("*.json"))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"no game files in {games_dir}")
    t0 = time.time()
    calib_docs = [json.loads(p.read_text()) for p in files[:calib_games]]
    conv, top = calibrate(calib_docs)
    print(f"convention {conv.label()}; top candidates {top}", flush=True)
    jobs = [(p, conv, sample_rate, seed + i) for i, p in enumerate(files)]
    kinds = Counter()
    notes = Counter()
    examples: dict[str, str] = {}
    parts = []
    accepted = 0
    turns = []
    with mp.Pool(workers) as pool:
        for n, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=8)):
            if r["ok"]:
                accepted += 1
                notes.update(r["notes"])
                if r.get("turns"):
                    turns.append(r["turns"])
                if "samples" in r:
                    parts.append(r["samples"])
            else:
                kinds[r["kind"]] += 1
                examples.setdefault(r["kind"], f"{Path(r['path']).name}: {r['msg']}")
            if (n + 1) % 2000 == 0:
                print(f"{n + 1}/{len(files)} accepted {accepted}", flush=True)
    n_samples = 0
    if parts:
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        n_samples = len(data["action"])
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **data)
    write_report(report, files, accepted, kinds, notes, examples, conv, top, n_samples, turns, time.time() - t0, sample_rate)
    print(f"accepted {accepted}/{len(files)}; samples {n_samples}; {time.time() - t0:.0f}s")


def write_report(path, files, accepted, kinds, notes, examples, conv, top, n_samples, turns, secs, sample_rate):
    n = len(files)
    lines = [
        "# 43k dataset validation report",
        "",
        f"Files read: {n}. Games accepted: {accepted} ({100 * accepted / max(1, n):.1f}%). Time: {secs:.0f} s.",
        "",
        f"Coordinate convention found by calibration: `{conv.label()}`.",
        "",
        "Top calibration candidates (convention, games accepted, events replayed):",
        "",
        *[f"- `{c}`: {o}, {p}" for c, o, p in top],
        "",
        "## Rejections",
        "",
        "| Reason | Games | Example |",
        "|---|---|---|",
        *[f"| {k} | {v} | {examples.get(k, '')[:160].replace('|', '/')} |" for k, v in kinds.most_common()],
        "",
        "## Notes on accepted games",
        "",
        *[f"- {k}: {v}" for k, v in notes.most_common()],
        "",
        f"Mean recorded game length: {np.mean(turns):.1f} turns." if turns else "",
        "",
        f"Exported samples: {n_samples} (sample rate {sample_rate}, acting seat only, decisions with 2 or more legal actions).",
        "",
        "## Limits",
        "",
        "- The key names and enums in `SCHEMA` (python/colonist_rl/data/colonist_format.py) come from the public README.",
        "  If the rejection table shows many `schema` rows, change `SCHEMA` first.",
        "- Hidden steals and hidden purchases are filled in. A wrong fill causes a later illegal action, and the game is rejected.",
        "- Player-to-player trades are applied as hand changes. They are not in the action space, so they give no samples.",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- synthetic games for tests


REV_RES = {v: k for k, v in SCHEMA["resource"].items()}
REV_TILE = {v: k for k, v in SCHEMA["tile_type"].items()}
REV_PORT = {v: k for k, v in SCHEMA["port_type"].items()}
REV_DEV = {0: 11, 2: 14, 3: 15, 4: 12}


def synthetic_game(seed: int, conv: Convention = DEFAULT_CONVENTION, bots=("Balanced", "OwsPlus", "CityEngine", "RoadBuilder"),
                   colors=(2, 5, 3, 1), player_trades: bool = True) -> dict:
    """Play an engine game with bots and write it in the Colonist format that `SCHEMA` describes."""
    rng = random.Random(seed)
    tile_xy, corner_xyz, edge_xyz = inverse_maps(conv)
    g = ce.Game(seed, False, False)
    # Synthetic logs use `external_trade` for player trades. Engine domestic actions stay off so
    # the Colonist replay path stays the same.
    g.set_player_trade(False)
    st = json.loads(g.state_json())
    hex_ids = rng.sample(range(100, 200), 19)
    corner_ids = rng.sample(range(1000, 2000), 54)
    edge_ids = rng.sample(range(3000, 4000), 72)
    hexes = {str(hex_ids[t]): {"x": tile_xy[t][0], "y": tile_xy[t][1], "type": REV_TILE[st["tile_res"][t]], "diceNumber": st["tile_num"][t]} for t in range(19)}
    corners = {str(corner_ids[v]): {"x": corner_xyz[v][0], "y": corner_xyz[v][1], "z": corner_xyz[v][2]} for v in range(54)}
    edges = {str(edge_ids[e]): {"x": edge_xyz[e][0], "y": edge_xyz[e][1], "z": edge_xyz[e][2]} for e in range(72)}
    ports = {str(i): {"x": edge_xyz[e][0], "y": edge_xyz[e][1], "z": edge_xyz[e][2], "type": REV_PORT[k]} for i, (e, k) in enumerate(st["ports"])}
    events = [{"stateChange": {"currentState": {"completedTurns": 0, "currentTurnPlayerColor": colors[0]}}}]
    turns = 0
    log_id = 0

    def log(sc, text):
        nonlocal log_id
        sc.setdefault("gameLogState", {})[str(log_id)] = {"text": text}
        log_id += 1

    steps = 0
    while not g.is_over() and steps < 5000:
        steps += 1
        before = json.loads(g.state_json())
        s = g.acting_seat()
        legal = g.legal_actions()
        if player_trades and before["phase"] == "Main" and rng.random() < 0.03:
            b = rng.choice([x for x in range(4) if x != s])
            ga = [r for r in range(5) if before["hands"][s][r] > 0]
            gb = [r for r in range(5) if before["hands"][b][r] > 0]
            if ga and gb:
                ra, rb = rng.choice(ga), rng.choice(gb)
                if ra != rb:
                    give, get = [0] * 5, [0] * 5
                    give[ra], get[rb] = 1, 1
                    g.external_trade(s, b, give, get)
                    sc = {}
                    log(sc, {"type": SCHEMA["log_player_trade"], "playerColor": colors[s], "acceptingPlayerColor": colors[b],
                             "givenCardEnums": [REV_RES[ra]], "receivedCardEnums": [REV_RES[rb]]})
                    events.append({"stateChange": sc})
                    continue
        a = legal[0] if len(legal) == 1 else g.bot_action(bots[s], rng.randrange(1 << 30))
        g.apply(a)
        after = json.loads(g.state_json())
        sc: dict = {}
        if a == C["A_ROLL"]:
            d1, d2 = after["last_roll"]
            sc["diceState"] = {"dice1": d1, "dice2": d2, "diceThrown": True}
        elif C["A_SETTLE"] <= a < C["A_CITY"] or C["A_CITY"] <= a < C["A_ROAD"]:
            v = a - (C["A_SETTLE"] if a < C["A_CITY"] else C["A_CITY"])
            bt = SCHEMA["building_settlement"] if a < C["A_CITY"] else SCHEMA["building_city"]
            sc["mapState"] = {"tileCornerStates": {str(corner_ids[v]): {"owner": colors[s], "buildingType": bt}}}
        elif C["A_ROAD"] <= a < C["A_ROBBER"]:
            sc["mapState"] = {"tileEdgeStates": {str(edge_ids[a - C["A_ROAD"]]): {"owner": colors[s], "type": 1}}}
        elif C["A_ROBBER"] <= a < C["A_STEAL"]:
            sc["mechanicRobberState"] = {"locationTileIndex": hex_ids[a - C["A_ROBBER"]]}
        elif C["A_STEAL"] <= a < C["A_DISCARD"]:
            victim = (s + a - C["A_STEAL"] + 1) % 4
            r = next(r for r in range(5) if after["hands"][s][r] > before["hands"][s][r])
            log(sc, {"type": SCHEMA["log_steal"][0], "playerColorThief": colors[s], "playerColorVictim": colors[victim], "cardEnums": [REV_RES[r]]})
        elif C["A_DISCARD"] <= a < C["A_TRADE"]:
            log(sc, {"type": SCHEMA["log_discard"], "playerColor": colors[s], "cardEnums": [REV_RES[a - C["A_DISCARD"]]]})
        elif C["A_TRADE"] <= a < C["A_BUY_DEV"]:
            given = [REV_RES[r] for r in range(5) for _ in range(max(0, before["hands"][s][r] - after["hands"][s][r]))]
            got = [REV_RES[r] for r in range(5) for _ in range(max(0, after["hands"][s][r] - before["hands"][s][r]))]
            log(sc, {"type": SCHEMA["log_bank_trade"], "playerColor": colors[s], "givenCardEnums": given, "receivedCardEnums": got})
        elif a == C["A_BUY_DEV"]:
            log(sc, {"type": SCHEMA["log_dev_bought"], "playerColor": colors[s]})
        elif a in (C["A_KNIGHT"], C["A_PLAY_ROAD_BUILDING"], C["A_PLAY_YEAR_OF_PLENTY"], C["A_PLAY_MONOPOLY"]):
            card = {C["A_KNIGHT"]: 0, C["A_PLAY_ROAD_BUILDING"]: 2, C["A_PLAY_YEAR_OF_PLENTY"]: 3, C["A_PLAY_MONOPOLY"]: 4}[a]
            log(sc, {"type": SCHEMA["log_dev_played"], "playerColor": colors[s], "cardEnum": REV_DEV[card]})
        elif C["A_CHOOSE"] <= a < C["A_ROLL"]:
            r = a - C["A_CHOOSE"]
            if before["phase"] == "Monopoly":
                log(sc, {"type": SCHEMA["log_monopoly"], "playerColor": colors[s], "cardEnum": REV_RES[r]})
            else:
                log(sc, {"type": SCHEMA["log_yop"][0], "playerColor": colors[s], "cardEnums": [REV_RES[r]]})
        elif a == C["A_END_TURN"]:
            turns += 1
        if after["current"] != before["current"] or a == C["A_END_TURN"]:
            sc["currentState"] = {"completedTurns": turns, "currentTurnPlayerColor": colors[after["current"]]}
        if sc:
            events.append({"stateChange": sc})
    final = json.loads(g.state_json())
    players = {}
    for s in range(4):
        n_set = sum(1 for b in final["buildings"] if b == s + 1)
        n_city = sum(1 for b in final["buildings"] if b == s + 5)
        players[str(colors[s])] = {
            "color": colors[s],
            "winningPlayer": final["winner"] == s,
            "victoryPoints": {"0": n_set, "1": n_city, "2": int(final["largest_army"] == s), "3": int(final["longest_road"] == s), "4": final["dev_hand"][s][1]},
        }
    return {
        "data": {
            "playOrder": list(colors),
            "eventHistory": {
                "initialState": {"mapState": {"tileHexStates": hexes, "tileCornerStates": corners, "tileEdgeStates": edges, "portEdgeStates": ports}},
                "events": events,
                "endGameState": {"players": players, "totalTurnCount": turns},
                "totalTurnCount": turns,
            },
        }
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/games")
    ap.add_argument("--out", default="data/43k_samples.npz")
    ap.add_argument("--report", default="reports/dataset_43k_report.md")
    ap.add_argument("--sample-rate", type=float, default=0.05)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--calib-games", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--make-synthetic", type=int, default=0, help="write N synthetic games to --games and stop")
    args = ap.parse_args(argv)
    if args.make_synthetic:
        d = Path(args.games)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(args.make_synthetic):
            (d / f"synthetic_{i:05d}.json").write_text(json.dumps(synthetic_game(i)))
        print(f"wrote {args.make_synthetic} synthetic games to {d}")
        return
    run(args.games, args.out, args.report, args.sample_rate, args.limit, args.workers, args.calib_games, args.seed)


if __name__ == "__main__":
    main()
