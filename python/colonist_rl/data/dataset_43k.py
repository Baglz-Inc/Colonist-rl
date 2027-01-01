"""Validate Colonist 43k games by replay through the Rust engine and export imitation samples.

Each game is converted to canonical events (see `colonist_format`) and replayed with the engine's
legality checks. A game is accepted when every non-trade action is legal and the engine winner
matches the recorded winner. Domestic trade *completions* update hands via `external_trade`.
Offer / accept / reject / counter decisions are sampled on cloned TradeRespond states when the
engine can host the offer (current player, Main phase, resource caps).

Legal note: Colonist.io terms forbid scraping or using their platform data to train AI without
written permission from Colonist. This loader is for optional local research only when you have
rights to the files; do not use it to circumvent those terms.

Prefer the CLI:
    python -m colonist_rl.data.colonist43k convert --archive games.tar.gz --out data/colonist_43k/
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
    extract_bought_dev_types,
    filter_reason,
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
    "offer": {"Main", "PreRoll"},
    "trespond": {"Main", "PreRoll", "TradeRespond"},
}


def trade_index(give: int, get: int) -> int:
    return C["A_TRADE"] + give * 4 + (get - 1 if get > give else get)


def bags_to_incs(give: list[int], get: list[int]) -> list[int]:
    """Action sequence that builds give/want bags from an empty TradeCompose draft."""
    acts = []
    for r, n in enumerate(give):
        for _ in range(n):
            acts.append(C["A_TRADE_GIVE_INC"] + r)
    for r, n in enumerate(get):
        for _ in range(n):
            acts.append(C["A_TRADE_WANT_INC"] + r)
    return acts


class Replayer:
    def __init__(self, raw: RawGame, conv: Convention, sample_rate: float = 0.0, seed: int = 0, sample_trades: bool = True):
        land = land_hexes(raw)
        if len(land) != 19:
            raise ReplayError("board", f"{len(land)} land hexes")
        mapper = Mapper(conv, [(x, y) for _, x, y, _, _ in land])
        if not mapper.ok:
            raise ReplayError("coords", "hexes do not fit the board")
        tile_res, tile_num, ports, hex_tile = build_board(raw, mapper)
        self.raw = raw
        self.events = canonical_events(raw, mapper, hex_tile)
        bought = extract_bought_dev_types(raw)
        resolve_dev_buys(self.events, {raw.seat_of[c]: n for c, n in raw.vp_cards.items() if c in raw.seat_of}, bought)
        self.g = ce.Game.from_board(tile_res, tile_num, ports, seed, False, False)
        self.g.set_player_trade(True)
        # Human games can take long turns with many bank trades / offers.
        self.g.set_max_turn_actions(0)
        self.sample_rate = sample_rate
        self.sample_trades = sample_trades
        self.rng = random.Random(seed)
        self.samples: list[tuple[dict, int, int, str]] = []
        self.done = 0
        self.notes = Counter()
        self.trade_stats = Counter()

    def do(self, a: int, seat: int | None = None, record: bool = True, respond_json: str = ""):
        g = self.g
        if seat is not None and seat >= 0 and g.acting_seat() != seat:
            raise ReplayError("seat", f"{ce.describe_action(a)} by seat {seat}, engine wants {g.acting_seat()} in {g.phase()}", self.done)
        if not g.is_legal(a):
            raise ReplayError("illegal", f"{ce.describe_action(a)} by seat {g.acting_seat()} in {g.phase()}", self.done)
        if record and self.sample_rate > 0 and g.num_legal() > 1 and self.rng.random() < self.sample_rate:
            s = g.acting_seat()
            self.samples.append((g.observe(s), a, s, respond_json))
        g.apply(a)

    def record_sample(self, game: ce.Game, action: int, seat: int, respond_json: str = "", always: bool = False):
        if self.sample_rate <= 0 and not always:
            return
        if game.num_legal() <= 1 and not always:
            return
        if always or respond_json or self.rng.random() < self.sample_rate:
            self.samples.append((game.observe(seat), action, seat, respond_json))

    def hands(self) -> list[list[int]]:
        return json.loads(self.g.state_json())["hands"]

    def settle_forced(self, kind: str, p: int):
        """Play single forced moves that the log does not show, until the engine reaches a phase that
        fits the next event."""
        g = self.g
        for _ in range(12):
            ph = g.phase()
            if ph in EXPECT.get(kind, {ph}):
                if kind == "dice" and p >= 0 and g.acting_seat() != p:
                    raise ReplayError("seat", f"dice for seat {p}, engine wants {g.acting_seat()}", self.done)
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
                raise ReplayError("missing_dice", f"{kind} before a roll", self.done)
            raise ReplayError("desync", f"{kind} event in phase {ph}", self.done)
        raise ReplayError("desync", f"{kind}: no progress", self.done)

    def sample_domestic_offer(self, e: dict):
        """Clone Main and drive open→compose→submit for imitation samples."""
        if not self.sample_trades or self.sample_rate <= 0:
            return
        g0 = self.g
        if g0.phase() not in ("Main",) or g0.acting_seat() != e["p"]:
            self.notes["offer_skip_phase"] += 1
            return
        if sum(e["give"]) == 0 or sum(e["get"]) == 0:
            return
        if sum(e["give"]) > C["MAX_TRADE_SIDE"] or sum(e["get"]) > C["MAX_TRADE_SIDE"]:
            self.notes["offer_skip_size"] += 1
            return
        hand = self.hands()[e["p"]]
        if any(hand[r] < e["give"][r] for r in range(5)):
            self.notes["offer_skip_cards"] += 1
            return
        try:
            g = g0.clone_game()
            if not g.is_legal(C["A_DOMESTIC"]):
                self.notes["offer_skip_illegal"] += 1
                return
            self.record_sample(g, C["A_DOMESTIC"], e["p"])
            g.apply(C["A_DOMESTIC"])
            for a in bags_to_incs(e["give"], e["get"]):
                if not g.is_legal(a):
                    self.notes["offer_skip_compose"] += 1
                    return
                g.apply(a)
            if not g.is_legal(C["A_TRADE_SUBMIT"]):
                self.notes["offer_skip_submit"] += 1
                return
            self.record_sample(g, C["A_TRADE_SUBMIT"], e["p"])
            g.apply(C["A_TRADE_SUBMIT"])
            self.trade_stats["offers_sampled"] += 1
            self._last_trade_clone = g
            self._last_offer = e
        except Exception:
            self.notes["offer_sample_err"] += 1

    def sample_trade_response(self, e: dict):
        """Sample accept/reject/counter on a TradeRespond clone of the latest offer."""
        if not self.sample_trades or self.sample_rate <= 0:
            return
        g = getattr(self, "_last_trade_clone", None)
        offer = getattr(self, "_last_offer", None)
        if g is None or offer is None:
            self.notes["respond_skip_no_offer"] += 1
            return
        if offer.get("id") and e.get("id") and offer["id"] != e["id"]:
            self.notes["respond_skip_id"] += 1
            return
        if g.phase() != "TradeRespond":
            self.notes["respond_skip_phase"] += 1
            return
        # Advance other pending seats with reject so the target seat acts (engine is turn-ordered).
        try:
            gg = g.clone_game()
            guard = 0
            while gg.phase() == "TradeRespond" and gg.acting_seat() != e["p"] and guard < 4:
                if not gg.is_legal(C["A_TRADE_REJECT"]):
                    break
                gg.apply(C["A_TRADE_REJECT"])
                guard += 1
            if gg.phase() != "TradeRespond" or gg.acting_seat() != e["p"]:
                self.notes["respond_skip_seat"] += 1
                return
            resp = e["resp"]
            if resp == SCHEMA["trade_resp_accept"]:
                action = C["A_TRADE_ACCEPT"]
            elif resp == SCHEMA["trade_resp_reject"]:
                action = C["A_TRADE_REJECT"]
            elif resp == SCHEMA["trade_resp_counter"]:
                action = C["A_DOMESTIC"]
            else:
                return
            if not gg.is_legal(action):
                self.notes["respond_skip_illegal"] += 1
                return
            js = gg.to_json() if action in (C["A_TRADE_ACCEPT"], C["A_TRADE_REJECT"]) else ""
            # Always keep respond samples for trade-value labels.
            self.samples.append((gg.observe(e["p"]), action, e["p"], js))
            self.trade_stats["responds_sampled"] += 1
            if resp == SCHEMA["trade_resp_accept"]:
                self.trade_stats["accepts"] += 1
            elif resp == SCHEMA["trade_resp_reject"]:
                self.trade_stats["rejects"] += 1
            else:
                self.trade_stats["counters"] += 1
            gg.apply(action)
            self._last_trade_clone = gg
        except Exception:
            self.notes["respond_sample_err"] += 1

    def run(self):
        ev = self.events
        i = 0
        g = self.g
        while i < len(ev):
            e = ev[i]
            k = e["k"]
            if g.is_over():
                break
            if k == "noop":
                i += 1
                continue
            if k == "offer":
                self.trade_stats["offers_logged"] += 1
                self.sample_domestic_offer(e)
                i += 1
                continue
            if k == "trespond":
                self.trade_stats["responds_logged"] += 1
                self.sample_trade_response(e)
                i += 1
                continue
            if k == "end":
                ph = g.phase()
                if ph in ("SetupSettlement", "SetupRoad", "PreRoll"):
                    i += 1
                    continue
                while g.phase() not in ("Main", "GameOver"):
                    legal = g.legal_actions()
                    if len(legal) != 1:
                        raise ReplayError("desync", f"turn end in phase {g.phase()}", self.done)
                    self.do(legal[0], record=False)
                if g.phase() == "Main":
                    self.do(C["A_END_TURN"])
                self._last_trade_clone = None
                i += 1
                continue
            if k == "ptrade":
                try:
                    g.external_trade(e["a"], e["b"], e["give"], e["get"])
                    self.trade_stats["completed"] += 1
                    # Optional confirm sample from last clone.
                    clone = getattr(self, "_last_trade_clone", None)
                    if clone is not None and self.sample_trades and clone.phase() == "TradeConfirm":
                        rel = (e["b"] - e["a"]) % 4
                        if rel:
                            a = C["A_TRADE_CONFIRM"] + rel - 1
                            if clone.is_legal(a):
                                self.samples.append((clone.observe(e["a"]), a, e["a"], ""))
                                self.trade_stats["confirms_sampled"] += 1
                except ValueError as err:
                    raise ReplayError("trade", str(err), self.done)
                self._last_trade_clone = None
                i += 1
                continue
            if k in ("robber", "steal") and g.phase() == "Discard":
                # Pull forward discard logs that Colonist may emit after other diffs.
                self._apply_pending_discards(ev, i)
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
                    raise ReplayError("schema", "steal from self", self.done)
                if e["r"] is not None:
                    g.force_steal(e["r"])
                else:
                    self.notes["steal_hidden"] += 1
                self.do(C["A_STEAL"] + rel - 1, e["p"])
            elif k == "discard":
                i = self._apply_discard_run(ev, i)
                continue
            elif k == "bank":
                self.bank_trade(e)
            elif k == "buy_dev":
                if e.get("card") is None:
                    raise ReplayError("dev", "buy without resolved card", self.done)
                g.force_dev(e["card"])
                self.do(C["A_BUY_DEV"], e["p"])
            elif k == "play":
                self.do(PLAY_ACTION[e["card"]], e["p"])
            elif k == "yop":
                for r in e["r"]:
                    if g.phase() != "YearOfPlenty":
                        raise ReplayError("desync", "extra Year of Plenty pick", self.done)
                    self.do(C["A_CHOOSE"] + r, e["p"])
            elif k == "mono":
                self.do(C["A_CHOOSE"] + e["r"], e["p"])
            else:
                raise ReplayError("schema", f"unknown event {k}", self.done)
            self.done += 1
            i += 1
        return self.verdict()

    def _collect_discards(self, ev: list[dict], start: int) -> tuple[dict[int, list[int]], set[int]]:
        """Collect discard logs for the current 7-roll only (stop before the next dice/robber/steal)."""
        lists: dict[int, list[int]] = {}
        used: set[int] = set()
        j = start
        stop = {"dice", "robber", "steal", "end", "play", "buy_dev", "bank", "settle", "city", "road", "yop", "mono"}
        while j < len(ev):
            k = ev[j]["k"]
            if k == "discard":
                lists.setdefault(ev[j]["p"], []).extend(ev[j]["cards"])
                used.add(j)
                j += 1
                continue
            if k in ("offer", "trespond", "noop", "ptrade"):
                j += 1
                continue
            if k in stop:
                break
            j += 1
        return lists, used

    def _apply_discard_run(self, ev: list[dict], i: int) -> int:
        lists, used = self._collect_discards(ev, i)
        while self.g.phase() == "Discard":
            s = self.g.acting_seat()
            if not lists.get(s):
                raise ReplayError("discard", f"seat {s} must discard but the log has no cards", self.done)
            self.do(C["A_DISCARD"] + lists[s].pop(0), s)
        if any(lists.values()):
            raise ReplayError("discard", "more discards logged than the engine asks for", self.done)
        # Advance past the last consumed discard index.
        next_i = i + 1
        if used:
            next_i = max(used) + 1
        # Skip already-consumed discard entries between i and next_i by returning next_i;
        # caller must not re-process used discards — mark by rewriting them to no-ops.
        for j in used:
            ev[j] = {"k": "noop"}
        return next_i

    def _apply_pending_discards(self, ev: list[dict], i: int):
        if self.g.phase() != "Discard":
            return
        lists, used = self._collect_discards(ev, i)
        while self.g.phase() == "Discard":
            s = self.g.acting_seat()
            if not lists.get(s):
                raise ReplayError("discard", f"seat {s} must discard but the log has no cards", self.done)
            self.do(C["A_DISCARD"] + lists[s].pop(0), s)
        for j in used:
            ev[j] = {"k": "noop"}

    def bank_trade(self, e):
        p = e["p"]
        give, get = list(e["give"]), list(e["get"])
        for r_get in range(5):
            for _ in range(get[r_get]):
                opts = [x for x in range(5) if give[x] > 0 and x != r_get and self.g.is_legal(trade_index(x, r_get))]
                if not opts:
                    raise ReplayError("trade", "bank trade not legal for the engine", self.done)
                x = max(opts, key=lambda r: give[r])
                before = self.hands()[p][x]
                self.do(trade_index(x, r_get), p)
                give[x] -= before - self.hands()[p][x]
        if any(v != 0 for v in give):
            raise ReplayError("trade", f"bank trade cost differs from the log ({give})", self.done)

    def verdict(self) -> dict:
        g, raw = self.g, self.raw
        if raw.winner_color is None:
            raise ReplayError("no_winner", "file has no winner", self.done)
        ws = raw.seat_of.get(raw.winner_color)
        if ws is None:
            raise ReplayError("schema", "winner color not in play order", self.done)
        # Finish forced tails so a legal last build can end the game.
        for _ in range(4):
            if g.is_over():
                break
            legal = g.legal_actions()
            if len(legal) == 1 and legal[0] != C["A_ROLL"]:
                self.do(legal[0], record=False)
            else:
                break
        if not g.is_over():
            # Accept if the recorded winner already has a winning public score and leads; some
            # logs stop before the client marks GameOver.
            vps = g.vp()
            if vps[ws] >= 10 and vps[ws] == max(vps):
                self.notes["soft_end"] += 1
            else:
                raise ReplayError("not_finished", f"engine VP {vps} at the end of the log", self.done)
        elif g.winner() != ws:
            raise ReplayError("winner_mismatch", f"engine {g.winner()} file {ws}", self.done)
        return {
            "winner": ws,
            "vp": g.vp(),
            "events": self.done,
            "trade_stats": dict(self.trade_stats),
        }


def replay_doc(doc: dict, conv: Convention, sample_rate: float = 0.0, seed: int = 0, sample_trades: bool = True):
    reason = filter_reason(doc)
    if reason:
        raise ReplayError("filter", reason)
    raw = parse_raw(doc)
    if len(raw.colors) != 4:
        raise ReplayError("players", f"{len(raw.colors)} players")
    rp = Replayer(raw, conv, sample_rate, seed, sample_trades=sample_trades)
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
                rp, _ = replay_doc(d, conv, sample_rate=0.0, sample_trades=False)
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


def samples_to_arrays(samples: list[tuple[dict, int, int, str]], winner: int) -> dict:
    arr = {k: np.concatenate([s[0][k] for s in samples]).astype(np.float16) for k in OBS_KEYS}
    arr["mask"] = np.concatenate([s[0]["mask"] for s in samples])
    arr["action"] = np.array([s[1] for s in samples], dtype=np.int16)
    arr["seat"] = np.array([s[2] for s in samples], dtype=np.int8)
    arr["winner_rel"] = np.array([(winner - s[2]) % 4 for s in samples], dtype=np.int8)
    arr["respond_json"] = np.array([s[3] for s in samples], dtype=object)
    return arr


def _work(job):
    path, conv, sample_rate, seed, sample_trades = job
    try:
        doc = json.loads(Path(path).read_text())
        reason = filter_reason(doc)
        if reason:
            return {"path": str(path), "ok": False, "kind": "filter", "msg": reason}
        rp, res = replay_doc(doc, conv, sample_rate, seed, sample_trades=sample_trades)
    except ReplayError as err:
        return {"path": str(path), "ok": False, "kind": err.kind, "msg": str(err), "progress": err.progress}
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as err:
        return {"path": str(path), "ok": False, "kind": "schema", "msg": f"{type(err).__name__}: {err}"}
    out = {
        "path": str(path),
        "ok": True,
        "notes": dict(rp.notes),
        "turns": rp.raw.total_turns,
        "trade_stats": res.get("trade_stats", {}),
        "n_samples": len(rp.samples),
        **{k: v for k, v in res.items() if k != "trade_stats"},
    }
    if rp.samples:
        out["samples"] = samples_to_arrays(rp.samples, res["winner"])
    return out


def run(games_dir: str, out: str, report: str, sample_rate: float, limit: int | None, workers: int, calib_games: int, seed: int):
    files = sorted(p for p in Path(games_dir).glob("*.json") if not p.name.startswith("._"))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"no game files in {games_dir}")
    t0 = time.time()
    calib_docs = []
    for p in files:
        doc = json.loads(p.read_text())
        if filter_reason(doc) is None:
            calib_docs.append(doc)
        if len(calib_docs) >= calib_games:
            break
    conv, top = calibrate(calib_docs or [json.loads(files[0].read_text())])
    print(f"convention {conv.label()}; top candidates {top}", flush=True)
    jobs = [(p, conv, sample_rate, seed + i, True) for i, p in enumerate(files)]
    kinds = Counter()
    notes = Counter()
    trade_stats = Counter()
    examples: dict[str, str] = {}
    parts = []
    accepted = 0
    filtered = Counter()
    turns = []
    decisions = []
    with mp.Pool(workers) as pool:
        for n, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=4)):
            if r["ok"]:
                accepted += 1
                notes.update(r["notes"])
                trade_stats.update(r.get("trade_stats") or {})
                if r.get("turns"):
                    turns.append(r["turns"])
                decisions.append(r.get("n_samples") or 0)
                if "samples" in r:
                    parts.append(r["samples"])
            else:
                kinds[r["kind"]] += 1
                if r["kind"] == "filter":
                    filtered[r["msg"]] += 1
                examples.setdefault(r["kind"], f"{Path(r['path']).name}: {r['msg']}")
            if (n + 1) % 50 == 0:
                print(f"{n + 1}/{len(files)} accepted {accepted}", flush=True)
    n_samples = 0
    if parts:
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        n_samples = len(data["action"])
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **data)
    write_report(
        report, files, accepted, kinds, notes, examples, conv, top, n_samples, turns, time.time() - t0, sample_rate, filtered, trade_stats, decisions
    )
    print(f"accepted {accepted}/{len(files)}; samples {n_samples}; {time.time() - t0:.0f}s")


def write_report(path, files, accepted, kinds, notes, examples, conv, top, n_samples, turns, secs, sample_rate, filtered, trade_stats, decisions):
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
        "## Filter rejects",
        "",
        *([f"- {k}: {v}" for k, v in filtered.most_common()] or ["- (none)"]),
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
        "## Domestic trade stats (accepted games)",
        "",
        *[f"- {k}: {v}" for k, v in trade_stats.most_common()],
        "",
        f"Mean recorded game length: {np.mean(turns):.1f} turns." if turns else "",
        f"Mean sampled decisions per accepted game: {np.mean(decisions):.1f}." if decisions else "",
        "",
        f"Exported samples: {n_samples} (sample rate {sample_rate}, acting seat / trade decisions).",
        "",
        "## Limits",
        "",
        "- Event codes in `SCHEMA` come from the public 43k sample, not the incomplete README.",
        "- Colonist allows several open offers at once; the engine hosts one. Completions use",
        "  `external_trade`. Offer/respond samples use clones when the offer fits engine caps.",
        "- Hidden steals and purchases are filled from the log when present.",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- synthetic games for tests


REV_RES = {v: k for k, v in SCHEMA["resource"].items()}
REV_TILE = {v: k for k, v in SCHEMA["tile_type"].items()}
REV_PORT = {v: k for k, v in SCHEMA["port_type"].items()}
REV_DEV = {0: 11, 1: 12, 2: 14, 3: 15, 4: 13}


def synthetic_game(
    seed: int,
    conv: Convention = DEFAULT_CONVENTION,
    bots=("Balanced", "OwsPlus", "CityEngine", "RoadBuilder"),
    colors=(2, 5, 3, 1),
    player_trades: bool = True,
) -> dict:
    """Play an engine game with bots and write it in the Colonist format that `SCHEMA` describes."""
    rng = random.Random(seed)
    tile_xy, corner_xyz, edge_xyz = inverse_maps(conv)
    g = ce.Game(seed, False, False)
    g.set_player_trade(False)
    st = json.loads(g.state_json())
    hex_ids = rng.sample(range(100, 200), 19)
    corner_ids = rng.sample(range(1000, 2000), 54)
    edge_ids = rng.sample(range(3000, 4000), 72)
    hexes = {
        str(hex_ids[t]): {
            "x": tile_xy[t][0],
            "y": tile_xy[t][1],
            "type": REV_TILE[st["tile_res"][t]],
            "diceNumber": st["tile_num"][t],
        }
        for t in range(19)
    }
    corners = {str(corner_ids[v]): {"x": corner_xyz[v][0], "y": corner_xyz[v][1], "z": corner_xyz[v][2]} for v in range(54)}
    edges = {str(edge_ids[e]): {"x": edge_xyz[e][0], "y": edge_xyz[e][1], "z": edge_xyz[e][2]} for e in range(72)}
    ports = {
        str(i): {"x": edge_xyz[e][0], "y": edge_xyz[e][1], "z": edge_xyz[e][2], "type": REV_PORT[k]}
        for i, (e, k) in enumerate(st["ports"])
    }
    events = [{"stateChange": {"currentState": {"completedTurns": 0, "currentTurnPlayerColor": colors[0]}}}]
    turns = 0
    log_id = 0
    bank_dev = [10] * 25
    player_devs = {c: [] for c in colors}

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
                    oid = f"syn{log_id}"
                    sc["tradeState"] = {
                        "activeOffers": {
                            oid: {
                                "id": oid,
                                "creator": colors[s],
                                "offeredResources": [REV_RES[ra]],
                                "wantedResources": [REV_RES[rb]],
                                "playerResponses": {str(colors[x]): (1 if x == b else 2) for x in range(4) if x != s},
                            }
                        }
                    }
                    log(
                        sc,
                        {
                            "type": SCHEMA["log_player_trade"],
                            "playerColor": colors[s],
                            "acceptingPlayerColor": colors[b],
                            "givenCardEnums": [REV_RES[ra]],
                            "receivedCardEnums": [REV_RES[rb]],
                        },
                    )
                    events.append({"stateChange": sc})
                    continue
        a = legal[0] if len(legal) == 1 else g.bot_action(bots[s], rng.randrange(1 << 30))
        g.apply(a)
        after = json.loads(g.state_json())
        sc: dict = {}
        if a == C["A_ROLL"]:
            d1, d2 = after["last_roll"]
            log(sc, {"type": SCHEMA["log_dice"], "firstDice": d1, "secondDice": d2, "playerColor": colors[s]})
            sc["diceState"] = {"dice1": d1, "dice2": d2, "diceThrown": True}
        elif C["A_SETTLE"] <= a < C["A_CITY"] or C["A_CITY"] <= a < C["A_ROAD"]:
            v = a - (C["A_SETTLE"] if a < C["A_CITY"] else C["A_CITY"])
            bt = SCHEMA["building_settlement"] if a < C["A_CITY"] else SCHEMA["building_city"]
            sc["mapState"] = {"tileCornerStates": {str(corner_ids[v]): {"owner": colors[s], "buildingType": bt}}}
            piece = SCHEMA["piece_settlement"] if a < C["A_CITY"] else SCHEMA["piece_city"]
            log(sc, {"type": SCHEMA["log_build"], "pieceEnum": piece, "playerColor": colors[s], "isVp": False})
        elif C["A_ROAD"] <= a < C["A_ROBBER"]:
            sc["mapState"] = {"tileEdgeStates": {str(edge_ids[a - C["A_ROAD"]]): {"owner": colors[s], "type": 1}}}
            log(sc, {"type": SCHEMA["log_build"], "pieceEnum": SCHEMA["piece_road"], "playerColor": colors[s]})
        elif C["A_ROBBER"] <= a < C["A_STEAL"]:
            sc["mechanicRobberState"] = {"locationTileIndex": hex_ids[a - C["A_ROBBER"]]}
            log(sc, {"type": SCHEMA["log_robber"], "pieceEnum": SCHEMA["piece_robber"], "playerColor": colors[s], "tileInfo": {}})
        elif C["A_STEAL"] <= a < C["A_DISCARD"]:
            victim = (s + a - C["A_STEAL"] + 1) % 4
            r = next(r for r in range(5) if after["hands"][s][r] > before["hands"][s][r])
            log(sc, {"type": SCHEMA["log_steal_lose"], "playerColor": colors[victim], "cardEnums": [REV_RES[r]]})
            log(sc, {"type": SCHEMA["log_steal_gain"], "playerColor": colors[s], "cardEnums": [REV_RES[r]]})
            log(
                sc,
                {
                    "type": SCHEMA["log_steal"],
                    "playerColorThief": colors[s],
                    "playerColorVictim": colors[victim],
                    "cardBacks": [0],
                },
            )
        elif C["A_DISCARD"] <= a < C["A_TRADE"]:
            log(
                sc,
                {
                    "type": SCHEMA["log_discard"],
                    "playerColor": colors[s],
                    "cardEnums": [REV_RES[a - C["A_DISCARD"]]],
                    "areResourceCards": True,
                },
            )
        elif C["A_TRADE"] <= a < C["A_BUY_DEV"]:
            given = [REV_RES[r] for r in range(5) for _ in range(max(0, before["hands"][s][r] - after["hands"][s][r]))]
            got = [REV_RES[r] for r in range(5) for _ in range(max(0, after["hands"][s][r] - before["hands"][s][r]))]
            log(sc, {"type": SCHEMA["log_bank_trade"], "playerColor": colors[s], "givenCardEnums": given, "receivedCardEnums": got})
        elif a == C["A_BUY_DEV"]:
            # Reveal a card type consistent with the forced deck when possible.
            card_eng = next(
                (i for i in range(5) if after["dev_hand"][s][i] > before["dev_hand"][s][i]),
                0,
            )
            col = colors[s]
            player_devs[col].append(REV_DEV[card_eng])
            if bank_dev:
                bank_dev.pop()
            log(sc, {"type": SCHEMA["log_dev_bought"], "playerColor": col})
            sc["mechanicDevelopmentCardsState"] = {
                "bankDevelopmentCards": {"cards": list(bank_dev)},
                "players": {str(c): {"developmentCards": {"cards": list(player_devs[c])}} for c in colors},
            }
            sc["playerStates"] = {str(col): {"resourceCards": {"cards": []}}}
        elif a in (C["A_KNIGHT"], C["A_PLAY_ROAD_BUILDING"], C["A_PLAY_YEAR_OF_PLENTY"], C["A_PLAY_MONOPOLY"]):
            card = {C["A_KNIGHT"]: 0, C["A_PLAY_ROAD_BUILDING"]: 2, C["A_PLAY_YEAR_OF_PLENTY"]: 3, C["A_PLAY_MONOPOLY"]: 4}[a]
            col = colors[s]
            if REV_DEV[card] in player_devs[col]:
                player_devs[col].remove(REV_DEV[card])
            log(sc, {"type": SCHEMA["log_dev_played"], "playerColor": col, "cardEnum": REV_DEV[card]})
        elif C["A_CHOOSE"] <= a < C["A_ROLL"]:
            r = a - C["A_CHOOSE"]
            if before["phase"] == "Monopoly":
                log(sc, {"type": SCHEMA["log_monopoly"], "playerColor": colors[s], "cardEnum": REV_RES[r], "amountStolen": 1})
            else:
                log(sc, {"type": SCHEMA["log_yop"], "playerColor": colors[s], "cardEnums": [REV_RES[r]]})
        elif a == C["A_END_TURN"]:
            turns += 1
            log(sc, {"type": SCHEMA["log_turn"]})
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
            "victoryPoints": {
                "0": n_set,
                "1": n_city,
                "2": int(final["largest_army"] == s),
                "3": int(final["longest_road"] == s),
                "4": final["dev_hand"][s][1],
            },
        }
    return {
        "data": {
            "playOrder": list(colors),
            "databaseGameId": f"synthetic_{seed}",
            "gameSettings": {
                "gameType": 6,
                "modeSetting": 0,
                "extensionSetting": 0,
                "scenarioSetting": 0,
                "mapSetting": 0,
                "maxPlayers": 4,
                "victoryPointsToWin": 10,
            },
            "playerUserStates": [{"isBot": False, "selectedColor": c, "playerId": f"p{c}"} for c in colors],
            "eventHistory": {
                "botUserNames": [],
                "initialState": {
                    "mapState": {
                        "tileHexStates": hexes,
                        "tileCornerStates": corners,
                        "tileEdgeStates": edges,
                        "portEdgeStates": ports,
                    },
                    "mechanicDevelopmentCardsState": {
                        "bankDevelopmentCards": {"cards": [10] * 25},
                        "players": {str(c): {"developmentCards": {"cards": []}} for c in colors},
                    },
                },
                "events": events,
                "endGameState": {"players": players, "totalTurnCount": turns},
                "totalTurnCount": turns,
            },
        }
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/games")
    ap.add_argument("--out", default="data/colonist_43k/samples.npz")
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
