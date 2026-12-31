"""Benchmark against Catanatron bots (optional `bench` dependency group).

Our agent plays inside a Catanatron game. A mirror game in our engine is kept in sync from
Catanatron's action records (dice, steals, and bought cards are forced to the recorded outcome).
At each decision the network scores Catanatron's playable actions through the mirror; an action
that needs several engine steps (robber + victim, Year of Plenty picks) is scored step by step.

    python -m colonist_rl.eval.catanatron_adapter --model runs/ppo/final.pt --games 400
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch

from colonist_rl import catan_engine as ce
from colonist_rl.data.colonist_format import CORNER_ANGLES, Frame, hex_center
from colonist_rl.models import gnn
from colonist_rl.models.gnn import masked_logits

C = ce.constants()
TOPO = ce.topology_arrays()
RES = {"WOOD": 0, "BRICK": 1, "SHEEP": 2, "WHEAT": 3, "ORE": 4}
TILE_RES = {**RES, None: 5}
DEV = {"KNIGHT": 0, "VICTORY_POINT": 1, "ROAD_BUILDING": 2, "YEAR_OF_PLENTY": 3, "MONOPOLY": 4}
NODE_DIRS = ["NORTH", "NORTHEAST", "SOUTHEAST", "SOUTH", "SOUTHWEST", "NORTHWEST"]


class MirrorError(Exception):
    pass


class BoardMap:
    """Catanatron cube coordinates and node ids -> engine tile, vertex, and edge indices."""

    def __init__(self, cmap):
        land = list(cmap.land_tiles.items())
        axial = [(x, z) for (x, y, z), _ in land]  # pointy-top: q = x, r = z
        frame = Frame(axial)
        if not frame.ok:
            raise MirrorError("board does not fit")
        self.tile = {coord: frame.tile_of[(coord[0], coord[2])] for coord, _ in land}
        self.vertex: dict[int, int] = {}
        for (x, y, z), t in land:
            for ref, node in t.nodes.items():
                k = NODE_DIRS.index(ref.value)
                a = math.radians(CORNER_ANGLES[k])
                p = hex_center(x, z) + np.array([math.cos(a), math.sin(a)])
                v = frame.nearest(p, frame.vertex_xy)
                if v is None or self.vertex.get(node, v) != v:
                    raise MirrorError("node mapping failed")
                self.vertex[node] = v
        if len(set(self.vertex.values())) != 54:
            raise MirrorError("node mapping is not one-to-one")
        ev = np.asarray(TOPO["edge_vertices"])
        self.edge_by_pair = {frozenset((int(a), int(b))): e for e, (a, b) in enumerate(ev)}
        self.tile_res = [0] * 19
        self.tile_num = [0] * 19
        for coord, t in land:
            i = self.tile[coord]
            self.tile_res[i] = TILE_RES[t.resource]
            self.tile_num[i] = t.number or 0
        self.ports = []
        for res, nodes in cmap.port_nodes.items():
            kind = 5 if res is None else RES[res]
            vs = [self.vertex[n] for n in nodes]
            used = set()
            for i, a in enumerate(vs):
                for b in vs[i + 1 :]:
                    e = self.edge_by_pair.get(frozenset((a, b)))
                    if e is not None and a not in used and b not in used:
                        self.ports.append((e, kind))
                        used.update((a, b))
            if len(used) != len(vs):
                raise MirrorError("harbor pairing failed")

    def edge(self, pair) -> int:
        return self.edge_by_pair[frozenset((self.vertex[pair[0]], self.vertex[pair[1]]))]


class Mirror:
    def __init__(self, cgame):
        self.colors = list(cgame.state.colors)
        self.seat = {c: i for i, c in enumerate(self.colors)}
        self.map = BoardMap(cgame.state.board.map)
        self.g = ce.Game.from_board(self.map.tile_res, self.map.tile_num, self.map.ports, 0, False, False)
        self.g.set_max_turn_actions(0)
        self.synced = 0
        self.corrections = 0
        self.pending_discards = {s: [] for s in range(4)}

    def apply(self, a: int, need: list[int] | None = None):
        if not self.g.is_legal(a) and need is not None:
            # A one-card difference between the engines: top up the hand so the recorded action fits.
            s = self.g.acting_seat()
            hand = json.loads(self.g.state_json())["hands"][s]
            topped = [max(h, n) for h, n in zip(hand, need)]
            if topped != hand:
                self.g.set_hand(s, topped)
                self.corrections += 1
        if not self.g.is_legal(a) and C["A_TRADE"] <= a < C["A_BUY_DEV"]:
            i = a - C["A_TRADE"]
            gv, t0 = divmod(i, 4)
            get = t0 + 1 if t0 >= gv else t0
            bank = json.loads(self.g.state_json())["bank"]
            if bank[get] == 0:
                bank[get] = 1
                self.g.set_bank(bank)
                self.corrections += 1
        if not self.g.is_legal(a):
            raise MirrorError(f"{ce.describe_action(a)} not legal in phase {self.g.phase()}")
        self.g.apply(a)

    def flush_discards(self):
        while self.g.phase() == "Discard":
            s = self.g.acting_seat()
            if not self.pending_discards[s]:
                return
            a = C["A_DISCARD"] + self.pending_discards[s].pop(0)
            if not self.g.is_legal(a):
                hand = json.loads(self.g.state_json())["hands"][s]
                a = C["A_DISCARD"] + int(np.argmax(hand))
                self.corrections += 1
            self.apply(a)
        for q in self.pending_discards.values():
            self.corrections += len(q)
            q.clear()

    def sync(self, cgame):
        recs = cgame.state.action_records
        while self.synced < len(recs):
            self.one(recs[self.synced])
            self.synced += 1
        self.reconcile(cgame)

    def reconcile(self, cgame) -> None:
        """Copy Catanatron's true hands into the mirror where they differ (rule edge cases, such as
        the bank-shortage exception, can make the engines disagree by a card)."""
        from catanatron.state_functions import player_key

        if self.g.phase() not in ("PreRoll", "Main") or any(self.pending_discards.values()):
            return
        st = cgame.state
        mine = json.loads(self.g.state_json())
        hands = mine["hands"]
        for c, s in self.seat.items():
            key = player_key(st, c)
            true = [int(st.player_state[f"{key}_{r}_IN_HAND"]) for r in RES]
            if true != hands[s]:
                self.g.set_hand(s, true)
                self.corrections += 1
        bank = [int(x) for x in st.resource_freqdeck]
        if bank != json.loads(self.g.state_json())["bank"]:
            self.g.set_bank(bank)
            self.corrections += 1

    def one(self, rec):
        a, res = rec.action, rec.result
        t = a.action_type.value
        s = self.seat[a.color]
        g = self.g
        if g.is_over():
            raise MirrorError("engine game already over")
        if t == "ROLL":
            d = res or a.value
            g.force_dice(int(d[0]), int(d[1]))
            self.apply(C["A_ROLL"])
        elif t == "BUILD_SETTLEMENT":
            self.apply(C["A_SETTLE"] + self.map.vertex[a.value], None if g.phase().startswith("Setup") else [1, 1, 1, 1, 0])
        elif t == "BUILD_CITY":
            self.apply(C["A_CITY"] + self.map.vertex[a.value], [0, 0, 0, 2, 3])
        elif t == "BUILD_ROAD":
            free = g.phase() in ("SetupRoad", "RoadBuilding")
            self.apply(C["A_ROAD"] + self.map.edge(a.value), None if free else [1, 1, 0, 0, 0])
        elif t == "BUY_DEVELOPMENT_CARD":
            card = res or a.value
            if card is not None:
                g.force_dev(DEV[card])
            self.apply(C["A_BUY_DEV"], [0, 0, 1, 1, 1])
        elif t == "PLAY_KNIGHT_CARD":
            self.apply(C["A_KNIGHT"])
        elif t == "PLAY_ROAD_BUILDING":
            self.apply(C["A_PLAY_ROAD_BUILDING"])
        elif t == "PLAY_YEAR_OF_PLENTY":
            self.apply(C["A_PLAY_YEAR_OF_PLENTY"])
            for r in a.value:
                if g.phase() == "YearOfPlenty":
                    self.apply(C["A_CHOOSE"] + RES[r])
        elif t == "PLAY_MONOPOLY":
            self.apply(C["A_PLAY_MONOPOLY"])
            self.apply(C["A_CHOOSE"] + RES[a.value])
        elif t == "MOVE_ROBBER":
            coord, victim = a.value[0], a.value[1]
            while g.phase() == "Discard":
                # The engines disagreed on a hand size: finish the discard with the largest pile.
                seat_d = g.acting_seat()
                hand = json.loads(g.state_json())["hands"][seat_d]
                self.apply(C["A_DISCARD"] + int(np.argmax(hand)))
                self.corrections += 1
            for q in self.pending_discards.values():
                self.corrections += len(q)
                q.clear()
            self.apply(C["A_ROBBER"] + self.map.tile[tuple(coord)])
            if g.phase() == "Steal":
                if victim is None:
                    raise MirrorError("engine expects a steal")
                if res is not None:
                    g.force_steal(RES[res])
                rel = (self.seat[victim] - s) % 4
                self.apply(C["A_STEAL"] + rel - 1)
        elif t in ("DISCARD_RESOURCE", "DISCARD"):
            vals = a.value if isinstance(a.value, (list, tuple)) else [res or a.value]
            for r in vals:
                if r is not None:
                    self.pending_discards[s].append(RES[r])
            self.flush_discards()
        elif t == "MARITIME_TRADE":
            give = [x for x in a.value[:-1] if x is not None]
            need = [0] * 5
            need[RES[give[0]]] = len(give)
            self.apply(C["A_TRADE"] + RES[give[0]] * 4 + (lambda gv, gt: gt - 1 if gt > gv else gt)(RES[give[0]], RES[a.value[-1]]), need)
        elif t == "END_TURN":
            while g.phase() not in ("Main", "PreRoll", "GameOver"):
                legal = g.legal_actions()
                if len(legal) != 1:
                    raise MirrorError(f"turn end in phase {g.phase()}")
                self.apply(legal[0])
            if g.phase() == "Main":
                self.apply(C["A_END_TURN"])
        else:
            raise MirrorError(f"unsupported action {t}")

    def engine_seq(self, a) -> list[int] | None:
        """Engine actions for a playable Catanatron action of the acting seat (None if unmapped)."""
        t = a.action_type.value
        s = self.seat[a.color]
        if t == "ROLL":
            return [C["A_ROLL"]]
        if t == "END_TURN":
            return [C["A_END_TURN"]]
        if t == "BUILD_SETTLEMENT":
            return [C["A_SETTLE"] + self.map.vertex[a.value]]
        if t == "BUILD_CITY":
            return [C["A_CITY"] + self.map.vertex[a.value]]
        if t == "BUILD_ROAD":
            return [C["A_ROAD"] + self.map.edge(a.value)]
        if t == "BUY_DEVELOPMENT_CARD":
            return [C["A_BUY_DEV"]]
        if t == "PLAY_KNIGHT_CARD":
            return [C["A_KNIGHT"]]
        if t == "PLAY_ROAD_BUILDING":
            return [C["A_PLAY_ROAD_BUILDING"]]
        if t == "PLAY_YEAR_OF_PLENTY":
            return [C["A_PLAY_YEAR_OF_PLENTY"]] + [C["A_CHOOSE"] + RES[r] for r in a.value]
        if t == "PLAY_MONOPOLY":
            return [C["A_PLAY_MONOPOLY"], C["A_CHOOSE"] + RES[a.value]]
        if t == "MOVE_ROBBER":
            seq = [C["A_ROBBER"] + self.map.tile[tuple(a.value[0])]]
            if a.value[1] is not None:
                seq.append(C["A_STEAL"] + (self.seat[a.value[1]] - s) % 4 - 1)
            return seq
        if t in ("DISCARD_RESOURCE", "DISCARD"):
            if isinstance(a.value, (list, tuple)) or a.value is None:
                return None
            return [C["A_DISCARD"] + RES[a.value]]
        if t == "MARITIME_TRADE":
            give = [x for x in a.value[:-1] if x is not None]
            gv, gt = RES[give[0]], RES[a.value[-1]]
            return [C["A_TRADE"] + gv * 4 + (gt - 1 if gt > gv else gt)]
        return None


class NetAgent:
    def __init__(self, net, device="cpu", greedy=True):
        self.net = net.eval()
        self.dev = device
        self.greedy = greedy
        self.search = None

    @torch.no_grad()
    def probs(self, g) -> np.ndarray:
        o = g.observe(g.acting_seat())
        t = {k: torch.as_tensor(o[k], device=self.dev) for k in ("tiles", "verts", "edges", "glob", "mask")}
        logits, _, _ = self.net(t["tiles"], t["verts"], t["edges"], t["glob"])
        return torch.softmax(masked_logits(logits, t["mask"]), -1)[0].cpu().numpy()

    def pick(self, g) -> int:
        """Engine action. Grandmaster uses look-ahead; Hard uses the policy."""
        if self.search is not None:
            return int(self.search.act(g))
        return int(np.argmax(self.probs(g)))


def make_player_class():
    from catanatron.models.player import Player

    class ColonistRLPlayer(Player):
        def __init__(self, color, agent: NetAgent, stats: dict):
            super().__init__(color)
            self.agent = agent
            self.mirror = None
            self.stats = stats
            self.broken = False

        def decide(self, game, playable_actions):
            if len(playable_actions) == 1:
                return playable_actions[0]
            if not self.broken:
                try:
                    if self.mirror is None:
                        self.mirror = Mirror(game)
                    self.mirror.sync(game)
                    self.stats["corrections"] = self.mirror.corrections
                    return self.choose(playable_actions)
                except (MirrorError, KeyError, ValueError) as err:
                    self.broken = True
                    self.stats["desync"] = self.stats.get("desync", 0) + 1
                    self.stats.setdefault("desync_examples", []).append(str(err)[:120])
            return random.choice(playable_actions)

        def choose(self, playable):
            m = self.mirror
            if m.g.acting_seat() != m.seat[self.color]:
                # Discard order can differ between the engines: score on a copy with this seat acting.
                self.stats["off_turn"] = self.stats.get("off_turn", 0) + 1
                hand = json.loads(m.g.state_json())["hands"][m.seat[self.color]]
                disc = [a for a in playable if a.action_type.value in ("DISCARD_RESOURCE", "DISCARD")]
                if disc:
                    return max(disc, key=lambda a: hand[RES[a.value]] if isinstance(a.value, str) else 0)
                raise MirrorError("decision for a seat the engine does not expect")
            cands = []
            for a in playable:
                seq = m.engine_seq(a)
                if seq is not None and m.g.is_legal(seq[0]):
                    cands.append((a, seq))
            if not cands:
                raise MirrorError("no playable action maps to a legal engine action")
            g = m.g.clone_game()
            depth = 0
            while len(cands) > 1:
                firsts = {seq[depth] for _, seq in cands if len(seq) > depth}
                if not firsts:
                    break
                if depth == 0:
                    best = self.agent.pick(g)
                    if best not in firsts:
                        p = self.agent.probs(g)
                        best = max(firsts, key=lambda x: p[x])
                else:
                    p = self.agent.probs(g)
                    best = max(firsts, key=lambda x: p[x])
                cands = [c for c in cands if len(c[1]) > depth and c[1][depth] == best]
                if len(cands) > 1:
                    g.apply(best)
                depth += 1
            return cands[0][0]

    return ColonistRLPlayer


def _opponent(name: str, color):
    from catanatron import RandomPlayer
    from catanatron.players.minimax import AlphaBetaPlayer
    from catanatron.players.value import ValueFunctionPlayer
    from catanatron.players.weighted_random import WeightedRandomPlayer

    return {"Random": RandomPlayer, "WeightedRandom": WeightedRandomPlayer, "ValueFunction": ValueFunctionPlayer, "AlphaBeta": AlphaBetaPlayer}[name](color)


_NET = None
_TIER = "Hard"


def _init_worker(model_path, tier="Hard"):
    global _NET, _TIER
    torch.set_num_threads(1)
    _NET = gnn.load(model_path, "cpu").eval()
    _TIER = tier


def _make_agent():
    agent = NetAgent(_NET)
    if _TIER == "Grandmaster":
        from colonist_rl.eval.search import SearchController

        agent.search = SearchController(_NET, "cpu", tuned_dir="params/tuned")
    return agent


def _play(job):
    seed, rot, opp = job
    from catanatron import Color, Game

    colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
    stats: dict = {}
    Player = make_player_class()
    players = []
    for i, c in enumerate(colors):
        players.append(Player(c, _make_agent(), stats) if i == rot else _opponent(opp, c))
    random.seed(seed * 7 + rot)
    game = Game(players, seed=seed)
    w = game.play()
    me = colors[rot]
    seat = list(game.state.colors).index(me)
    return {"won": w == me, "winner_none": w is None, "seat": seat, "turns": game.state.num_turns, **{k: v for k, v in stats.items() if k != "desync_examples"},
            "desync_example": (stats.get("desync_examples") or [None])[0]}


def run(model: str, opponents: list[str], games: int, workers: int, seed: int, out: str, tier: str = "Hard"):
    report = {"model": model, "tier": tier, "results": {}}
    for opp in opponents:
        n = games if opp != "AlphaBeta" else max(4, games // 2)
        jobs = [(seed + b, rot, opp) for b in range(n // 4) for rot in range(4)]
        t0 = time.time()
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(model, tier)) as pool:
            res = pool.map(_play, jobs, chunksize=1)
        wins = sum(r["won"] for r in res)
        k = len(res)
        p = wins / k
        z = 1.96
        den = 1 + z * z / k
        c = (p + z * z / (2 * k)) / den
        h = z * math.sqrt(p * (1 - p) / k + z * z / (4 * k * k)) / den
        desync = sum(1 for r in res if r.get("desync"))
        report["results"][opp] = {
            "games": k,
            "win_rate": p,
            "ci95": [c - h, c + h],
            "no_winner": sum(r["winner_none"] for r in res),
            "mean_turns": float(np.mean([r["turns"] for r in res])),
            "games_with_desync": desync,
            "desync_example": next((r["desync_example"] for r in res if r.get("desync_example")), None),
            "seconds": time.time() - t0,
        }
        print(opp, json.dumps(report["results"][opp]), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo/final.pt")
    ap.add_argument("--opponents", default="WeightedRandom,ValueFunction,AlphaBeta")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out", default="reports/catanatron_benchmark.json")
    ap.add_argument("--tier", default="Hard", choices=["Hard", "Grandmaster"])
    args = ap.parse_args(argv)
    run(args.model, args.opponents.split(","), args.games, args.workers, args.seed, args.out, args.tier)


if __name__ == "__main__":
    main()
