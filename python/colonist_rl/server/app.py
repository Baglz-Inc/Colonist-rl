"""Web server: play against the NPC tiers, watch NPC games, and step through replays.

Run:  uvicorn colonist_rl.server.app:app --port 8000
The React client (web/) connects to /ws/game and the /api routes.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from colonist_rl import catan_engine as ce
from colonist_rl.eval.search import BotController, NetController, SearchController
from colonist_rl.eval.trade import trade_advice
from colonist_rl.models import gnn
from colonist_rl.server.human_trade_log import maybe_log_human_trade

C = ce.constants()
TOPO = ce.topology_arrays()
ROOT = Path(os.environ.get("COLONIST_ROOT", Path(__file__).resolve().parents[3]))
TUNED = str(ROOT / "params" / "tuned")
REPLAYS = ROOT / "runs" / "replays"
REPLAYS.mkdir(parents=True, exist_ok=True)
MODEL_CANDIDATES = ["models/hard.pt", "runs/ppo/final.pt", "runs/ppo/best.pt", "runs/imitation/model.pt"]
TIERS = ["Easy", "Medium", "Hard", "Grandmaster"]
RES = ["wood", "brick", "sheep", "wheat", "ore"]
# Cap Monte Carlo cost so live games stay snappy.
INSIGHT_SAMPLES = int(os.environ.get("COLONIST_INSIGHT_SAMPLES", "32"))
INSIGHT_MIN_INTERVAL = float(os.environ.get("COLONIST_INSIGHT_INTERVAL", "1.5"))


def _device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _medium_name() -> str:
    try:
        return json.loads((Path(TUNED) / "tiers.json").read_text())["medium"]
    except (OSError, KeyError, ValueError):
        return "Balanced"


class Models:
    def __init__(self):
        self.dev = _device()
        self.net = None
        self.model_path = None
        override = os.environ.get("COLONIST_HARD_MODEL")
        for p in ([override] if override else []) + MODEL_CANDIDATES:
            path = ROOT / p if not os.path.isabs(p) else Path(p)
            if path.exists():
                self.net = gnn.load(path, self.dev).eval()
                self.model_path = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                break
        self.medium = _medium_name()

    def controller(self, tier: str, seed: int):
        if tier == "Easy":
            return BotController("Easy", TUNED, seed)
        if tier == "Medium" or self.net is None:
            return BotController(self.medium, TUNED, seed)
        if tier == "Hard":
            return NetController(self.net, self.dev, greedy=True, seed=seed)
        if tier == "Grandmaster":
            return SearchController(self.net, self.dev, tuned_dir=TUNED, rollout_bot=self.medium, seed=seed)
        if tier in ce.bot_names():
            return BotController(tier, TUNED, seed)
        raise ValueError(f"unknown tier {tier}")

    @torch.no_grad()
    def win_probs(self, obs_batch: dict, seats: np.ndarray) -> np.ndarray:
        """Absolute-seat win probabilities from each row's own (seat-relative) observation."""
        if self.net is None:
            return np.full((len(seats), 4), 0.25)
        t = {k: torch.as_tensor(obs_batch[k], device=self.dev) for k in ("tiles", "verts", "edges", "glob")}
        _, vlog, _ = self.net(t["tiles"], t["verts"], t["edges"], t["glob"])
        rel = torch.softmax(vlog, -1).cpu().numpy()
        out = np.zeros_like(rel)
        for k in range(4):
            out[np.arange(len(seats)), (seats + k) % 4] = rel[:, k]
        return out

    @torch.no_grad()
    def policy_topk(self, game: ce.Game, seat: int, k: int = 5) -> list[dict]:
        if self.net is None:
            return []
        probs, value = NetController(self.net, self.dev).evaluate(game, seat)
        legal = set(game.legal_actions()) if game.acting_seat() == seat else set()
        order = [a for a in np.argsort(-probs) if probs[a] > 0 and (not legal or a in legal)][:k]
        return [{"action": int(a), "label": ce.describe_action(int(a)), "prob": float(probs[a])} for a in order]

    def hints(self, game: ce.Game, seat: int, k: int = 3) -> list[dict]:
        if game.acting_seat() != seat:
            return []
        return self.policy_topk(game, seat, k)


models = Models()
app = FastAPI(title="colonist-rl")


def public_state(game: ce.Game, viewers: list[int] | None) -> dict:
    """Game state as the listed seats may see it.

    `viewers=None` shows every hand (NPC-only games and replays).
    `viewers=[...]` shows only those seats' hands — used for one or more humans on one socket.
    """
    s = json.loads(game.state_json())
    hands, devs = s.pop("hands"), s.pop("dev_hand")
    bought_now = s.pop("dev_bought_this_turn", [0] * 5)
    ports_owned = s.pop("ports_owned", [[False] * 6 for _ in range(4)])
    current = int(s["current"])
    s["players"] = []
    for p in range(4):
        show = viewers is None or p in viewers
        s["players"].append({
            "cards": int(sum(hands[p])),
            "hand": hands[p] if show else None,
            "dev_cards": int(sum(devs[p])),
            "dev_hand": devs[p] if show else None,
            # Bought-this-turn counts apply only to the current seat's types.
            "dev_bought_this_turn": list(bought_now) if show and p == current else ([0] * 5 if show else None),
            "ports_owned": list(ports_owned[p]),
            "knights": s["knights"][p],
            "road_len": s["road_len"][p],
            "public_vp": s["public_vp"][p],
            "vp": s["vp"][p] if show or s["winner"] is not None else None,
        })
    for k in ("vp",):
        s.pop(k, None)
    return s


def _rollout_bot_name() -> str:
    return models.medium


def build_insights(game: ce.Game, focus: int, seats: list[str], search: dict | None = None) -> dict:
    """Assemble agent insights for `focus`. Numbers come from the net, search, or rollouts."""
    t0 = time.time()
    prod = game.expected_production()
    ports = game.port_access()
    bot = _rollout_bot_name()
    raw = json.loads(game.insight_rollouts(focus, INSIGHT_SAMPLES, int(time.time() * 1000) % (1 << 31), bot, TUNED))
    prio = game.resource_priority(focus, bot, TUNED)
    plan_raw = game.plan_hint(focus, bot, TUNED)
    plan = json.loads(plan_raw) if plan_raw else None

    net_win = None
    top_moves = []
    source = "heuristic"
    if models.net is not None:
        o = game.observe(focus)
        net_win = models.win_probs(o, np.array([focus]))[0].tolist()
        if game.acting_seat() == focus:
            top_moves = models.policy_topk(game, focus, 5)
            source = "network"
        else:
            # What-would-agent-do: evaluate from focus seat even when not acting.
            top_moves = models.policy_topk(game, focus, 5)
            source = "network"

    valued = int(np.argmax(prio))
    port_labels = []
    for r, name in enumerate(RES):
        if ports[focus][r]:
            port_labels.append(f"2:1 {name}")
    if ports[focus][5]:
        port_labels.append("3:1 any")

    advice = None
    try:
        advice = trade_advice(models.net, models.dev, game, focus)
    except Exception:  # noqa: BLE001 — insights must not break the game
        advice = None

    out = {
        "focus": focus,
        "source": source,
        "model_loaded": models.net is not None,
        "method": raw["method"],
        "samples": raw["samples"],
        "ms": 1000 * (time.time() - t0),
        "estimate": True,
        "rollout": {
            "win_rate": raw["win_rate"],
            "longest_road_rate": raw["longest_road_rate"],
            "largest_army_rate": raw["largest_army_rate"],
            "expected_turns_to_win": raw["expected_turns_to_win"],
            "exit": raw["exit"],
            "no_winner_rate": raw["no_winner_rate"],
        },
        "net_win": net_win,
        "top_moves": top_moves,
        "search": search,
        "production": prod,
        "ports": port_labels,
        "resource_priority": prio,
        "valued_resource": RES[valued],
        "plan": plan,
        "trade_advice": advice,
        "seats": seats,
    }
    return out


@app.get("/api/meta")
def meta():
    return {
        "tiers": TIERS,
        "bots": ce.bot_names(),
        "medium": models.medium,
        "model": models.model_path,
        "constants": C,
        "insight_samples": INSIGHT_SAMPLES,
        "topology": {k: np.asarray(TOPO[k]).tolist() for k in ("tile_xy", "vertex_xy", "edge_vertices", "tile_vertices")},
    }


@app.get("/api/replays")
def list_replays():
    out = []
    for p in sorted(REPLAYS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:200]:
        try:
            d = json.loads(p.read_text())
            if d.get("winner") is None and not d.get("finished"):
                continue
            out.append({"id": p.stem, "seats": d["seats"], "winner": d.get("winner"), "actions": len(d["actions"]), "time": d.get("time")})
        except (OSError, ValueError, KeyError):
            continue
    return out


@app.get("/api/replays/{rid}")
def get_replay(rid: str):
    path = REPLAYS / f"{rid}.json"
    if not path.is_file() or path.parent != REPLAYS:
        raise HTTPException(404)
    d = json.loads(path.read_text())
    g = ce.Game(int(d["seed"]), bool(d.get("friendly_robber", False)), True)
    frames = [{"state": public_state(g, None), "action": None, "label": "start", "seat": None}]
    obs_rows = [g.observe(s) for s in range(4)]
    for a in d["actions"]:
        seat = g.acting_seat()
        g.step(int(a))
        frames.append({"state": public_state(g, None), "action": int(a), "label": ce.describe_action(int(a)), "seat": seat})
        obs_rows.extend(g.observe(s) for s in range(4))
    batch = {k: np.concatenate([o[k] for o in obs_rows]) for k in ("tiles", "verts", "edges", "glob")}
    seats = np.tile(np.arange(4), len(frames))
    wp = models.win_probs(batch, seats).reshape(len(frames), 4, 4)
    # Each seat's own estimate of its own chance, normalized over the 4 seats.
    own = np.stack([wp[:, s, s] for s in range(4)], 1)
    own = own / own.sum(1, keepdims=True)
    for f, w in zip(frames, own):
        f["hud"] = w.tolist()
    if g.is_over() and g.winner() is not None:
        frames[-1]["hud"] = [1.0 if s == g.winner() else 0.0 for s in range(4)]
    return {"id": rid, "seats": d["seats"], "winner": d.get("winner"), "frames": frames}


class Session:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.game: ce.Game | None = None
        self.seats: list[str] = []
        self.ctrl: list = []
        self.actions: list[int] = []
        self.log: list[dict] = []
        self.seed = 0
        self.rid = ""
        self.delay = 0.35
        self.show_hints = True
        self.friendly_robber = False
        self.insight_seat = 0
        self._insight_task: asyncio.Task | None = None
        self._insight_token = 0
        self._last_insight_at = 0.0
        self._insight_dirty = False
        self._pending_search: dict | None = None
        self.win_hist: list[list[float]] = []

    @property
    def humans(self) -> list[int]:
        return [i for i, s in enumerate(self.seats) if s == "Human"]

    def viewers(self) -> list[int] | None:
        """Seats whose private hands this socket may see. None = show all (NPC spectate)."""
        h = self.humans
        if not h:
            return None
        return h

    async def new(self, msg: dict):
        self.seats = list(msg.get("seats") or ["Human", "Hard", "Medium", "Easy"])
        if len(self.seats) != 4:
            raise ValueError("4 seats expected")
        self.seed = int(msg.get("seed") if msg.get("seed") not in (None, "") else int(time.time() * 1000) % (1 << 31))
        self.delay = float(msg.get("delay", 0.35))
        self.show_hints = bool(msg.get("hints", True))
        self.friendly_robber = bool(msg.get("friendly_robber", False))
        focus = msg.get("insight_seat")
        bots = [i for i, s in enumerate(self.seats) if s != "Human"]
        if focus is not None:
            self.insight_seat = int(focus) % 4
        elif bots:
            self.insight_seat = bots[0]
        elif self.humans:
            self.insight_seat = self.humans[0]
        else:
            self.insight_seat = 0
        self.game = ce.Game(self.seed, self.friendly_robber, True)
        self.ctrl = [None if s == "Human" else models.controller(s, self.seed + i) for i, s in enumerate(self.seats)]
        self.actions, self.log, self.win_hist = [], [], []
        self.rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._insight_token += 1
        await self.push()
        self.schedule_insights()
        await self.run_npcs()

    def record(self, seat: int, a: int):
        g = self.game
        label = ce.describe_action(a)
        st = json.loads(g.state_json())
        dom = st.get("domestic")

        def bag_text(bag: list[int]) -> str:
            parts = [f"{n} {RES[i]}" for i, n in enumerate(bag) if n]
            return "/".join(parts) if parts else "nothing"

        if a == C["A_TRADE_SUBMIT"] and dom:
            reply = (dom.get("replies") or [None] * 4)[seat] or {}
            if reply.get("kind") == "counter":
                label = f"counters with {bag_text(reply.get('give') or [])} for {bag_text(reply.get('want') or [])}"
            else:
                label = f"offers {bag_text(dom.get('offer_give') or [])} for {bag_text(dom.get('offer_want') or [])}"
        elif a == C["A_TRADE_ACCEPT"]:
            label = "accepts the trade"
        elif a == C["A_TRADE_REJECT"]:
            label = "rejects the trade"
        elif a == C["A_TRADE_CANCEL"]:
            label = "cancels the trade"
        elif C["A_TRADE_CONFIRM"] <= a < C["A_TRADE_GIVE_INC"]:
            rel = a - C["A_TRADE_CONFIRM"] + 1
            partner = (seat + rel) % 4
            label = f"completes trade with seat {partner + 1}"
        entry = {"seat": seat, "action": a, "label": label}
        if a == C["A_ROLL"]:
            entry["roll"] = st["last_roll"]
        self.log.append(entry)
        self.log = self.log[-200:]

    async def apply(self, a: int):
        g = self.game
        seat = g.acting_seat()
        st_before = json.loads(g.state_json())
        dom_before = st_before.get("domestic") or {}
        maybe_log_human_trade(
            ROOT,
            seats=self.seats,
            seat=seat,
            action=a,
            phase=st_before.get("phase", ""),
            offer_give=dom_before.get("offer_give"),
            offer_want=dom_before.get("offer_want"),
            seed=self.seed,
            replay_id=self.rid,
        )
        g.step(a)
        self.actions.append(a)
        self.record(seat, a)
        if g.is_over():
            self.save(finished=True)
            self.schedule_insights(force=True)

    def save(self, finished: bool = True):
        """Persist a finished game only. Abandoned sessions are not written."""
        if not finished or self.game is None or not self.game.is_over():
            return
        d = {
            "seed": self.seed,
            "seats": self.seats,
            "actions": self.actions,
            "winner": self.game.winner(),
            "time": time.time(),
            "finished": True,
            "friendly_robber": self.friendly_robber,
        }
        (REPLAYS / f"{self.rid}.json").write_text(json.dumps(d))

    async def run_npcs(self):
        g = self.game
        loop = asyncio.get_running_loop()
        while g is not None and not g.is_over() and self.ctrl[g.acting_seat()] is not None:
            c = self.ctrl[g.acting_seat()]
            a = await loop.run_in_executor(None, c.act, g)
            await self.apply(int(a))
            info = getattr(c, "last_info", None)
            await self.push(search=info if isinstance(c, SearchController) else None)
            self.schedule_insights(search=info if isinstance(c, SearchController) else None)
            if self.delay > 0:
                await asyncio.sleep(self.delay)

    def schedule_insights(self, search: dict | None = None, force: bool = False):
        """Recompute insights off the main path, throttled. Do not cancel in-flight work."""
        if self.game is None:
            return
        now = time.time()
        if not force and now - self._last_insight_at < INSIGHT_MIN_INTERVAL and not self.game.is_over():
            self._insight_dirty = True
            if search is not None:
                self._pending_search = search
            return
        if self._insight_task and not self._insight_task.done():
            self._insight_dirty = True
            if search is not None:
                self._pending_search = search
            return
        self._insight_dirty = False
        self._last_insight_at = now
        self._insight_token += 1
        token = self._insight_token
        game = self.game.clone_game()
        focus = self.insight_seat
        seats = list(self.seats)
        search_copy = search if search is not None else self._pending_search
        self._pending_search = None

        async def _job():
            loop = asyncio.get_running_loop()
            try:
                data = await loop.run_in_executor(None, build_insights, game, focus, seats, search_copy)
            except Exception as err:  # noqa: BLE001 — surface to client, keep game alive
                data = {"error": str(err), "focus": focus, "estimate": True}
            if token != self._insight_token or self.game is None:
                return
            await self.ws.send_text(json.dumps({"type": "insights", "insights": data}))
            if self._insight_dirty:
                self._insight_dirty = False
                # Refresh once more after the board moved during the previous job.
                self.schedule_insights(force=True)

        self._insight_task = asyncio.create_task(_job())

    async def push(self, search: dict | None = None):
        g = self.game
        viewers = self.viewers()
        acting = g.acting_seat()
        hud_seat = self.humans[0] if self.humans else acting
        o = g.observe(hud_seat)
        win = models.win_probs(o, np.array([hud_seat]))[0].tolist()
        if g.is_over() and g.winner() is not None:
            win = [1.0 if s == g.winner() else 0.0 for s in range(4)]
        self.win_hist.append(win)
        human_turn = self.ctrl[acting] is None and not g.is_over()
        msg = {
            "type": "state",
            "state": public_state(g, viewers),
            "seats": self.seats,
            "acting": acting,
            "human_turn": human_turn,
            "legal": g.legal_actions() if human_turn else [],
            "hud": {"win": win, "from_seat": hud_seat},
            "win_hist": self.win_hist[-200:],
            "hints": models.hints(g, acting) if human_turn and self.show_hints else [],
            "log": self.log[-60:],
            "over": g.is_over(),
            "winner": g.winner(),
            "replay_id": self.rid,
            "search": search,
            "insight_seat": self.insight_seat,
            "seed": self.seed,
        }
        await self.ws.send_text(json.dumps(msg))

    async def handle(self, msg: dict):
        t = msg.get("type")
        if t == "new":
            await self.new(msg)
        elif t == "act" and self.game is not None:
            a = int(msg["action"])
            g = self.game
            if g.is_over() or self.ctrl[g.acting_seat()] is not None or not g.is_legal(a):
                await self.ws.send_text(json.dumps({"type": "error", "message": "action not legal now"}))
                return
            await self.apply(a)
            await self.push()
            self.schedule_insights()
            await self.run_npcs()
        elif t == "speed":
            self.delay = float(msg.get("delay", self.delay))
        elif t == "insight_seat" and self.game is not None:
            self.insight_seat = int(msg.get("seat", self.insight_seat)) % 4
            self.schedule_insights(force=True)


@app.websocket("/ws/game")
async def ws_game(ws: WebSocket):
    await ws.accept()
    s = Session(ws)
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            try:
                await s.handle(msg)
            except ValueError as err:
                await self_safe_error(ws, str(err))
    except WebSocketDisconnect:
        # Do not save unfinished / abandoned games as replays.
        if s._insight_task and not s._insight_task.done():
            s._insight_task.cancel()


async def self_safe_error(ws: WebSocket, message: str):
    await ws.send_text(json.dumps({"type": "error", "message": message}))


DIST = ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(DIST / "index.html")
