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
from colonist_rl.models import gnn

C = ce.constants()
TOPO = ce.topology_arrays()
ROOT = Path(os.environ.get("COLONIST_ROOT", Path(__file__).resolve().parents[3]))
TUNED = str(ROOT / "params" / "tuned")
REPLAYS = ROOT / "runs" / "replays"
REPLAYS.mkdir(parents=True, exist_ok=True)
MODEL_CANDIDATES = ["models/hard.pt", "runs/ppo/final.pt", "runs/ppo/best.pt", "runs/imitation/model.pt"]
TIERS = ["Easy", "Medium", "Hard", "Grandmaster"]
RES = ["wood", "brick", "sheep", "wheat", "ore"]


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
    def hints(self, game: ce.Game, seat: int, k: int = 3) -> list[dict]:
        if self.net is None or game.acting_seat() != seat:
            return []
        probs, _ = NetController(self.net, self.dev).evaluate(game, seat)
        top = np.argsort(-probs)[:k]
        return [{"action": int(a), "label": ce.describe_action(int(a)), "prob": float(probs[a])} for a in top if probs[a] > 0]


models = Models()
app = FastAPI(title="colonist-rl")


def public_state(game: ce.Game, viewer: int | None) -> dict:
    """Game state as the viewer may see it. `viewer=None` shows everything (NPC-only games, replays)."""
    s = json.loads(game.state_json())
    hands, devs = s.pop("hands"), s.pop("dev_hand")
    s["players"] = []
    for p in range(4):
        show = viewer is None or viewer == p
        s["players"].append({
            "cards": sum(hands[p]),
            "hand": hands[p] if show else None,
            "dev_cards": sum(devs[p]),
            "dev_hand": devs[p] if show else None,
            "knights": s["knights"][p],
            "road_len": s["road_len"][p],
            "public_vp": s["public_vp"][p],
            "vp": s["vp"][p] if show or s["winner"] is not None else None,
        })
    for k in ("vp",):
        s.pop(k, None)
    return s


@app.get("/api/meta")
def meta():
    return {
        "tiers": TIERS,
        "bots": ce.bot_names(),
        "medium": models.medium,
        "model": models.model_path,
        "constants": C,
        "topology": {k: np.asarray(TOPO[k]).tolist() for k in ("tile_xy", "vertex_xy", "edge_vertices", "tile_vertices")},
    }


@app.get("/api/replays")
def list_replays():
    out = []
    for p in sorted(REPLAYS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:200]:
        try:
            d = json.loads(p.read_text())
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

    @property
    def humans(self) -> list[int]:
        return [i for i, s in enumerate(self.seats) if s == "Human"]

    def viewer(self) -> int | None:
        h = self.humans
        return h[0] if len(h) == 1 else None

    async def new(self, msg: dict):
        self.seats = list(msg.get("seats") or ["Human", "Hard", "Medium", "Easy"])
        if len(self.seats) != 4:
            raise ValueError("4 seats expected")
        self.seed = int(msg.get("seed") or int(time.time() * 1000) % (1 << 31))
        self.delay = float(msg.get("delay", 0.35))
        self.show_hints = bool(msg.get("hints", True))
        self.game = ce.Game(self.seed, bool(msg.get("friendly_robber", False)), True)
        self.ctrl = [None if s == "Human" else models.controller(s, self.seed + i) for i, s in enumerate(self.seats)]
        self.actions, self.log = [], []
        self.rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        await self.push()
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
        g.step(a)
        self.actions.append(a)
        self.record(seat, a)
        if g.is_over():
            self.save()

    def save(self):
        d = {"seed": self.seed, "seats": self.seats, "actions": self.actions, "winner": self.game.winner(), "time": time.time()}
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
            if self.delay > 0:
                await asyncio.sleep(self.delay)

    async def push(self, search: dict | None = None):
        g = self.game
        v = self.viewer()
        acting = g.acting_seat()
        hud_seat = v if v is not None else acting
        o = g.observe(hud_seat)
        win = models.win_probs(o, np.array([hud_seat]))[0].tolist()
        if g.is_over() and g.winner() is not None:
            win = [1.0 if s == g.winner() else 0.0 for s in range(4)]
        human_turn = self.ctrl[acting] is None and not g.is_over()
        msg = {
            "type": "state",
            "state": public_state(g, v if self.humans else None),
            "seats": self.seats,
            "acting": acting,
            "human_turn": human_turn,
            "legal": g.legal_actions() if human_turn else [],
            "hud": {"win": win, "from_seat": hud_seat},
            "hints": models.hints(g, acting) if human_turn and self.show_hints else [],
            "log": self.log[-60:],
            "over": g.is_over(),
            "winner": g.winner(),
            "replay_id": self.rid,
            "search": search,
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
            await self.run_npcs()
        elif t == "speed":
            self.delay = float(msg.get("delay", self.delay))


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
                await ws.send_text(json.dumps({"type": "error", "message": str(err)}))
    except WebSocketDisconnect:
        if s.game is not None and s.actions and not s.game.is_over():
            s.save()


DIST = ROOT / "web" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(DIST / "index.html")
