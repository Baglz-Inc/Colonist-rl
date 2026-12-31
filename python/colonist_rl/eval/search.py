"""Grandmaster tier: determinized look-ahead on top of the policy and value network.

For the top-k moves by policy prior, the Rust engine samples hidden states that agree with what the
acting seat has seen, plays each move, and continues with a heuristic bot until the acting seat's
next turn. The value head scores every leaf from the acting seat's view; at the root each seat
maximizes its own win probability (the MaxN rule). The prior only breaks near ties.

The policy head covers domestic trade actions (`NUM_TOTAL_ACTIONS`). Hard / Grandmaster no longer
fall back to the heuristic when only trade actions are legal.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from colonist_rl import catan_engine as ce
from colonist_rl.models.gnn import CatanNet, masked_logits

C = ce.constants()
POLICY_ACTIONS = C.get("POLICY_ACTIONS", C["NUM_TOTAL_ACTIONS"])


class NetController:
    """Hard tier: one forward pass, best move by policy (or sampled with a temperature)."""

    def __init__(self, net: CatanNet, device, greedy: bool = True, temperature: float = 1.0, seed: int = 0):
        self.net = net.eval()
        self.dev = device
        self.greedy = greedy
        self.temperature = temperature
        self.gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def evaluate(self, game: ce.Game, seat: int | None = None):
        seat = game.acting_seat() if seat is None else seat
        o = game.observe(seat)
        t = {k: torch.as_tensor(o[k], device=self.dev) for k in ("tiles", "verts", "edges", "glob", "mask")}
        logits, vlog, _ = self.net(t["tiles"], t["verts"], t["edges"], t["glob"])
        # Mask may be longer than logits only if shapes drift; crop/pad safely.
        mask = t["mask"]
        if mask.shape[-1] != logits.shape[-1]:
            m = torch.zeros_like(logits, dtype=torch.bool)
            n = min(mask.shape[-1], logits.shape[-1])
            m[..., :n] = mask[..., :n]
            mask = m
        probs = torch.softmax(masked_logits(logits, mask), -1)[0].cpu().numpy()
        value = torch.softmax(vlog, -1)[0].cpu().numpy()
        return probs, value

    def act(self, game: ce.Game) -> int:
        legal = game.legal_actions()
        if len(legal) == 1:
            return legal[0]
        probs, _ = self.evaluate(game)
        masked = np.zeros_like(probs)
        for a in legal:
            if a < len(masked):
                masked[a] = probs[a]
        if masked.sum() <= 0:
            return int(legal[0])
        if self.greedy:
            return int(np.argmax(masked))
        p = masked ** (1.0 / self.temperature)
        p = p / p.sum()
        return int(np.random.default_rng(int(torch.randint(0, 1 << 30, (1,), generator=self.gen))).choice(len(p), p=p))


class SearchController:
    def __init__(self, net: CatanNet, device, top_k: int = 6, determinizations: int = 24, turns: int = 1,
                 rollout_bot: str = "Balanced", tuned_dir: str | None = "params/tuned", budget_ms: float = 500.0,
                 prior_weight: float = 0.02, seed: int = 0):
        self.base = NetController(net, device)
        self.net = net.eval()
        self.dev = device
        self.top_k = top_k
        self.dets = determinizations
        self.turns = turns
        self.rollout_bot = rollout_bot
        self.tuned_dir = tuned_dir
        self.budget = budget_ms / 1000.0
        self.prior_weight = prior_weight
        self.calls = 0
        self.seed = seed
        self.last_info: dict = {}

    @torch.no_grad()
    def leaf_values(self, leaves: dict) -> np.ndarray:
        n = len(leaves["candidate"])
        out = np.zeros(n, dtype=np.float32)
        if n == 0:
            return out
        t = {k: torch.as_tensor(leaves[k], device=self.dev) for k in ("tiles", "verts", "edges", "glob")}
        _, vlog, _ = self.net(t["tiles"], t["verts"], t["edges"], t["glob"])
        out[:] = torch.softmax(vlog, -1)[:, 0].cpu().numpy()
        tw = leaves["terminal_winner"]
        done = leaves["over"]
        out[done] = (tw[done] == 0).astype(np.float32)
        return out

    def act(self, game: ce.Game) -> int:
        legal = game.legal_actions()
        if len(legal) == 1:
            return legal[0]
        # Look-ahead is expensive on compose micro-actions; use the policy there.
        if game.phase() == "TradeCompose":
            return self.base.act(game)
        t0 = time.time()
        probs, value = self.base.evaluate(game)
        legal_set = set(legal)
        order = [a for a in np.argsort(-probs) if probs[a] > 0 and a in legal_set][: self.top_k]
        if not order:
            return int(legal[0])
        if len(order) == 1:
            return int(order[0])
        self.calls += 1
        dets = self.dets
        scores = np.zeros(len(order))
        counts = np.zeros(len(order))
        rounds = 0
        while True:
            leaves = game.search_leaves([int(a) for a in order], dets, self.seed * 1_000_003 + self.calls * 7919 + rounds,
                                        self.rollout_bot, self.turns, self.tuned_dir)
            v = self.leaf_values(leaves)
            np.add.at(scores, leaves["candidate"], v)
            np.add.at(counts, leaves["candidate"], 1)
            rounds += 1
            spent = time.time() - t0
            if spent * (rounds + 1) / rounds > self.budget or rounds >= 4:
                break
        mean = scores / np.maximum(counts, 1)
        final = mean + self.prior_weight * np.log(np.maximum(probs[order], 1e-6))
        best = int(order[int(np.argmax(final))])
        self.last_info = {
            "candidates": [(int(a), ce.describe_action(int(a)), float(probs[a]), float(m)) for a, m in zip(order, mean)],
            "root_value": value.tolist(),
            "ms": 1000 * (time.time() - t0),
            "leaves": int(counts.sum()),
        }
        return best


class BotController:
    def __init__(self, name: str, tuned_dir: str | None = "params/tuned", seed: int = 0):
        self.name = name
        self.tuned_dir = tuned_dir
        self.rng = np.random.default_rng(seed)

    def act(self, game: ce.Game) -> int:
        legal = game.legal_actions()
        if len(legal) == 1:
            return legal[0]
        return game.bot_action(self.name, int(self.rng.integers(1 << 62)), self.tuned_dir)


_W: dict = {}


def _worker_init(model_path: str, spec: list[str], tuned_dir: str, dets: int, top_k: int):
    torch.set_num_threads(1)
    from colonist_rl.models import gnn

    net = gnn.load(model_path, "cpu").eval()
    _W["make"] = lambda seed: [
        SearchController(net, "cpu", top_k=top_k, determinizations=dets, tuned_dir=tuned_dir, seed=seed) if s == "Grandmaster"
        else NetController(net, "cpu") if s == "Hard"
        else BotController(s, tuned_dir, seed)
        for s in spec
    ]


def _worker_board(b: int) -> dict:
    return play_match(_W["make"](b), 4, seed=b)


def match_parallel(model_path: str, spec: list[str], boards: int, workers: int = 12, tuned_dir: str = "params/tuned",
                   dets: int = 24, top_k: int = 6) -> dict:
    """`spec` names the controller for each of the 4 entries (seats rotate on each board)."""
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(workers, initializer=_worker_init, initargs=(model_path, spec, tuned_dir, dets, top_k)) as pool:
        parts = pool.map(_worker_board, range(boards), chunksize=1)
    wins = np.sum([p["wins"] for p in parts], 0)
    games = sum(p["games"] for p in parts)
    return {"spec": spec, "games": games, "wins": wins.tolist(), "win_rate": (wins / games).tolist(), "no_winner": sum(p["no_winner"] for p in parts)}


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo/final.pt")
    ap.add_argument("--spec", default="Grandmaster,Hard,Hard,Hard")
    ap.add_argument("--boards", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dets", type=int, default=24)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--tuned-dir", default="params/tuned")
    ap.add_argument("--out", default=None, help="JSON file; results are added under the spec key")
    args = ap.parse_args(argv)
    t0 = time.time()
    r = match_parallel(args.model, args.spec.split(","), args.boards, args.workers, args.tuned_dir, args.dets, args.top_k)
    r["seconds"] = time.time() - t0
    r["model"] = args.model
    print(r)
    if args.out:
        import json
        from pathlib import Path

        out = Path(args.out)
        report = json.loads(out.read_text()) if out.exists() else {}
        report[args.spec] = r
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))


def play_match(controllers: list, games: int, seed: int = 0, max_steps: int = 6000) -> dict:
    """Sequential games with seat rotation on each board. `controllers[i]` has `act(game)`; returns
    win counts per controller index."""
    wins = np.zeros(len(controllers))
    played = 0
    no_winner = 0
    for b in range(0, games, 4):
        board_seed = seed * 100_000 + b
        for rot in range(4):
            seats = [(i + rot) % 4 for i in range(4)]  # seat s is played by controller seats[s]
            g = ce.Game(board_seed, False, False)
            steps = 0
            while not g.is_over() and steps < max_steps:
                s = g.acting_seat()
                g.step(controllers[seats[s]].act(g))
                steps += 1
            w = g.winner()
            if w is None:
                no_winner += 1
            else:
                wins[seats[w]] += 1
            played += 1
    return {"games": played, "wins": wins.tolist(), "no_winner": no_winner}


if __name__ == "__main__":
    main()
