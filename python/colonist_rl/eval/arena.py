"""Evaluation of network policies against Rust bots and against each other on the VecEnv."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from colonist_rl import catan_engine as ce
from colonist_rl.models.gnn import CatanNet, masked_logits

DEFAULT_TUNED = "params/tuned"


class NetPolicy:
    """Pick actions with a network. `greedy` takes the arg-max of the masked policy."""

    def __init__(self, net: CatanNet, device, greedy: bool = True, temperature: float = 1.0):
        self.net = net.eval()
        self.device = device
        self.greedy = greedy
        self.temperature = temperature

    @torch.no_grad()
    def act(self, obs: dict, idx: np.ndarray) -> np.ndarray:
        d = self.device
        t = lambda k: torch.as_tensor(obs[k][idx], device=d)
        logits, _, _ = self.net(t("tiles"), t("verts"), t("edges"), t("glob"))
        logits = masked_logits(logits, t("mask"))
        if self.greedy:
            a = logits.argmax(-1)
        else:
            a = torch.distributions.Categorical(logits=logits / self.temperature).sample()
        return a.cpu().numpy()


@dataclass
class Results:
    games: int = 0
    wins: dict = field(default_factory=dict)
    vp: dict = field(default_factory=dict)
    turns: list = field(default_factory=list)

    def win_rate(self, code: int) -> float:
        return self.wins.get(code, 0) / max(1, self.games)

    def wilson(self, code: int, z: float = 1.96) -> tuple[float, float]:
        n = max(1, self.games)
        p = self.win_rate(code)
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return c - h, c + h

    def fmt(self, code: int) -> str:
        lo, hi = self.wilson(code)
        return f"{100 * self.win_rate(code):.1f}% (95% CI {100 * lo:.1f} to {100 * hi:.1f}, n={self.games})"


def evaluate(
    controllers: dict,
    bots: list[str],
    seatings: np.ndarray,
    games: int,
    seed: int = 0,
    num_envs: int = 256,
    tuned_dir: str | None = DEFAULT_TUNED,
    duplicate: bool = True,
) -> Results:
    """Play `games` games. `controllers` maps Python seat codes (>= 0) to objects with `act`.

    Each environment plays the same number of games and later results are dropped, so short games
    are not over-counted. In duplicate mode the quota per environment is a multiple of 4.
    """
    per_env = math.ceil(games / num_envs)
    if duplicate:
        per_env = 4 * math.ceil(per_env / 4)
    env = ce.VecEnv(num_envs, seed, bots or ["Random"], tuned_dir, False, duplicate)
    env.set_seating(np.asarray(seatings, dtype=np.int64))
    obs = env.reset()
    done = np.zeros(num_envs, dtype=np.int64)
    res = Results()
    while (done < per_env).any():
        actions = np.zeros(num_envs, dtype=np.int64)
        for code, pol in controllers.items():
            idx = np.nonzero(obs["ctrl"] == code)[0]
            if len(idx):
                actions[idx] = pol.act(obs, idx)
        obs = env.step(actions)
        for k, e in enumerate(obs["ended_env"]):
            if done[e] >= per_env:
                continue
            done[e] += 1
            seats = obs["ended_seats"][k]
            w = obs["ended_winner"][k]
            res.games += 1
            res.turns.append(int(obs["ended_turns"][k]))
            for s, c in enumerate(seats):
                c = int(c)
                res.vp.setdefault(c, []).append(float(obs["ended_vp"][k][s]))
            if w >= 0:
                c = int(seats[w])
                res.wins[c] = res.wins.get(c, 0) + 1
    return res


def vs_bots(policy, opponents: list[str], games: int, seed: int = 0, num_envs: int = 256, tuned_dir=DEFAULT_TUNED) -> Results:
    """Policy (code 0) against three bot seats drawn from `opponents`, duplicate boards."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(64):
        picks = rng.integers(0, len(opponents), 3)
        rows.append([0] + [-(int(p) + 1) for p in picks])
    return evaluate({0: policy}, opponents, np.array(rows), games, seed, num_envs, tuned_dir)


def head_to_head(policy_a, policy_b, games: int, seed: int = 0, num_envs: int = 256) -> Results:
    """Two policies, two seats each (codes 0 and 1), duplicate boards with rotated seating."""
    rows = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])
    return evaluate({0: policy_a, 1: policy_b}, [], rows, games, seed, num_envs, None)
