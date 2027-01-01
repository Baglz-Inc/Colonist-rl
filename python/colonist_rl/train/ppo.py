"""Stage B: masked PPO with a privileged critic, a decaying KL anchor to the imitation policy,
annealed VP shaping, and a league (self-play, PFSP snapshots, fixed Rust bot anchors).
Stage C (`--refit-value`) refits the public win-probability head on games of the final policy.

Turn order in Catan is irregular (discards and steals interrupt turns), so every (env, seat) pair
keeps its own chain of decisions. A transition links to the same seat's next decision; GAE runs
backwards along these links. The last open transition of each chain moves to the next rollout.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from colonist_rl import catan_engine as ce
from colonist_rl.eval.arena import NetPolicy, head_to_head, vs_bots
from colonist_rl.models import gnn
from colonist_rl.models.gnn import CatanNet, masked_logits
from colonist_rl.models.symmetry import Symmetries

OBS_KEYS = ["tiles", "verts", "edges", "glob", "priv", "mask"]
ANCHORS = ["Easy", "Balanced", "OwsPlus", "DevCardRush", "CityEngine", "RoadBuilder", "PortMaster", "BoardAdaptive"]
LEARNER, SNAPSHOT = 0, 1


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def linear(start: float, end: float, frac: float, until: float) -> float:
    if until <= 0:
        return end
    x = min(1.0, frac / until)
    return start + (end - start) * x


def resolve_init_path(init_arg: str) -> str | None:
    """Warm-start checkpoint: explicit --init, then models/hard.pt, then runs/imitation/model.pt."""
    for p in (init_arg, "models/hard.pt", "runs/imitation/model.pt"):
        if p and Path(p).exists():
            return p
    return None


class League:
    """Snapshot pool with prioritized fictitious self-play: harder opponents are drawn more."""

    def __init__(self, out: Path, max_size: int = 20):
        self.dir = out / "league"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.snaps: list[dict] = []
        self.max_size = max_size

    def add(self, net: CatanNet, tag: str):
        path = self.dir / f"{tag}.pt"
        gnn.save(net, path)
        self.snaps.append({"tag": tag, "path": str(path), "wins": 1.0, "games": 2.0})
        if len(self.snaps) > self.max_size:
            self.snaps.pop(1)  # keep the first (imitation) snapshot

    def sample(self, rng: np.random.Generator) -> int:
        p = np.array([s["wins"] / s["games"] for s in self.snaps])
        w = (1.0 - p) ** 2 + 1e-3
        return int(rng.choice(len(self.snaps), p=w / w.sum()))

    def record(self, i: int, learner_won: bool, snapshot_won: bool):
        s = self.snaps[i]
        if learner_won or snapshot_won:
            s["games"] += 1
            s["wins"] += 1.0 if learner_won else 0.0


class Rollout:
    """Flat transition store with per-seat links."""

    def __init__(self):
        self.cols: dict[str, list] = {k: [] for k in OBS_KEYS + ["action", "logp", "value", "anchor_logp", "vp", "game"]}
        self.reward: list[float] = []
        self.done: list[bool] = []
        self.next: list[int] = []
        self.closed: list[bool] = []
        self.n = 0

    def add(self, rows: dict) -> np.ndarray:
        m = len(rows["action"])
        for k, v in rows.items():
            self.cols[k].append(v)
        ids = np.arange(self.n, self.n + m)
        self.reward.extend([0.0] * m)
        self.done.extend([False] * m)
        self.next.extend([-1] * m)
        self.closed.extend([False] * m)
        self.n += m
        return ids

    def finish(self) -> dict:
        out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in self.cols.items()}
        out["reward"] = np.array(self.reward, dtype=np.float32)
        out["done"] = np.array(self.done, dtype=bool)
        out["next"] = np.array(self.next, dtype=np.int64)
        out["closed"] = np.array(self.closed, dtype=bool)
        return out


def gae(buf: dict, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(buf["reward"])
    adv = np.zeros(n, dtype=np.float32)
    v = buf["value"].astype(np.float32)
    for i in range(n - 1, -1, -1):
        if not buf["closed"][i]:
            continue
        nx = buf["next"][i]
        if buf["done"][i] or nx < 0:
            delta = buf["reward"][i] - v[i]
            adv[i] = delta
        else:
            delta = buf["reward"][i] + gamma * v[nx] - v[i]
            adv[i] = delta + gamma * lam * (adv[nx] if buf["closed"][nx] else 0.0)
    return adv, adv + v


class Trainer:
    def __init__(self, args):
        self.args = args
        self.dev = device()
        self.rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tb = SummaryWriter(self.out / "tb")
        init_path = resolve_init_path(args.init)
        if init_path:
            self.net = gnn.load(init_path, self.dev)
            self.anchor = gnn.load(init_path, self.dev).eval()
        else:
            self.net = CatanNet(args.hidden, args.layers).to(self.dev)
            self.anchor = None
        for p in (self.anchor.parameters() if self.anchor else []):
            p.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=args.lr, eps=1e-5, weight_decay=0.0)
        self.syms = Symmetries(self.dev)
        self.league = League(self.out)
        self.league.add(self.net, "snap_000")
        self.best_path = self.out / "best.pt"
        gnn.save(self.net, self.best_path, {"update": 0})
        self.snapshot_net = gnn.load(self.league.snaps[0]["path"], self.dev).eval()
        self.snapshot_idx = 0
        self.env = ce.VecEnv(args.envs, args.seed, ANCHORS, args.tuned_dir, False, False)
        self.pending: dict[tuple[int, int], tuple[int, float]] = {}
        self.carry: dict | None = None
        self.game_counter = np.zeros(args.envs, dtype=np.int64)
        self.recent = deque(maxlen=2000)
        self.recent_anchor = deque(maxlen=2000)
        self.update = 0

    def seating_pool(self) -> np.ndarray:
        rows = [[LEARNER] * 4] * 8
        rows += [[SNAPSHOT if s != k else LEARNER for s in range(4)] for k in range(4)]
        for k in range(4):
            picks = [-(int(p) + 1) for p in self.rng.integers(0, len(ANCHORS), 3)]
            r = picks[:k] + [LEARNER] + picks[k:]
            rows.append(r)
        return np.array(rows, dtype=np.int64)

    @torch.no_grad()
    def policy_step(self, net, obs, idx, with_critic: bool):
        d = self.dev
        t = {k: torch.as_tensor(obs[k][idx], device=d) for k in OBS_KEYS}
        logits, _, critic = net(t["tiles"], t["verts"], t["edges"], t["glob"], t["priv"] if with_critic else None)
        logits = masked_logits(logits, t["mask"])
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        out = {"action": a, "logp": dist.log_prob(a)}
        if with_critic:
            out["value"] = critic
        if with_critic and self.anchor is not None:
            al, _, _ = self.anchor(t["tiles"], t["verts"], t["edges"], t["glob"])
            out["anchor_logp"] = torch.log_softmax(masked_logits(al, t["mask"]), -1)
        return {k: v.cpu().numpy() for k, v in out.items()}

    def collect(self, obs, frac: float):
        a = self.args
        shaping = linear(a.vp_shaping, 0.0, frac, a.shaping_until)
        buf = Rollout()
        self.pending = {}
        if self.carry is not None:
            ids = buf.add(self.carry["rows"])
            for (key, _), i in zip(self.carry["keys"], ids):
                self.pending[key] = (int(i), float(self.carry["rows"]["vp"][i - ids[0]]))
        game_winner: dict[int, int] = {}
        for _ in range(a.steps):
            actions = np.zeros(a.envs, dtype=np.int64)
            li = np.nonzero(obs["ctrl"] == LEARNER)[0]
            si = np.nonzero(obs["ctrl"] == SNAPSHOT)[0]
            if len(si):
                actions[si] = self.policy_step(self.snapshot_net, obs, si, False)["action"]
            if len(li):
                r = self.policy_step(self.net, obs, li, True)
                actions[li] = r["action"]
                rows = {k: obs[k][li] for k in OBS_KEYS}
                rows.update(action=r["action"], logp=r["logp"], value=r["value"], vp=obs["vp"][li].astype(np.float32))
                rows["anchor_logp"] = r.get("anchor_logp", np.zeros((len(li), 1), np.float32))
                rows["game"] = (li * 1_000_000 + self.game_counter[li]) * 4 + obs["seat"][li]
                ids = buf.add(rows)
                for j, e in enumerate(li):
                    key = (int(e), int(obs["seat"][e]))
                    if key in self.pending:
                        pi, pvp = self.pending[key]
                        buf.reward[pi] += shaping * (float(obs["vp"][e]) - pvp)
                        buf.next[pi] = int(ids[j])
                        buf.closed[pi] = True
                    self.pending[key] = (int(ids[j]), float(obs["vp"][e]))
            obs = self.env.step(actions)
            for k, e in enumerate(obs["ended_env"]):
                e = int(e)
                seats = obs["ended_seats"][k]
                w = int(obs["ended_winner"][k])
                vps = obs["ended_vp"][k]
                gid = e * 1_000_000 + int(self.game_counter[e])
                game_winner[gid] = w
                self.game_counter[e] += 1
                learner_seats = [s for s in range(4) if seats[s] == LEARNER]
                kind = "self" if len(learner_seats) == 4 else ("snap" if any(c == SNAPSHOT for c in seats) else "anchor")
                for s in learner_seats:
                    key = (e, s)
                    if key in self.pending:
                        pi, pvp = self.pending.pop(key)
                        buf.reward[pi] += (1.0 if w == s else 0.0) + shaping * (float(vps[s]) - pvp)
                        buf.done[pi] = True
                        buf.closed[pi] = True
                if kind == "snap":
                    self.league.record(self.snapshot_idx, w >= 0 and seats[w] == LEARNER, w >= 0 and seats[w] == SNAPSHOT)
                if kind == "anchor":
                    self.recent_anchor.append(1.0 if w >= 0 and seats[w] == LEARNER else 0.0)
                self.recent.append(int(obs["ended_turns"][k]))
        data = buf.finish()
        open_ids = np.array(sorted(i for i, _ in self.pending.values()), dtype=np.int64)
        keys = sorted(self.pending.items(), key=lambda kv: kv[1][0])
        self.carry = {"rows": {k: data[k][open_ids] for k in self.cols_to_carry()}, "keys": keys} if len(open_ids) else None
        # Value-head targets: relative winner for transitions whose game ended in this rollout.
        g = data["game"]
        seat = g % 4
        gid = g // 4
        wr = np.array([game_winner.get(int(x), -2) for x in gid], dtype=np.int64)
        data["winner_rel"] = np.where(wr >= 0, (wr - seat) % 4, -1)
        data["shaping"] = shaping
        return obs, data

    @staticmethod
    def cols_to_carry():
        return OBS_KEYS + ["action", "logp", "value", "anchor_logp", "vp", "game"]

    def train(self, data: dict, frac: float) -> dict:
        a = self.args
        adv, ret = gae(data, a.gamma, a.lam)
        idx_all = np.nonzero(data["closed"])[0]
        if len(idx_all) < a.minibatch:
            return {}
        if self.anchor is not None:
            kl_decay = linear(a.kl_anchor, 0.0, frac, a.anchor_until)
            kl_coef = max(a.kl_floor, kl_decay)
        else:
            kl_coef = 0.0
        lr = a.lr * (1.0 - 0.9 * frac)
        for g in self.opt.param_groups:
            g["lr"] = lr
        stats = {"pg": [], "vf": [], "ent": [], "kl_anchor": [], "approx_kl": [], "clipfrac": [], "value_ce": []}
        dev = self.dev
        for _ in range(a.epochs):
            order = self.rng.permutation(idx_all)
            for s in range(0, len(order) - a.minibatch + 1, a.minibatch):
                mb = order[s : s + a.minibatch]
                b = {k: torch.as_tensor(data[k][mb], device=dev) for k in OBS_KEYS}
                act = torch.as_tensor(data["action"][mb], device=dev, dtype=torch.long)
                k_sym = int(self.rng.integers(0, self.syms.n)) if a.sym_aug else 0
                b, act = self.syms.apply(k_sym, b, act)
                old_logp = torch.as_tensor(data["logp"][mb], device=dev)
                A = torch.as_tensor(adv[mb], device=dev)
                A = (A - A.mean()) / (A.std() + 1e-8)
                R = torch.as_tensor(ret[mb], device=dev)
                logits, vlog, critic = self.net(b["tiles"], b["verts"], b["edges"], b["glob"], b["priv"])
                logits = masked_logits(logits, b["mask"])
                logp_all = torch.log_softmax(logits, -1)
                logp = logp_all.gather(1, act[:, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp)
                pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                vf = F.mse_loss(critic, R)
                p_all = logp_all.exp()
                ent = -(p_all * logp_all.clamp(min=-30)).sum(-1).mean()
                loss = pg + a.vf_coef * vf - a.ent_coef * ent
                if kl_coef > 0:
                    anc = torch.as_tensor(data["anchor_logp"][mb], device=dev)
                    if k_sym:
                        anc = anc[:, self.syms.act_inv[k_sym]]
                    kl = (p_all * (logp_all.clamp(min=-30) - anc.clamp(min=-30))).sum(-1).mean()
                    loss = loss + kl_coef * kl
                    stats["kl_anchor"].append(kl.item())
                wr = torch.as_tensor(data["winner_rel"][mb], device=dev)
                has = wr >= 0
                if has.any():
                    vce = F.cross_entropy(vlog[has], wr[has])
                    loss = loss + a.value_head_coef * vce
                    stats["value_ce"].append(vce.item())
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), a.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["pg"].append(pg.item())
                    stats["vf"].append(vf.item())
                    stats["ent"].append(ent.item())
                    stats["approx_kl"].append(((ratio - 1) - torch.log(ratio)).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > a.clip).float().mean().item())
        out = {k: float(np.mean(v)) for k, v in stats.items() if v}
        out.update(kl_coef=kl_coef, lr=lr, samples=len(idx_all), adv_std=float(adv[idx_all].std()), ret_mean=float(ret[idx_all].mean()))
        return out

    def gate(self) -> dict:
        a = self.args
        cur = NetPolicy(self.net, self.dev, greedy=True)
        best = NetPolicy(gnn.load(self.best_path, self.dev), self.dev, greedy=True)
        r = head_to_head(cur, best, a.gate_games, seed=1000 + self.update, num_envs=min(256, a.gate_games // 4))
        w0, w1 = r.wins.get(0, 0), r.wins.get(1, 0)
        n = max(1, w0 + w1)
        share = w0 / n
        z = 1.96
        lo = (share + z * z / (2 * n) - z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))) / (1 + z * z / n)
        promoted = lo > 0.5
        if promoted:
            gnn.save(self.net, self.best_path, {"update": self.update})
        return {"gate_share": share, "gate_lo": lo, "promoted": promoted}

    def run(self):
        a = self.args
        self.env.set_seating(self.seating_pool())
        obs = self.env.reset()
        t0 = time.time()
        log = []
        for u in range(1, a.updates + 1):
            self.update = u
            frac = (u - 1) / a.updates
            if u > 1:
                self.snapshot_idx = self.league.sample(self.rng)
                self.snapshot_net = gnn.load(self.league.snaps[self.snapshot_idx]["path"], self.dev).eval()
                self.env.set_seating(self.seating_pool())
            t1 = time.time()
            obs, data = self.collect(obs, frac)
            t2 = time.time()
            self.net.train()
            st = self.train(data, frac)
            self.net.eval()
            t3 = time.time()
            st.update(
                update=u,
                rollout_s=t2 - t1,
                train_s=t3 - t2,
                mean_turns=float(np.mean(self.recent)) if self.recent else 0.0,
                anchor_win=float(np.mean(self.recent_anchor)) if self.recent_anchor else 0.0,
                shaping=data["shaping"],
                snapshot=self.league.snaps[self.snapshot_idx]["tag"],
            )
            if u % a.snapshot_every == 0:
                self.league.add(self.net, f"snap_{u:03d}")
            if u % a.gate_every == 0 or u == a.updates:
                st.update(self.gate())
            for k, v in st.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.tb.add_scalar(f"ppo/{k}", v, u)
            log.append(st)
            print(
                f"u{u} samples {st.get('samples', 0)} pg {st.get('pg', 0):.3f} vf {st.get('vf', 0):.4f} ent {st.get('ent', 0):.2f} "
                f"klA {st.get('kl_anchor', 0):.3f} akl {st.get('approx_kl', 0):.4f} anchorWin {st['anchor_win']:.3f} "
                f"turns {st['mean_turns']:.0f} roll {st['rollout_s']:.0f}s train {st['train_s']:.0f}s"
                + (f" gate {st['gate_share']:.3f} lo {st['gate_lo']:.3f} promoted {st['promoted']}" if "gate_share" in st else ""),
                flush=True,
            )
            gnn.save(self.net, self.out / "last.pt", {"update": u})
        (self.out / "train_log.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"done in {time.time() - t0:.0f}s")


@torch.no_grad()
def refit_value(model_path: str, out_path: str, games: int, envs: int, steps_per_epoch: int, dev, tuned_dir: str, seed: int = 5):
    """Stage C: fit only the public value head to outcomes of games where the final policy plays
    all four seats. The trunk is frozen."""
    net = gnn.load(model_path, dev)
    env = ce.VecEnv(envs, seed, ["Random"], tuned_dir, False, False)
    env.set_seating(np.array([[0, 0, 0, 0]]))
    obs = env.reset()
    pol = NetPolicy(net, dev, greedy=False)
    feats, keys = [], []
    counter = np.zeros(envs, dtype=np.int64)
    winners: dict[int, int] = {}
    finished = 0
    while finished < games:
        idx = np.arange(envs)
        t = {k: torch.as_tensor(obs[k], device=dev) for k in ["tiles", "verts", "edges", "glob"]}
        *_, pooled = net.trunk(t["tiles"], t["verts"], t["edges"], t["glob"])
        if net.training:
            net.eval()
        if np.random.random() < 0.25:
            feats.append(pooled.cpu())
            keys.append(((idx * 1_000_000 + counter) * 4 + obs["seat"]).copy())
        actions = pol.act(obs, idx)
        obs = env.step(actions)
        for k, e in enumerate(obs["ended_env"]):
            winners[int(e) * 1_000_000 + int(counter[e])] = int(obs["ended_winner"][k])
            counter[e] += 1
            finished += 1
    X = torch.cat(feats)
    K = np.concatenate(keys)
    wr = np.array([winners.get(int(k // 4), -1) for k in K])
    y = np.where(wr >= 0, (wr - K % 4) % 4, -1)
    keep = y >= 0
    X, y = X[keep].to(dev), torch.as_tensor(y[keep], device=dev)
    with torch.enable_grad():
        head = net.value_head
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        n = len(y)
        for ep in range(steps_per_epoch):
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for s in range(0, n, 4096):
                mb = perm[s : s + 4096]
                loss = F.cross_entropy(head(X[mb]), y[mb])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(mb)
            print(f"value refit epoch {ep + 1}: CE {tot / n:.4f} on {n} positions")
    gnn.save(net, out_path, {"stage": "value_refit"})
    return tot / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/imitation/model.pt")
    ap.add_argument("--out", default="runs/ppo")
    ap.add_argument("--updates", type=int, default=50)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--value-head-coef", type=float, default=0.25)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--kl-anchor", type=float, default=0.1)
    ap.add_argument(
        "--kl-floor",
        type=float,
        default=0.02,
        help="minimum KL anchor coef when an imitation anchor exists; limits collapse to always-reject",
    )
    ap.add_argument("--anchor-until", type=float, default=0.5, help="run fraction where the KL anchor reaches 0")
    ap.add_argument("--vp-shaping", type=float, default=0.05)
    ap.add_argument("--shaping-until", type=float, default=0.3)
    ap.add_argument("--sym-aug", action="store_true", default=True)
    ap.add_argument("--snapshot-every", type=int, default=5)
    ap.add_argument("--gate-every", type=int, default=10)
    ap.add_argument("--gate-games", type=int, default=2000)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tuned-dir", default="params/tuned")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refit-value", action="store_true", help="run Stage C on best.pt after training")
    ap.add_argument("--refit-games", type=int, default=4000)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args(argv)
    if not args.skip_train:
        Trainer(args).run()
    if args.refit_value:
        out = Path(args.out)
        refit_value(str(out / "best.pt"), str(out / "final.pt"), args.refit_games, 512, 3, device(), args.tuned_dir)
        cur = gnn.load(out / "final.pt", device())
        r = vs_bots(NetPolicy(cur, device()), ANCHORS[1:], 2000, seed=11, tuned_dir=args.tuned_dir)
        print("final policy vs tuned anchors:", r.fmt(0))


if __name__ == "__main__":
    main()
