"""Stage A: imitation warm start from archetype-bot games (and validated 43k samples if present).

Bot games are generated online in Rust, so no dataset is stored. Every sample is augmented with a
random board symmetry. Moves by the eventual winner get a higher weight.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from colonist_rl import catan_engine as ce
from colonist_rl.eval.arena import NetPolicy, vs_bots
from colonist_rl.models import gnn
from colonist_rl.models.gnn import CatanNet, masked_logits
from colonist_rl.models.symmetry import Symmetries

TEACHERS = ["Balanced", "OwsPlus", "DevCardRush", "CityEngine", "RoadBuilder", "PortMaster", "BoardAdaptive"]


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_43k(path: str | None) -> dict | None:
    if not path or not Path(path).exists():
        return None
    z = np.load(path)
    return {k: z[k] for k in z.files}


def batches(data: dict, batch: int, rng: np.random.Generator):
    n = len(data["action"])
    order = rng.permutation(n)
    for i in range(0, n - batch + 1, batch):
        yield order[i : i + batch]


def loss_fn(net, b: dict, actions, winner_rel, weight):
    logits, value_logits, critic = net(b["tiles"], b["verts"], b["edges"], b["glob"], b["priv"])
    logits = masked_logits(logits, b["mask"])
    ce_loss = F.cross_entropy(logits, actions, reduction="none")
    pol = (ce_loss * weight).sum() / weight.sum()
    has = winner_rel >= 0
    if has.any():
        val = F.cross_entropy(value_logits[has], winner_rel[has])
        crit = F.mse_loss(critic[has], (winner_rel[has] == 0).float())
    else:
        val = crit = torch.zeros((), device=logits.device)
    acc = (logits.argmax(-1) == actions).float().mean()
    return pol + 0.5 * val + 0.5 * crit, {"policy": pol.item(), "value": val.item(), "critic": crit.item(), "acc": acc.item()}


def to_dev(data: dict, idx, dev):
    keys = ["tiles", "verts", "edges", "glob", "priv", "mask"]
    b = {k: torch.as_tensor(data[k][idx], device=dev) for k in keys}
    a = torch.as_tensor(data["action"][idx], device=dev, dtype=torch.long)
    w = torch.as_tensor(data["winner_rel"][idx], device=dev, dtype=torch.long)
    return b, a, w


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=60)
    ap.add_argument("--games-per-chunk", type=int, default=500)
    ap.add_argument("--epochs-per-chunk", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tuned-dir", default="params/tuned")
    ap.add_argument("--data43k", default="data/43k_samples.npz")
    ap.add_argument("--mix43k", type=float, default=0.25, help="share of each batch from 43k samples")
    ap.add_argument("--no-43k", action="store_true")
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--out", default="runs/imitation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    dev = device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(out / "tb")
    net = CatanNet(args.hidden, args.layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps_est = args.chunks * args.epochs_per_chunk * (args.games_per_chunk * 210 // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(10, total_steps_est), pct_start=0.05)
    syms = Symmetries(dev)
    d43 = None if args.no_43k else load_43k(args.data43k)
    print(f"device {dev}; params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M; 43k samples: {0 if d43 is None else len(d43['action'])}")

    step = 0
    t0 = time.time()
    for chunk in range(args.chunks):
        rows = rng.integers(0, len(TEACHERS), (256, 4))
        data = ce.generate_bot_games(args.games_per_chunk, TEACHERS, args.seed * 100_003 + chunk, rows, args.tuned_dir)
        for _ in range(args.epochs_per_chunk):
            for idx in batches(data, args.batch, rng):
                if step >= total_steps_est:
                    break
                b, a, w = to_dev(data, idx, dev)
                if d43 is not None and args.mix43k > 0:
                    k = int(args.batch * args.mix43k)
                    j = rng.integers(0, len(d43["action"]), k)
                    b2, a2, w2 = to_dev(d43, j, dev)
                    b = {key: torch.cat([b[key][: args.batch - k], b2[key]]) for key in b}
                    a = torch.cat([a[: args.batch - k], a2])
                    w = torch.cat([w[: args.batch - k], w2])
                b, a = syms.apply(int(rng.integers(0, syms.n)), b, a)
                weight = 0.5 + 0.5 * (w == 0).float()
                net.train()
                loss, info = loss_fn(net, b, a, w, weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                if step % 50 == 0:
                    for k_, v_ in info.items():
                        tb.add_scalar(f"imitation/{k_}", v_, step)
        print(f"chunk {chunk + 1}/{args.chunks} step {step} acc {info['acc']:.3f} policy {info['policy']:.3f} value {info['value']:.3f} critic {info['critic']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if (chunk + 1) % 20 == 0:
            gnn.save(net, out / "model.pt", {"stage": "imitation", "step": step})

    gnn.save(net, out / "model.pt", {"stage": "imitation", "step": step})
    pol = NetPolicy(net, dev, greedy=True)
    report = {"steps": step, "train_seconds": time.time() - t0, "used_43k": d43 is not None}
    r_easy = vs_bots(pol, ["Easy"], args.eval_games, seed=7, tuned_dir=args.tuned_dir)
    report["vs_easy"] = r_easy.fmt(0)
    report["vs_easy_rate"] = r_easy.win_rate(0)
    report["gate_pass"] = r_easy.wilson(0)[0] > 0.25
    r_field = vs_bots(pol, TEACHERS, args.eval_games, seed=8, tuned_dir=args.tuned_dir)
    report["vs_teachers"] = r_field.fmt(0)
    report["vs_teachers_rate"] = r_field.win_rate(0)
    print(json.dumps(report, indent=2))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    tb.close()


if __name__ == "__main__":
    main()
