"""Stage A: imitation warm start from archetype-bot games and optional human 43k samples.

Bot games are generated online in Rust, so no dataset is stored. Every sample is augmented with a
random board symmetry. Moves by the eventual winner get a higher weight.

Human samples come from `python -m colonist_rl.data.colonist43k convert` (default
`data/colonist_43k/samples.npz`). Mix them with `--mix43k` / `--human-only`, or skip with
`--no-43k`.

With `--trade-value-labels` (default on), TradeRespond accept/reject targets are soft-relabeled
from value-head rollouts on cloned states so the policy learns which trades help win rate, not
only heuristic reject bias. Use `--no-trade-value-labels` to copy teachers only. When human
samples store `respond_json`, the same relabel runs on that subset once at load time.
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
from colonist_rl.train.trade_labels import relabel_trade_actions_in_chunk

TEACHERS = ["Balanced", "OwsPlus", "DevCardRush", "CityEngine", "RoadBuilder", "PortMaster", "BoardAdaptive"]


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _resolve_43k_path(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if p.is_dir():
        cand = p / "samples.npz"
        return cand if cand.exists() else None
    return p if p.exists() else None


def load_43k(path: str | None) -> dict | None:
    resolved = _resolve_43k_path(path)
    if resolved is None:
        return None
    z = np.load(resolved, allow_pickle=True)
    data = {k: z[k] for k in z.files}
    # Older exports may omit seat / respond_json; training only needs the core tensors.
    for req in ("tiles", "verts", "edges", "glob", "priv", "mask", "action", "winner_rel"):
        if req not in data:
            raise SystemExit(f"43k file {resolved} is missing key {req}")
    return data


def relabel_human_trade_samples(data: dict, net, dev, delta: float) -> dict[str, int]:
    """Apply PR #6 trade-value soft labels to human TradeRespond rows that carry respond_json."""
    if "respond_json" not in data:
        return {"candidates": 0, "relabeled": 0}
    # trade_labels expects chunk-shaped fields; build a shallow view.
    n = len(data["action"])
    fake = {
        "action": data["action"],
        "mask": data["mask"],
        "seat": data["seat"] if "seat" in data else np.zeros(n, dtype=np.int8),
        "game": np.zeros(n, dtype=np.int32),
        "respond_json": data["respond_json"],
    }
    return relabel_trade_actions_in_chunk(fake, net, dev, delta_threshold=delta)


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
    ap.add_argument(
        "--data43k",
        default="data/colonist_43k/samples.npz",
        help="path to samples.npz or a directory that contains it (from colonist43k convert)",
    )
    ap.add_argument("--mix43k", type=float, default=0.25, help="share of each batch from human 43k samples")
    ap.add_argument("--no-43k", action="store_true", help="ignore human samples even if --data43k exists")
    ap.add_argument(
        "--human-only",
        action="store_true",
        help="train only on human 43k samples (no bot-game generation); requires a loaded dataset",
    )
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--out", default="runs/imitation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--init",
        default=None,
        help="optional warm-start checkpoint (also tries models/hard.pt when present)",
    )
    ap.add_argument(
        "--trade-value-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="soft-relabel TradeRespond accept/reject from value-head rollouts (default on)",
    )
    ap.add_argument(
        "--trade-label-delta",
        type=float,
        default=0.02,
        help="min |winprob accept - reject| to override the teacher trade action",
    )
    args = ap.parse_args(argv)

    dev = device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = SummaryWriter(out / "tb")
    init_candidates = [p for p in (args.init, "models/hard.pt") if p]
    init_path = next((p for p in init_candidates if Path(p).exists()), None)
    if init_path:
        net = gnn.load(init_path, dev)
        print(f"warm-start from {init_path}")
    else:
        net = CatanNet(args.hidden, args.layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps_est = args.chunks * args.epochs_per_chunk * (args.games_per_chunk * 210 // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(10, total_steps_est), pct_start=0.05)
    syms = Symmetries(dev)
    d43 = None if args.no_43k else load_43k(args.data43k)
    if args.human_only and d43 is None:
        raise SystemExit("--human-only needs a readable --data43k samples file")
    if d43 is not None and args.trade_value_labels:
        hum = relabel_human_trade_samples(d43, net, dev, args.trade_label_delta)
        print(f"human trade labels: {hum}", flush=True)
    print(
        f"device {dev}; params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M; "
        f"43k samples: {0 if d43 is None else len(d43['action'])}; "
        f"human_only={args.human_only}; mix43k={0.0 if d43 is None else args.mix43k}"
    )

    step = 0
    t0 = time.time()
    info = {"acc": 0.0, "policy": 0.0, "value": 0.0, "critic": 0.0}
    for chunk in range(args.chunks):
        rows = rng.integers(0, len(TEACHERS), (256, 4))
        chunk_seed = args.seed * 100_003 + chunk
        if args.human_only:
            data = d43
        else:
            data = ce.generate_bot_games(args.games_per_chunk, TEACHERS, chunk_seed, rows, args.tuned_dir)
            if args.trade_value_labels:
                trade_st = relabel_trade_actions_in_chunk(
                    data,
                    net,
                    dev,
                    chunk_seed,
                    rows,
                    delta_threshold=args.trade_label_delta,
                )
                if chunk == 0 or (chunk + 1) % 10 == 0:
                    print(f"trade labels chunk {chunk + 1}: {trade_st}", flush=True)
        for _ in range(args.epochs_per_chunk):
            for idx in batches(data, args.batch, rng):
                if step >= total_steps_est:
                    break
                b, a, w = to_dev(data, idx, dev)
                if (not args.human_only) and d43 is not None and args.mix43k > 0:
                    k = int(args.batch * args.mix43k)
                    if k > 0:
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
    report = {
        "steps": step,
        "train_seconds": time.time() - t0,
        "used_43k": d43 is not None,
        "human_only": args.human_only,
        "mix43k": 0.0 if d43 is None else args.mix43k,
        "n_43k": 0 if d43 is None else int(len(d43["action"])),
    }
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
