"""Compare a trade-aware checkpoint on win rate and trade activity vs Medium bots.

Prints only measured counts from this run.

  python scripts/eval_trade_model.py --model runs/ppo_trade_val/best.pt --boards 48
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from colonist_rl import catan_engine as ce
from colonist_rl.eval.search import BotController, NetController
from colonist_rl.models import gnn

C = ce.constants()


def play(controllers, seed: int, max_steps: int = 6000) -> dict:
    g = ce.Game(seed, False, True)
    steps = 0
    domestic = accepts = rejects = confirms = 0
    while not g.is_over() and steps < max_steps:
        a = controllers[g.acting_seat()].act(g)
        if a == C["A_DOMESTIC"]:
            domestic += 1
        elif a == C["A_TRADE_ACCEPT"]:
            accepts += 1
        elif a == C["A_TRADE_REJECT"]:
            rejects += 1
        elif C["A_TRADE_CONFIRM"] <= a < C["A_TRADE_GIVE_INC"]:
            confirms += 1
        g.step(a)
        steps += 1
    return {
        "winner": g.winner(),
        "domestic_opens": domestic,
        "accepts": accepts,
        "rejects": rejects,
        "confirms": confirms,
        "steps": steps,
    }


def eval_net(path: str, boards: int, tuned_dir: str, seed0: int) -> dict:
    net = gnn.load(path, "cpu").eval()
    hard = NetController(net, "cpu", greedy=True)
    medium = BotController("Balanced", tuned_dir, 0)
    wins = 0
    stats = {"domestic_opens": 0, "accepts": 0, "rejects": 0, "confirms": 0}
    for b in range(boards):
        model_seat = b % 4
        ctrls = [medium, medium, medium, medium]
        ctrls[model_seat] = hard
        r = play(ctrls, seed0 + b)
        if r["winner"] == model_seat:
            wins += 1
        for k in stats:
            stats[k] += r[k]
    return {
        "model": path,
        "boards": boards,
        "hard_vs_3_medium_wins": wins,
        "hard_vs_3_medium_win_rate": wins / boards,
        "trade_totals": stats,
        "trade_per_game": {k: v / boards for k, v in stats.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--boards", type=int, default=48)
    ap.add_argument("--tuned-dir", default="params/tuned")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    report = eval_net(args.model, args.boards, args.tuned_dir, 10_000)
    report["note"] = "Measured on this run only. Not a published strength claim."
    if args.baseline and Path(args.baseline).exists():
        base = eval_net(args.baseline, args.boards, args.tuned_dir, 20_000)
        report["baseline"] = {
            "model": args.baseline,
            "hard_vs_3_medium_wins": base["hard_vs_3_medium_wins"],
            "hard_vs_3_medium_win_rate": base["hard_vs_3_medium_win_rate"],
            "trade_per_game": base["trade_per_game"],
        }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
