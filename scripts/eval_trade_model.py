"""Compare a trade-aware checkpoint on win rate and trade activity vs Medium bots.

Model and baseline use the same board seeds by default. Optional head-to-head pits the
checkpoint against a baseline net on shared boards.

  python scripts/eval_trade_model.py --model runs/ppo_trade_val/best.pt --boards 48
  python scripts/eval_trade_model.py --model runs/ppo/best.pt --baseline models/hard.pt --head-to-head
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from colonist_rl import catan_engine as ce
from colonist_rl.eval.search import BotController, NetController
from colonist_rl.models import gnn
from colonist_rl.train.trade_labels import shared_eval_seeds

C = ce.constants()


def play(controllers, seed: int, model_seat: int, max_steps: int = 6000) -> dict:
    g = ce.Game(seed, False, True)
    steps = 0
    stats = {
        "model_domestic_opens": 0,
        "model_accepts": 0,
        "model_rejects": 0,
        "model_confirms": 0,
        "all_domestic": 0,
        "all_accepts": 0,
        "all_rejects": 0,
        "all_confirms": 0,
    }
    while not g.is_over() and steps < max_steps:
        seat = g.acting_seat()
        st = json.loads(g.state_json())
        dom = st.get("domestic")
        proposer = int(dom["proposer"]) if dom and dom.get("proposer") is not None else None
        a = controllers[seat].act(g)
        if a == C["A_DOMESTIC"] and seat == model_seat:
            stats["model_domestic_opens"] += 1
        if a == C["A_TRADE_ACCEPT"] and seat == model_seat:
            stats["model_accepts"] += 1
        if a == C["A_TRADE_REJECT"] and seat == model_seat:
            stats["model_rejects"] += 1
        if C["A_TRADE_CONFIRM"] <= a < C["A_TRADE_GIVE_INC"]:
            rel = a - C["A_TRADE_CONFIRM"] + 1
            partner = (seat + rel) % 4
            if seat == model_seat or partner == model_seat or proposer == model_seat:
                stats["model_confirms"] += 1
        if a == C["A_DOMESTIC"]:
            stats["all_domestic"] += 1
        elif a == C["A_TRADE_ACCEPT"]:
            stats["all_accepts"] += 1
        elif a == C["A_TRADE_REJECT"]:
            stats["all_rejects"] += 1
        elif C["A_TRADE_CONFIRM"] <= a < C["A_TRADE_GIVE_INC"]:
            stats["all_confirms"] += 1
        g.step(a)
        steps += 1
    return {"winner": g.winner(), "steps": steps, **stats}


def eval_net_vs_medium(
    path: str,
    boards: int,
    tuned_dir: str,
    seeds: list[int],
) -> dict:
    net = gnn.load(path, "cpu").eval()
    hard = NetController(net, "cpu", greedy=True)
    medium = BotController("Balanced", tuned_dir, 0)
    wins = 0
    totals = {k: 0 for k in ("model_domestic_opens", "model_accepts", "model_rejects", "model_confirms")}
    for b, seed in enumerate(seeds):
        model_seat = b % 4
        ctrls = [medium, medium, medium, medium]
        ctrls[model_seat] = hard
        r = play(ctrls, seed, model_seat)
        if r["winner"] == model_seat:
            wins += 1
        for k in totals:
            totals[k] += r[k]
    n = len(seeds)
    return {
        "model": path,
        "boards": n,
        "seed0": seeds[0] if seeds else None,
        "hard_vs_3_medium_wins": wins,
        "hard_vs_3_medium_win_rate": wins / max(1, n),
        "model_seat_trade_totals": totals,
        "model_seat_trade_per_game": {k: v / max(1, n) for k, v in totals.items()},
    }


def eval_head_to_head(
    model_path: str,
    baseline_path: str,
    tuned_dir: str,
    seeds: list[int],
) -> dict:
    model_net = gnn.load(model_path, "cpu").eval()
    base_net = gnn.load(baseline_path, "cpu").eval()
    model_ctrl = NetController(model_net, "cpu", greedy=True)
    base_ctrl = NetController(base_net, "cpu", greedy=True)
    medium = BotController("Balanced", tuned_dir, 0)
    model_wins = baseline_wins = 0
    wins_other = 0
    model_totals = {k: 0 for k in ("model_domestic_opens", "model_accepts", "model_rejects", "model_confirms")}
    seat_wins = {0: 0, 1: 0, 2: 0, 3: 0}
    for b, seed in enumerate(seeds):
        model_seat = b % 4
        baseline_seat = (model_seat + 1) % 4
        ctrls = [medium, medium, medium, medium]
        ctrls[model_seat] = model_ctrl
        ctrls[baseline_seat] = base_ctrl
        r = play(ctrls, seed, model_seat)
        w = r["winner"]
        if w is not None:
            seat_wins[w] += 1
            if w == model_seat:
                model_wins += 1
            elif w == baseline_seat:
                baseline_wins += 1
            else:
                wins_other += 1
        for k in model_totals:
            model_totals[k] += r[k]
    n = len(seeds)
    return {
        "model": model_path,
        "baseline": baseline_path,
        "boards": n,
        "seed0": seeds[0] if seeds else None,
        "model_wins": model_wins,
        "baseline_wins": baseline_wins,
        "medium_bot_wins": wins_other,
        "model_win_rate": model_wins / max(1, n),
        "baseline_win_rate": baseline_wins / max(1, n),
        "wins_by_seat": seat_wins,
        "model_seat_trade_totals": model_totals,
        "model_seat_trade_per_game": {k: v / max(1, n) for k, v in model_totals.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--boards", type=int, default=48)
    ap.add_argument("--seed", type=int, default=10_000, help="first board seed; model and baseline share the same seeds")
    ap.add_argument("--tuned-dir", default="params/tuned")
    ap.add_argument(
        "--head-to-head",
        action="store_true",
        help="model vs baseline net on shared seeds; two seats use nets, others use Medium bots",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    seeds = shared_eval_seeds(args.seed, args.boards)
    report = eval_net_vs_medium(args.model, args.boards, args.tuned_dir, seeds)
    report["note"] = "Measured on this run only. Not a published strength claim."
    if args.baseline and Path(args.baseline).exists():
        report["baseline"] = eval_net_vs_medium(args.baseline, args.boards, args.tuned_dir, seeds)
    if args.head_to_head:
        if not args.baseline or not Path(args.baseline).exists():
            raise SystemExit("--head-to-head requires --baseline with an existing checkpoint")
        report["head_to_head"] = eval_head_to_head(args.model, args.baseline, args.tuned_dir, seeds)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()