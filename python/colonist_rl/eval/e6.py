"""E6: classify games of the trained agent by opening mix and play style.

The agent plays 1 seat against 3 Medium bots. Duplicate boards rotate the agent through all 4 seats.
The report shows which openings and which play styles the agent uses, and the win rate of each.

    python -m colonist_rl.eval.e6 --model models/hard.pt --boards 500
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from colonist_rl import catan_engine as ce
from colonist_rl.eval.search import BotController, NetController
from colonist_rl.models import gnn

TOPO = ce.topology_arrays()
RES = ["wood", "brick", "sheep", "wheat", "ore"]
PIPS = {2: 1, 12: 1, 3: 2, 11: 2, 4: 3, 10: 3, 5: 4, 9: 4, 6: 5, 8: 5}


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def vertex_pips(tile_res, tile_num, v: int) -> list[int]:
    out = [0, 0, 0, 0, 0]
    for t, verts in enumerate(TOPO["tile_vertices"]):
        if v in verts and tile_res[t] < 5:
            out[int(tile_res[t])] += PIPS.get(int(tile_num[t]), 0)
    return out


def start_pips(state: dict, seat: int) -> list[int]:
    pips = [0, 0, 0, 0, 0]
    for v, owner in enumerate(state["buildings"]):
        if owner == seat + 1 or owner == seat + 5:
            for r, n in enumerate(vertex_pips(state["tile_res"], state["tile_num"], v)):
                pips[r] += n
    return pips


def opening_bucket(pips: list[int]) -> str:
    total = sum(pips) or 1
    og, wb = pips[3] + pips[4], pips[0] + pips[1]
    if og * 2 >= total:
        return "ore+wheat heavy"
    if wb * 2 >= total:
        return "wood+brick heavy"
    return "neither"


def style_of(state: dict, seat: int) -> str:
    cities = sum(1 for b in state["buildings"] if b == seat + 5)
    settles = sum(1 for b in state["buildings"] if b == seat + 1)
    knights = int(state["knights"][seat])
    road = int(state["road_len"][seat])
    if knights >= 3 or state["largest_army"] == seat:
        return "army"
    if road >= 5 or state["longest_road"] == seat:
        return "longest road"
    if cities >= 3:
        return "cities"
    if settles >= 3:
        return "expansion"
    return "mixed"


def play_one(net, device, seed: int, rot: int, medium: str, tuned: str) -> dict:
    # Seat s is played by controller (s + rot) % 4, so the agent (controller 0) sits in seat (-rot) % 4.
    agent_seat = (-rot) % 4
    g = ce.Game(seed, False, False)
    agent = NetController(net, device, greedy=True, seed=seed + rot)
    bots = [None if s == agent_seat else BotController(medium, tuned, seed + s) for s in range(4)]
    setup_done = False
    pips = [0, 0, 0, 0, 0]
    steps = 0
    while not g.is_over() and steps < 6000:
        if not setup_done and g.phase() not in ("SetupSettlement", "SetupRoad"):
            st = json.loads(g.state_json())
            pips = start_pips(st, agent_seat)
            setup_done = True
        s = g.acting_seat()
        a = agent.act(g) if s == agent_seat else bots[s].act(g)
        g.step(int(a))
        steps += 1
    st = json.loads(g.state_json())
    if not setup_done:
        pips = start_pips(st, agent_seat)
    winner = g.winner()
    return {
        "won": winner == agent_seat,
        "winner": winner,
        "agent_seat": agent_seat,
        "pips": pips,
        "opening": opening_bucket(pips),
        "missing": [RES[r] for r in range(5) if pips[r] == 0],
        "style": style_of(st, agent_seat),
        "cities": sum(1 for b in st["buildings"] if b == agent_seat + 5),
        "settles": sum(1 for b in st["buildings"] if b == agent_seat + 1),
        "knights": int(st["knights"][agent_seat]),
        "road_len": int(st["road_len"][agent_seat]),
        "vp": int(st["vp"][agent_seat]),
        "turns": int(st["turn"]),
        "longest_road": st["longest_road"] == agent_seat,
        "largest_army": st["largest_army"] == agent_seat,
    }


def summarize(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r[key])].append(r)
    out = {}
    for name, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = len(items)
        w = sum(1 for x in items if x["won"])
        lo, hi = wilson(w, n)
        out[name] = {
            "games": n,
            "share": n / max(1, len(rows)),
            "wins": w,
            "win_rate": w / n,
            "ci95": [lo, hi],
        }
    return out


def missing_table(rows: list[dict]) -> dict:
    out = {}
    for res in RES:
        items = [r for r in rows if res in r["missing"]]
        n = len(items)
        w = sum(1 for x in items if x["won"])
        lo, hi = wilson(w, n) if n else (0.0, 0.0)
        out[res] = {"games": n, "share": n / max(1, len(rows)), "wins": w, "win_rate": (w / n) if n else None, "ci95": [lo, hi]}
    return out


def write_report(report: dict, md_path: Path) -> None:
    def fmt(row):
        if not row["games"]:
            return "n=0"
        lo, hi = row["ci95"]
        return f"{100 * row['win_rate']:.1f}% (95% CI {100 * lo:.1f} to {100 * hi:.1f}, n={row['games']})"

    lines = [
        "# E6: Trained agent openings and play style",
        "",
        "The Hard agent plays 1 seat against 3 Medium bots. Duplicate boards rotate the agent through all 4 seats.",
        "Win rates are for the agent seat. 25% is the break-even rate in a 4-player game.",
        "",
        f"Model: `{report['model']}`. Games: {report['games']}. Agent win rate: {fmt(report['overall'])}.",
        "",
        "## Openings",
        "",
        "| Opening | Share of games | Agent win rate |",
        "|---|---|---|",
    ]
    for name, row in report["openings"].items():
        lines.append(f"| {name} | {100 * row['share']:.1f}% | {fmt(row)} |")
    lines += ["", "## Missing starting resource", "", "| Missing | Share of games | Agent win rate |", "|---|---|---|"]
    for name, row in report["missing"].items():
        wr = "n=0" if not row["games"] else fmt(row)
        lines.append(f"| no {name} | {100 * row['share']:.1f}% | {wr} |")
    lines += ["", "## Play style at the end of the game", "", "| Style | Share of games | Agent win rate |", "|---|---|---|"]
    for name, row in report["styles"].items():
        lines.append(f"| {name} | {100 * row['share']:.1f}% | {fmt(row)} |")
    lines += [
        "",
        "Style rules, in this order: army if the agent has 3 or more knights or Largest Army; longest road if the road is 5 or more or the agent holds Longest Road; cities if the agent has 3 or more cities; expansion if the agent has 3 or more settlements; otherwise mixed.",
        "",
        f"Mean cities {report['mean_cities']:.2f}, mean settlements {report['mean_settles']:.2f}, mean knights {report['mean_knights']:.2f}, mean road length {report['mean_road']:.2f}.",
        f"The agent held Longest Road in {100 * report['lr_share']:.1f}% of games and Largest Army in {100 * report['la_share']:.1f}% of games.",
        "",
    ]
    md_path.write_text("\n".join(lines))


def run(model: str, boards: int, seed: int, medium: str, tuned: str, out_json: str, out_md: str) -> dict:
    device = torch.device("cpu")
    net = gnn.load(model, device).eval()
    rows = []
    t0 = time.time()
    for b in range(boards):
        for rot in range(4):
            rows.append(play_one(net, device, seed * 100_000 + b, rot, medium, tuned))
        if (b + 1) % 50 == 0:
            print(f"boards {b + 1}/{boards}", flush=True)
    wins = sum(1 for r in rows if r["won"])
    lo, hi = wilson(wins, len(rows))
    report = {
        "model": model,
        "games": len(rows),
        "seconds": time.time() - t0,
        "overall": {"games": len(rows), "wins": wins, "win_rate": wins / len(rows), "ci95": [lo, hi], "share": 1.0},
        "openings": summarize(rows, "opening"),
        "missing": missing_table(rows),
        "styles": summarize(rows, "style"),
        "mean_cities": float(np.mean([r["cities"] for r in rows])),
        "mean_settles": float(np.mean([r["settles"] for r in rows])),
        "mean_knights": float(np.mean([r["knights"] for r in rows])),
        "mean_road": float(np.mean([r["road_len"] for r in rows])),
        "lr_share": float(np.mean([r["longest_road"] for r in rows])),
        "la_share": float(np.mean([r["largest_army"] for r in rows])),
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2))
    write_report(report, Path(out_md))
    print(json.dumps({k: report[k] for k in ("games", "overall", "openings", "styles", "seconds")}, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/hard.pt")
    ap.add_argument("--boards", type=int, default=500)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--medium", default="Balanced")
    ap.add_argument("--tuned-dir", default="params/tuned")
    ap.add_argument("--out", default="reports/e6_results.json")
    ap.add_argument("--report", default="reports/e6_report.md")
    args = ap.parse_args(argv)
    run(args.model, args.boards, args.seed, args.medium, args.tuned_dir, args.out, args.report)


if __name__ == "__main__":
    main()
