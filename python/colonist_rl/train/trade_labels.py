"""Trade accept/reject imitation labels from value-head rollouts on cloned engine states.

When `--trade-value-labels` is on, imitation uses `respond_json` from `generate_bot_games`
(engine state at TradeRespond). For each such sample, accept-completed versus reject is scored
with the value head. If the win-probability gap exceeds a threshold, the imitation target follows
the value head instead of the teacher. This reduces always-reject bias from heuristic bots.
"""

from __future__ import annotations

import numpy as np

from colonist_rl import catan_engine as ce
from colonist_rl.eval.trade import simulate_accept_completed, simulate_reject

C = ce.constants()

DEFAULT_DELTA = 0.02


def mask_has_accept_reject(mask: np.ndarray) -> bool:
    return bool(mask[C["A_TRADE_ACCEPT"]]) and bool(mask[C["A_TRADE_REJECT"]])


def is_trade_respond_action(action: int) -> bool:
    return action in (C["A_TRADE_ACCEPT"], C["A_TRADE_REJECT"])


def seat_win_prob(net, device, game: ce.Game, seat: int) -> float:
    o = game.observe(seat)
    import torch

    t = {k: torch.as_tensor(o[k], device=device) for k in ("tiles", "verts", "edges", "glob")}
    with torch.no_grad():
        _, vlog, _ = net(t["tiles"], t["verts"], t["edges"], t["glob"])
        rel = torch.softmax(vlog, -1)[0].cpu().numpy()
    return float(rel[0])


def trade_value_preferred_action(
    game: ce.Game,
    seat: int,
    net,
    device,
    *,
    delta_threshold: float = DEFAULT_DELTA,
) -> int | None:
    """Return accept or reject when value gap exceeds threshold; else None (keep teacher)."""
    if game.phase() != "TradeRespond" or game.acting_seat() != seat:
        return None
    acc = simulate_accept_completed(game, seat)
    rej = simulate_reject(game)
    if acc is None or rej is None:
        return None
    p_acc = seat_win_prob(net, device, acc, seat)
    p_rej = seat_win_prob(net, device, rej, seat)
    gap = p_acc - p_rej
    if abs(gap) <= delta_threshold:
        return None
    return C["A_TRADE_ACCEPT"] if gap > 0 else C["A_TRADE_REJECT"]


def relabel_trade_actions_in_chunk(
    data: dict,
    net,
    device,
    chunk_seed: int | None = None,
    seating_rows: np.ndarray | None = None,
    *,
    delta_threshold: float = DEFAULT_DELTA,
) -> dict[str, int]:
    """Soft-relabel TradeRespond actions using stored `respond_json` engine states.

    `chunk_seed` and `seating_rows` are kept for call-site compatibility; labels use the
    JSON snapshots from Rust, not a fragile full-game replay of sparse imitation actions.
    """
    _ = (chunk_seed, seating_rows)
    if net is None:
        return {"games": 0, "candidates": 0, "relabeled": 0}

    n = len(data["action"])
    respond = data.get("respond_json")
    if respond is None:
        return {"games": int(len(np.unique(data["game"]))) if n else 0, "candidates": 0, "relabeled": 0}

    candidates = relabeled = 0
    games = set()
    for i in range(n):
        games.add(int(data["game"][i]))
        js = respond[i]
        if not js:
            continue
        mask = data["mask"][i]
        if not mask_has_accept_reject(mask):
            continue
        candidates += 1
        seat = int(data["seat"][i])
        action = int(data["action"][i])
        try:
            g = ce.Game.from_json(js if isinstance(js, str) else str(js))
        except Exception:
            continue
        preferred = trade_value_preferred_action(g, seat, net, device, delta_threshold=delta_threshold)
        if preferred is not None and preferred != action:
            data["action"][i] = preferred
            relabeled += 1

    return {"games": len(games), "candidates": candidates, "relabeled": relabeled}


def shared_eval_seeds(seed0: int, boards: int) -> list[int]:
    """Seeds for model and baseline eval so both see the same boards."""
    return [int(seed0) + b for b in range(int(boards))]
