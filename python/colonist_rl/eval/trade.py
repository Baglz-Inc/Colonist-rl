"""Trade-aware decisions and advice using the value head (and optional policy prior).

Domestic trade actions sit in the expanded policy head. Accept / reject advice also reports
value-head win-probability deltas so the UI can show numbers, not only an action label.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from colonist_rl import catan_engine as ce

C = ce.constants()
RES = ["wood", "brick", "sheep", "wheat", "ore"]


def _win_abs(net, device, game: ce.Game, seat: int) -> np.ndarray:
    o = game.observe(seat)
    t = {k: torch.as_tensor(o[k], device=device) for k in ("tiles", "verts", "edges", "glob")}
    with torch.no_grad():
        _, vlog, _ = net(t["tiles"], t["verts"], t["edges"], t["glob"])
        rel = torch.softmax(vlog, -1)[0].cpu().numpy()
    out = np.zeros(4, dtype=np.float64)
    for k in range(4):
        out[(seat + k) % 4] = rel[k]
    return out


def _force_remaining_rejects(g: ce.Game) -> None:
    """Drive pending responders to reject so a confirm phase can start."""
    for _ in range(8):
        if g.phase() != "TradeRespond":
            return
        legal = g.legal_actions()
        if C["A_TRADE_REJECT"] in legal:
            g.step(C["A_TRADE_REJECT"])
        else:
            return


def _confirm_with(g: ce.Game, partner: int) -> bool:
    if g.phase() != "TradeConfirm":
        return False
    proposer = json.loads(g.state_json()).get("domestic", {}).get("proposer")
    if proposer is None:
        return False
    rel = (partner - int(proposer)) % 4
    if rel < 1 or rel > 3:
        return False
    a = C["A_TRADE_CONFIRM"] + (rel - 1)
    if a in g.legal_actions():
        g.step(a)
        return True
    return False


def simulate_accept_completed(game: ce.Game, seat: int) -> ce.Game | None:
    """Clone: seat accepts, others reject, proposer confirms with `seat` if possible."""
    if C["A_TRADE_ACCEPT"] not in game.legal_actions():
        return None
    g = game.clone_game()
    g.step(C["A_TRADE_ACCEPT"])
    _force_remaining_rejects(g)
    if g.phase() == "TradeConfirm":
        _confirm_with(g, seat)
    return g


def simulate_reject(game: ce.Game) -> ce.Game | None:
    if C["A_TRADE_REJECT"] not in game.legal_actions():
        return None
    g = game.clone_game()
    g.step(C["A_TRADE_REJECT"])
    _force_remaining_rejects(g)
    return g


def trade_advice(net, device, game: ce.Game, seat: int | None = None) -> dict | None:
    """Value-head advice for an incoming domestic offer (TradeRespond).

    Returns win-probability vectors and deltas for accept-completed vs reject. Numbers come
    only from the value head on cloned engine states.
    """
    seat = game.acting_seat() if seat is None else seat
    if game.phase() != "TradeRespond" or game.acting_seat() != seat:
        return None
    st = json.loads(game.state_json())
    dom = st.get("domestic")
    if not dom:
        return None
    if net is None:
        return {
            "phase": "TradeRespond",
            "seat": seat,
            "proposer": dom["proposer"],
            "offer_give": dom["offer_give"],
            "offer_want": dom["offer_want"],
            "model_loaded": False,
            "estimate": True,
            "note": "No model loaded — accept / reject advice needs the value head.",
        }

    base = _win_abs(net, device, game, seat)
    can_accept = C["A_TRADE_ACCEPT"] in game.legal_actions()
    can_reject = C["A_TRADE_REJECT"] in game.legal_actions()
    can_counter = C["A_DOMESTIC"] in game.legal_actions()
    acc_g = simulate_accept_completed(game, seat) if can_accept else None
    rej_g = simulate_reject(game) if can_reject else None
    proposer = int(dom["proposer"])
    win_accept = _win_abs(net, device, acc_g, seat).tolist() if acc_g is not None else None
    win_reject = _win_abs(net, device, rej_g, seat).tolist() if rej_g is not None else None
    delta_me = None
    delta_prop = None
    recommend = "reject"
    if win_accept is not None and win_reject is not None:
        delta_me = float(win_accept[seat] - win_reject[seat])
        delta_prop = float(win_accept[proposer] - win_reject[proposer])
        if delta_me > 0.005:
            recommend = "accept"
        elif delta_me < -0.02 and can_counter:
            # Large loss if accepted: prefer shut-down or a counter over a weak accept.
            recommend = "counter"
        elif delta_me < -0.005:
            recommend = "reject"
        else:
            recommend = "indifferent"
    elif not can_accept and can_reject:
        recommend = "counter" if can_counter else "reject"
    elif can_accept and not can_reject:
        recommend = "accept"
    return {
        "phase": "TradeRespond",
        "seat": seat,
        "proposer": proposer,
        "offer_give": dom["offer_give"],
        "offer_want": dom["offer_want"],
        "model_loaded": True,
        "estimate": True,
        "method": "Value-head win probabilities on cloned engine states: accept then confirm with you, versus reject (other responders reject).",
        "win_now": base.tolist(),
        "win_if_accept": win_accept,
        "win_if_reject": win_reject,
        "delta_me_accept_vs_reject": delta_me,
        "delta_proposer_accept_vs_reject": delta_prop,
        "recommend": recommend,
        "legal": {
            "accept": can_accept,
            "reject": can_reject,
            "counter": can_counter,
        },
    }


def bag_label(bag: list[int]) -> str:
    parts = [f"{n} {RES[i]}" for i, n in enumerate(bag) if n]
    return "/".join(parts) if parts else "nothing"
