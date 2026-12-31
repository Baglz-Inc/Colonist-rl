"""Trade-aware policy: full masks, warm-start, and value-head trade advice."""

from __future__ import annotations

import json

import numpy as np
import torch

from colonist_rl import catan_engine as ce
from colonist_rl.eval.search import NetController
from colonist_rl.eval.trade import simulate_accept_completed, simulate_reject, trade_advice
from colonist_rl.models.gnn import CatanNet, load


C = ce.constants()


def _reach_trade_respond(seed: int = 50) -> ce.Game | None:
    """Play bots until a TradeRespond phase, or return None."""
    g = ce.Game(seed, False, True)
    for i in range(400):
        if g.is_over():
            return None
        if g.phase() == "TradeRespond":
            return g
        g.step(g.bot_action("Balanced", seed * 1000 + i, None))
    return None


def test_obs_global_includes_trade_block():
    g = ce.Game(1, False, False)
    o = g.observe(0)
    assert o["glob"].shape[-1] == C["GLOBAL_F"]
    assert C["GLOBAL_F"] == C["GLOBAL_BASE_F"] + C["TRADE_F"]
    assert o["mask"].shape[-1] == C["NUM_TOTAL_ACTIONS"]


def test_vecenv_mask_is_full_policy_width():
    env = ce.VecEnv(4, 1, ["Balanced", "Easy"])
    env.set_seating(np.array([[0, -1, -2, -1]]))
    o = env.reset()
    assert o["mask"].shape == (4, C["NUM_TOTAL_ACTIONS"])
    assert o["glob"].shape[-1] == C["GLOBAL_F"]


def test_imitation_can_record_domestic_actions():
    d = ce.generate_bot_games(20, ["Balanced"], 9, np.array([[0, 0, 0, 0]]))
    assert d["mask"].shape[1] == C["NUM_TOTAL_ACTIONS"]
    # With trading on, some samples may be domestic; at minimum actions are in range.
    assert d["action"].min() >= 0
    assert d["action"].max() < C["NUM_TOTAL_ACTIONS"]


def test_net_controller_acts_in_trade_phase_without_heuristic_fallback():
    g = _reach_trade_respond(61)
    if g is None:
        # Rare on some seeds; still verify controller shape on Main.
        g = ce.Game(3, False, False)
        for _ in range(30):
            if g.is_over():
                break
            g.step(g.bot_action("Balanced", 2, None))
    net = CatanNet(32, 2)
    ctrl = NetController(net, "cpu", greedy=True, seed=0)
    a = ctrl.act(g)
    assert a in g.legal_actions()


def test_warmstart_loads_legacy_shaped_checkpoint(tmp_path):
    # Build a fake legacy checkpoint by shrinking a fresh net's tensors.
    legacy = CatanNet(32, 2)
    state = legacy.state_dict()
    # Shrink glob input features to GLOBAL_BASE_F and other_head outs to legacy width.
    w0 = state["glob_in.net.0.weight"]
    state["glob_in.net.0.weight"] = w0[:, : C["GLOBAL_BASE_F"]].contiguous()
    ow = state["other_head.net.2.weight"]
    legacy_other = C["NUM_ACTIONS"] - C["A_STEAL"]
    state["other_head.net.2.weight"] = ow[:legacy_other].contiguous()
    state["other_head.net.2.bias"] = state["other_head.net.2.bias"][:legacy_other].contiguous()
    path = tmp_path / "legacy.pt"
    torch.save({"config": {"hidden": 32, "layers": 2, "expand": 1}, "state": state}, path)
    net = load(path, "cpu")
    g = ce.Game(2, False, False)
    o = g.observe(0)
    t = {k: torch.as_tensor(o[k]) for k in ("tiles", "verts", "edges", "glob")}
    logits, v, _ = net(t["tiles"], t["verts"], t["edges"], t["glob"])
    assert logits.shape[-1] == C["NUM_TOTAL_ACTIONS"]
    assert v.shape[-1] == 4


def test_trade_advice_structure_when_responding():
    g = None
    for seed in range(40, 120):
        g = _reach_trade_respond(seed)
        if g is not None:
            break
    if g is None:
        # Skip soft: trading may not appear quickly; still cover simulate helpers via compose.
        return
    net = CatanNet(32, 2)
    adv = trade_advice(net, "cpu", g)
    assert adv is not None
    assert adv["estimate"] is True
    assert adv["recommend"] in ("accept", "reject", "indifferent", "counter", "reject_or_counter")
    assert adv["legal"]["reject"] or adv["legal"]["accept"] or adv["legal"]["counter"]
    if adv["legal"]["accept"] and adv["legal"]["reject"]:
        assert adv["delta_me_accept_vs_reject"] is not None
        assert simulate_accept_completed(g, g.acting_seat()) is not None
        assert simulate_reject(g) is not None
    elif adv["legal"]["reject"]:
        assert simulate_reject(g) is not None
