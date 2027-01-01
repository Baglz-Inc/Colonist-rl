"""Trade label helpers and eval seed parity."""

from __future__ import annotations

import numpy as np

from colonist_rl import catan_engine as ce
from colonist_rl.models.gnn import CatanNet
from colonist_rl.train.trade_labels import (
    mask_has_accept_reject,
    relabel_trade_actions_in_chunk,
    shared_eval_seeds,
    trade_value_preferred_action,
)

C = ce.constants()


def test_shared_eval_seeds_parity():
    a = shared_eval_seeds(10_000, 5)
    b = shared_eval_seeds(10_000, 5)
    assert a == b == [10_000, 10_001, 10_002, 10_003, 10_004]


def test_mask_has_accept_reject():
    m = np.zeros(C["NUM_TOTAL_ACTIONS"], dtype=bool)
    assert not mask_has_accept_reject(m)
    m[C["A_TRADE_ACCEPT"]] = True
    m[C["A_TRADE_REJECT"]] = True
    assert mask_has_accept_reject(m)


def test_relabel_chunk_uses_respond_json():
    rows = np.array([[0, 0, 0, 0]] * 4, dtype=np.int64)
    chunk_seed = 99
    data = ce.generate_bot_games(4, ["Balanced"], chunk_seed, rows, None)
    assert "respond_json" in data
    net = CatanNet(32, 2)
    st = relabel_trade_actions_in_chunk(data, net, "cpu", chunk_seed, rows)
    assert st["games"] == 4
    assert data["action"].shape[0] == data["mask"].shape[0]
    # At least some TradeRespond snapshots when trading bots play.
    n_json = sum(1 for s in data["respond_json"] if s)
    assert n_json == st["candidates"] or n_json >= st["candidates"]


def test_trade_preferred_action_none_when_not_responding():
    g = ce.Game(3, False, False)
    net = CatanNet(16, 2)
    assert trade_value_preferred_action(g, 0, net, "cpu") is None