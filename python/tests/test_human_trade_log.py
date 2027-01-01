"""Human trade JSONL record formatting."""

from __future__ import annotations

import json

import pytest

from colonist_rl.server.human_trade_log import format_record


def test_format_record_keys():
    row = format_record(
        seed=1,
        seat=0,
        action=42,
        phase="TradeRespond",
        offer_give=[1, 0, 0, 0, 0],
        offer_want=[0, 1, 0, 0, 0],
        replay_id="abc",
        timestamp=1000.0,
    )
    assert row["seed"] == 1
    assert row["seat"] == 0
    assert row["action"] == 42
    assert row["replay_id"] == "abc"
    assert row["timestamp"] == 1000.0
    json.dumps(row)


try:
    from colonist_rl import catan_engine as _ce  # noqa: F401

    _HAS_ENGINE = True
except ImportError:
    _HAS_ENGINE = False


@pytest.mark.skipif(not _HAS_ENGINE, reason="Rust engine extension not built")
def test_trade_actions_include_domestic_and_confirm():
    from colonist_rl import catan_engine as ce
    from colonist_rl.server.human_trade_log import trade_actions_to_log

    c = ce.constants()
    acts = trade_actions_to_log()
    assert c["A_DOMESTIC"] in acts
    assert c["A_TRADE_SUBMIT"] in acts
    assert c["A_TRADE_CONFIRM"] in acts