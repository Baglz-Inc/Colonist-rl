"""Server helpers: public hands, finished-only replays, and insight rollouts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from colonist_rl import catan_engine as ce
from colonist_rl.server import app as server


def test_public_state_hides_non_viewer_hands():
    g = ce.Game(11, False, True)
    while g.phase().startswith("Setup"):
        g.step(g.bot_action("Balanced", 1, None))
    # One human viewer: only seat 0 hand is visible.
    s = server.public_state(g, [0])
    assert s["players"][0]["hand"] is not None
    assert s["players"][1]["hand"] is None
    assert s["players"][2]["hand"] is None
    assert s["players"][0]["dev_bought_this_turn"] is not None
    assert len(s["players"][0]["ports_owned"]) == 6
    assert s["players"][1]["dev_bought_this_turn"] is None
    assert len(s["players"][1]["ports_owned"]) == 6  # ports are public
    # Two human viewers: both humans visible, bots hidden.
    s2 = server.public_state(g, [0, 2])
    assert s2["players"][0]["hand"] is not None
    assert s2["players"][1]["hand"] is None
    assert s2["players"][2]["hand"] is not None
    # Spectate all.
    s3 = server.public_state(g, None)
    assert all(p["hand"] is not None for p in s3["players"])
    assert all(p["dev_bought_this_turn"] is not None for p in s3["players"])


def test_describe_action_has_no_raw_coords():
    C = ce.constants()
    for a in (C["A_SETTLE"], C["A_CITY"], C["A_ROAD"], C["A_ROBBER"]):
        label = ce.describe_action(a)
        assert "@" not in label
        assert "builds" in label or "upgrades" in label or "moves" in label


def test_insight_rollouts_and_production():
    g = ce.Game(21, False, False)
    for _ in range(60):
        if g.is_over():
            break
        g.step(g.bot_action("Balanced", 2, None))
    raw = json.loads(g.insight_rollouts(0, 8, 5, "Balanced", None))
    assert raw["samples"] == 8
    assert abs(sum(raw["win_rate"]) + raw["no_winner_rate"] - 1.0) < 1e-4
    assert len(raw["exit"]) == 4
    prod = g.expected_production()
    assert len(prod) == 4 and len(prod[0]) == 5
    assert all(x >= 0 for row in prod for x in row)
    prio = g.resource_priority(0, "Balanced", None)
    assert len(prio) == 5


def test_build_insights_returns_estimates(monkeypatch):
    monkeypatch.setattr(server, "INSIGHT_SAMPLES", 8)
    g = ce.Game(33, False, False)
    for _ in range(40):
        if g.is_over():
            break
        g.step(g.bot_action("Balanced", 4, None))
    data = server.build_insights(g, 1, ["Human", "Medium", "Easy", "Easy"], None)
    assert data["estimate"] is True
    assert data["samples"] >= 1
    assert data["focus"] == 1
    assert "win_rate" in data["rollout"]
    assert len(data["production"]) == 4
    assert data["valued_resource"] in server.RES


def test_session_viewers_multi_human():
    class FakeWS:
        pass

    s = server.Session(FakeWS())  # type: ignore[arg-type]
    s.seats = ["Human", "Human", "Medium", "Easy"]
    assert s.viewers() == [0, 1]
    s.seats = ["Human", "Hard", "Medium", "Easy"]
    assert s.viewers() == [0]
    s.seats = ["Easy", "Medium", "Hard", "Easy"]
    assert s.viewers() is None


def test_save_skips_unfinished(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(server, "REPLAYS", tmp_path)
    class FakeWS:
        pass

    s = server.Session(FakeWS())  # type: ignore[arg-type]
    s.seats = ["Human", "Easy", "Easy", "Easy"]
    s.seed = 1
    s.rid = "test-unfinished"
    s.game = ce.Game(1, False, True)
    s.actions = [0]
    s.save(finished=False)
    assert not (tmp_path / "test-unfinished.json").exists()
    # Finished path only when game is over.
    s.save(finished=True)
    assert not (tmp_path / "test-unfinished.json").exists()


def test_win_probs_without_model_are_uniform():
    g = ce.Game(3, False, False)
    o = g.observe(0)
    # Force no-model path by calling Models.win_probs on a fresh Models with net cleared.
    m = server.Models()
    m.net = None
    w = m.win_probs(o, np.array([0]))[0]
    assert np.allclose(w, 0.25)
