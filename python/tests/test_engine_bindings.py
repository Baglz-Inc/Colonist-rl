import json

import numpy as np
import torch

from colonist_rl import catan_engine as ce
from colonist_rl.models.gnn import CatanNet, masked_logits
from colonist_rl.models.symmetry import Symmetries
from colonist_rl.train.ppo import Rollout, gae

C = ce.constants()


def test_vecenv_shapes_and_progress():
    env = ce.VecEnv(32, 1, ["Balanced", "Easy"])
    env.set_seating(np.array([[0, -1, -2, -1]]))
    o = env.reset()
    assert o["tiles"].shape == (32, 19, C["TILE_F"])
    assert o["mask"].shape == (32, C["NUM_TOTAL_ACTIONS"])
    assert (o["ctrl"] == 0).all()
    rng = np.random.default_rng(0)
    ended = 0
    for _ in range(3000):
        m = o["mask"]
        assert m.any(1).all()
        a = np.array([rng.choice(np.flatnonzero(r)) for r in m])
        o = env.step(a)
        ended += len(o["ended_env"])
    assert ended > 0


def test_duplicate_mode_rotates_seats():
    env = ce.VecEnv(1, 3, ["Balanced", "OwsPlus", "Easy"], None, False, True)
    env.set_seating(np.array([[0, -1, -2, -3]]))
    o = env.reset()
    seen = []
    while len(seen) < 4:
        a = np.array([np.flatnonzero(o["mask"][0])[0]])
        o = env.step(a)
        for k in range(len(o["ended_env"])):
            seen.append(tuple(o["ended_seats"][k]))
    assert seen == [(0, -1, -2, -3), (-3, 0, -1, -2), (-2, -3, 0, -1), (-1, -2, -3, 0)]


def test_game_json_roundtrip_and_hidden_hands():
    g = ce.Game(5, False, True)
    while g.phase().startswith("Setup"):
        g.step(g.bot_action("Balanced", 1, None))
    g2 = ce.Game.from_json(g.to_json())
    assert g2.legal_actions() == g.legal_actions()
    st = json.loads(g.state_json())
    assert len(st["hands"]) == 4


def test_model_masks_and_symmetry():
    d = ce.generate_bot_games(3, ["Balanced"], 2, np.array([[0, 0, 0, 0]]))
    net = CatanNet(32, 2)
    b = {k: torch.as_tensor(d[k][:64]) for k in ["tiles", "verts", "edges", "glob", "priv", "mask"]}
    logits, v, c = net(b["tiles"], b["verts"], b["edges"], b["glob"], b["priv"])
    p = torch.softmax(masked_logits(logits, b["mask"]), -1)
    assert torch.all(p[~b["mask"]] < 1e-6)
    S = Symmetries("cpu")
    a = torch.as_tensor(d["action"][:64])
    for k in range(S.n):
        b2, a2 = S.apply(k, b, a)
        assert b2["mask"].gather(1, a2[:, None]).all()


def test_gae_follows_seat_links():
    buf = {
        "reward": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "done": np.array([False, False, True]),
        "next": np.array([2, -1, -1]),
        "closed": np.array([True, False, True]),
        "value": np.array([0.5, 0.3, 0.6], dtype=np.float32),
    }
    adv, ret = gae(buf, 1.0, 1.0)
    assert abs(ret[2] - 1.0) < 1e-6
    assert abs(ret[0] - 1.0) < 1e-6
    assert adv[1] == 0.0
    _ = Rollout


def test_search_leaves():
    g = ce.Game(9, False, False)
    for _ in range(40):
        if g.is_over():
            break
        g.step(g.bot_action("Balanced", 3, None))
    cands = g.legal_actions()[:3]
    leaves = g.search_leaves(cands, 4, 1, "Balanced", 1, None)
    assert len(leaves["candidate"]) == 4 * len(cands)
    assert leaves["tiles"].shape[1:] == (19, C["TILE_F"])
