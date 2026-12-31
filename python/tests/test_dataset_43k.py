import copy
import json

import pytest

from colonist_rl.data import dataset_43k as D
from colonist_rl.data.colonist_format import DEFAULT_CONVENTION, Convention, ReplayError, all_conventions


def roundtrip(doc):
    return json.loads(json.dumps(doc))


def test_synthetic_games_replay():
    for seed in range(12):
        rp, res = D.replay_doc(roundtrip(D.synthetic_game(seed)), DEFAULT_CONVENTION, sample_rate=0.5, seed=seed)
        assert res["events"] > 50
        assert rp.samples, "acting-seat samples expected"
        obs, action, seat = rp.samples[0]
        assert obs["mask"][0][action]


def test_calibration_finds_convention():
    conv = Convention("oddr", (1, 4), (5, 4, 3))
    docs = [roundtrip(D.synthetic_game(s, conv=conv)) for s in range(3)]
    cands = [c for c in all_conventions(["axial", "oddr"])]
    found, top = D.calibrate(docs, cands)
    assert top[0][1] == 3
    for d in docs:
        D.replay_doc(d, found)


def test_wrong_winner_rejected():
    doc = roundtrip(D.synthetic_game(3))
    players = doc["data"]["eventHistory"]["endGameState"]["players"]
    loser = next(k for k, p in players.items() if not p["winningPlayer"])
    for p in players.values():
        p["winningPlayer"] = False
    players[loser]["winningPlayer"] = True
    with pytest.raises(ReplayError) as e:
        D.replay_doc(doc, DEFAULT_CONVENTION)
    assert e.value.kind in ("winner_mismatch", "vp_mismatch")


def test_missing_dice_rejected():
    doc = roundtrip(D.synthetic_game(4))
    ev = doc["data"]["eventHistory"]["events"]
    idx = [i for i, e in enumerate(ev) if "diceState" in e["stateChange"]]
    bad = copy.deepcopy(doc)
    del bad["data"]["eventHistory"]["events"][idx[5]]
    with pytest.raises(ReplayError):
        D.replay_doc(bad, DEFAULT_CONVENTION)


def test_moved_building_rejected():
    doc = roundtrip(D.synthetic_game(5))
    ev = doc["data"]["eventHistory"]["events"]
    corners = doc["data"]["eventHistory"]["initialState"]["mapState"]["tileCornerStates"]
    ids = list(corners)
    for e in ev:
        cs = e["stateChange"].get("mapState", {}).get("tileCornerStates")
        if cs:
            (cid, val), = cs.items()
            e["stateChange"]["mapState"]["tileCornerStates"] = {ids[(ids.index(cid) + 1) % len(ids)]: val}
            break
    with pytest.raises(ReplayError):
        D.replay_doc(doc, DEFAULT_CONVENTION)
