"""STAC .soclog parser tests (inline fixture only; no downloaded corpus)."""

from colonist_rl.data import stac

FIXTURE = """
2012:05:27:20:12:17:298:+0100:SOCMakeOffer:game=league3|offer=game=league3|from=2|to=false,true,false,false|give=clay=0|ore=1|sheep=0|wheat=0|wood=0|unknown=0|get=clay=1|ore=0|sheep=0|wheat=0|wood=0|unknown=0
2012:05:27:20:12:17:298:+0100:SOCMakeOffer:game=league3|offer=game=league3|from=2|to=false,true,false,false|give=clay=0|ore=1|sheep=0|wheat=0|wood=0|unknown=0|get=clay=1|ore=0|sheep=0|wheat=0|wood=0|unknown=0
2012:05:27:20:17:33:179:+0100:SOCAcceptOffer:game=league3|accepting=1|offering=2
2012:05:27:20:17:33:179:+0100:SOCAcceptOffer:game=league3|accepting=1|offering=2
2012:05:27:20:25:00:000:+0100:SOCMakeOffer:game=league3|offer=game=league3|from=3|to=false,true,false,false|give=clay=0|ore=0|sheep=0|wheat=1|wood=0|unknown=0|get=clay=0|ore=0|sheep=1|wheat=0|wood=0|unknown=0
2012:05:27:20:25:48:575:+0100:SOCRejectOffer:game=league3|playerNumber=1
2012:05:27:20:25:48:575:+0100:SOCRejectOffer:game=league3|playerNumber=1
"""

CLEAR_REJECT_FIXTURE = """
2012:05:27:20:10:00:000:+0100:SOCMakeOffer:game=g1|offer=game=g1|from=0|to=true,true,true,true|give=clay=0|ore=0|sheep=0|wheat=0|wood=1|unknown=0|get=clay=0|ore=0|sheep=1|wheat=0|wood=0|unknown=0
2012:05:27:20:10:05:000:+0100:SOCClearOffer:game=g1|playerNumber=2
2012:05:27:20:10:05:000:+0100:SOCClearOffer:game=g1|playerNumber=2
"""


def test_dedupe_consecutive_offers_and_events():
    game = stac.parse_soclog_text(FIXTURE)
    assert game.game_id == "league3"
    assert len(game.offers) == 2
    assert game.offers[0].from_seat == 2
    assert game.offers[0].give.ore == 1
    assert game.offers[0].get.brick == 1  # clay -> brick
    assert game.offers[0].to_seats == [False, True, False, False]


def test_accept_and_reject_decisions():
    game = stac.parse_soclog_text(FIXTURE)
    kinds = {(d.responder_seat, d.decision) for d in game.decisions}
    assert (1, "accept") in kinds
    assert (1, "reject") in kinds
    assert game.completed_trades == 1


def test_clear_offer_as_reject_for_non_proposer():
    game = stac.parse_soclog_text(CLEAR_REJECT_FIXTURE)
    assert len(game.decisions) == 1
    assert game.decisions[0].responder_seat == 2
    assert game.decisions[0].decision == "reject"


def test_heuristic_fair():
    game = stac.parse_soclog_text(FIXTURE)
    acc = next(d for d in game.decisions if d.decision == "accept")
    assert stac.predict_decision_heuristic(acc, "fair") == "accept"
    unfair = stac.StacTradeDecision(
        game_id="t",
        source_file="t",
        offer_seq=0,
        responder_seat=1,
        decision="reject",
        from_seat=0,
        give=stac.ResourceBag(),
        get=stac.ResourceBag(ore=2),
    )
    assert stac.predict_decision_heuristic(unfair, "fair") == "reject"