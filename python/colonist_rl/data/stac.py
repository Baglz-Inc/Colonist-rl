"""Parse STAC / JSettlers ``.soclog`` trade negotiation logs for offer-level benchmarks.

This module reads human trade offers and accept/reject decisions from the STAC situated
corpus. It does **not** replay full games in the Colonist Rust engine: JSettlers rules and
state differ from Colonist, so we only export **offer-level** features (resource bags,
seats, targets, and coarse public inventory hints).

Licence: STAC data are CC BY-NC-SA 4.0 (see ``scripts/download_stac.py`` for citation).

Citation: Asher, N., Hunter, J., Morey, M., Benamara, F. & Afantenos, S. (2016).
Discourse structure and dialogue acts in multiparty dialogue: the STAC corpus. LREC 2016.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

# Engine resource order: wood, brick, sheep, wheat, ore
ENGINE_RES = ("wood", "brick", "sheep", "wheat", "ore")

# JSettlers SOCResourceConstants (elementType 1..5 in SOCPlayerElement)
_J_RES = {1: "clay", 2: "ore", 3: "sheep", 4: "wheat", 5: "wood"}

STAC_TO_ENGINE = {
    "clay": "brick",
    "ore": "ore",
    "sheep": "sheep",
    "wheat": "wheat",
    "wood": "wood",
}

DecisionKind = Literal["accept", "reject"]

_TS_PREFIX_RE = re.compile(
    r"^\d{4}:\d{2}:\d{2}:\d{2}:\d{2}:\d{2}:\d{3}:[+-]\d{4}:"
)


@dataclass
class ResourceBag:
    """Named resource counts (engine names)."""

    wood: int = 0
    brick: int = 0
    sheep: int = 0
    wheat: int = 0
    ore: int = 0

    def total(self) -> int:
        return self.wood + self.brick + self.sheep + self.wheat + self.ore

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return (self.wood, self.brick, self.sheep, self.wheat, self.ore)


def _parse_bags_from_payload(segments: list[str], start_prefix: str) -> ResourceBag:
    """Parse ``give=clay=0|ore=1|...|get=clay=1|...`` style segments."""
    counts: dict[str, dict[str, int]] = {}
    mode: str | None = None
    for seg in segments:
        pieces = seg.split("=")
        if len(pieces) >= 3 and pieces[0] in ("give", "get"):
            mode = pieces[0]
            counts.setdefault(mode, {})
            counts[mode][pieces[1]] = int(pieces[2])
            continue
        if len(pieces) == 2 and mode in ("give", "get"):
            counts[mode][pieces[0]] = int(pieces[1])
    raw_bag = counts.get(start_prefix, {})
    out = ResourceBag()
    for stac_name, n in raw_bag.items():
        if stac_name == "unknown":
            continue
        eng = STAC_TO_ENGINE.get(stac_name)
        if eng is None:
            continue
        cur = getattr(out, eng)
        setattr(out, eng, cur + int(n))
    return out


def _parse_bool_vector(s: str) -> list[bool]:
    return [p.strip().lower() == "true" for p in s.split(",")]


def _payload_keyvals(payload: str) -> tuple[dict[str, str], list[str]]:
    segments = payload.split("|")
    kv: dict[str, str] = {}
    for seg in segments:
        if "=" in seg:
            k, v = seg.split("=", 1)
            kv[k] = v
    return kv, segments


def _event_payload_key(etype: str, payload: str) -> str:
    """Deduplication key: event type plus payload without timestamp."""
    return f"{etype}:{payload}"


def _split_soclog_line(line: str) -> tuple[str | None, str, str] | None:
    """Return (timestamp_prefix, event_type, payload)."""
    ts: str | None = None
    body = line
    m = _TS_PREFIX_RE.match(line)
    if m:
        ts = m.group(0)
        body = line[len(ts) :]
    if body.startswith("GAME-TEXT-MESSAGE:"):
        return ts, "GAME-TEXT-MESSAGE", body[len("GAME-TEXT-MESSAGE:") :]
    if ":" not in body:
        return None
    etype, payload = body.split(":", 1)
    if not etype:
        return None
    return ts, etype, payload


@dataclass
class PlayerSnapshot:
    resources: ResourceBag = field(default_factory=ResourceBag)
    settlements: int | None = None
    cities: int | None = None
    knights: int | None = None

    def public_vp_hint(self) -> int | None:
        if self.settlements is None and self.cities is None:
            return None
        s = self.settlements or 0
        c = self.cities or 0
        return s + 2 * c


@dataclass
class StacOffer:
    game_id: str
    source_file: str
    offer_seq: int
    timestamp: str | None
    from_seat: int
    to_seats: list[bool]
    give: ResourceBag
    get: ResourceBag
    proposer_resources: ResourceBag | None = None
    responder_resources: dict[int, ResourceBag] = field(default_factory=dict)
    public_vp_by_seat: dict[int, int] = field(default_factory=dict)


@dataclass
class StacTradeDecision:
    game_id: str
    source_file: str
    offer_seq: int
    responder_seat: int
    decision: DecisionKind
    from_seat: int
    give: ResourceBag
    get: ResourceBag
    responder_resources: ResourceBag | None = None
    public_vp_responder: int | None = None
    public_vp_proposer: int | None = None


@dataclass
class ParsedSoclogGame:
    source_file: str
    game_id: str | None
    offers: list[StacOffer] = field(default_factory=list)
    decisions: list[StacTradeDecision] = field(default_factory=list)
    completed_trades: int = 0


@dataclass
class CorpusSummary:
    soclog_files: int
    games: int
    unique_offers: int
    decisions: int
    accepts: int
    rejects: int
    completed_trades: int
    per_game_completed: dict[str, int] = field(default_factory=dict)


def _parse_game_text_message(inner: str, nick_to_seat: dict[str, int], snaps: dict[int, PlayerSnapshot]) -> None:
    kv, _ = _payload_keyvals(inner)
    player = kv.get("player")
    if not player or player not in nick_to_seat:
        return
    seat = nick_to_seat[player]
    snap = snaps.setdefault(seat, PlayerSnapshot())
    for stac, eng in STAC_TO_ENGINE.items():
        if stac in kv:
            setattr(snap.resources, eng, int(kv[stac]))
    if "knights" in kv:
        snap.knights = int(kv["knights"])
    if "settlements" in kv:
        lst = kv["settlements"].strip("[]")
        snap.settlements = len([x for x in lst.split(",") if x.strip()]) if lst else 0
    if "cities" in kv:
        lst = kv["cities"].strip("[]")
        snap.cities = len([x for x in lst.split(",") if x.strip()]) if lst else 0


def _apply_player_element(player_num: int, action_type: int, element_type: int, value: int, snaps: dict[int, PlayerSnapshot]) -> None:
    if element_type not in _J_RES:
        return
    stac_name = _J_RES[element_type]
    eng = STAC_TO_ENGINE[stac_name]
    snap = snaps.setdefault(player_num, PlayerSnapshot())
    cur = getattr(snap.resources, eng)
    if action_type == 100:  # SET
        setattr(snap.resources, eng, value)
    elif action_type == 101:  # GAIN
        setattr(snap.resources, eng, cur + value)
    elif action_type == 102:  # LOSE
        setattr(snap.resources, eng, max(0, cur - value))


def _targeted(seats: list[bool], seat: int) -> bool:
    if not seats or len(seats) < 4:
        return True
    if not any(seats):
        return seat is not None
    return 0 <= seat < len(seats) and seats[seat]


def parse_soclog_lines(lines: Iterable[str], source_file: str = "<inline>") -> ParsedSoclogGame:
    nick_to_seat: dict[str, int] = {}
    snaps: dict[int, PlayerSnapshot] = {}
    game_id: str | None = None
    out = ParsedSoclogGame(source_file=source_file, game_id=None)

    open_offer: StacOffer | None = None
    offer_seq = 0
    last_payload: str | None = None
    last_ts: str | None = None

    def close_offer() -> None:
        nonlocal open_offer
        open_offer = None

    def attach_snapshots(offer: StacOffer) -> None:
        offer.proposer_resources = ResourceBag(**vars(snaps.get(offer.from_seat, PlayerSnapshot()).resources))
        for seat, snap in snaps.items():
            if seat != offer.from_seat:
                offer.responder_resources[seat] = ResourceBag(**vars(snap.resources))
            vp = snap.public_vp_hint()
            if vp is not None:
                offer.public_vp_by_seat[seat] = vp

    def record_decision(responder: int, decision: DecisionKind) -> None:
        if open_offer is None:
            return
        if responder == open_offer.from_seat:
            return
        if not _targeted(open_offer.to_seats, responder):
            return
        r_snap = snaps.get(responder, PlayerSnapshot())
        p_snap = snaps.get(open_offer.from_seat, PlayerSnapshot())
        out.decisions.append(
            StacTradeDecision(
                game_id=open_offer.game_id,
                source_file=source_file,
                offer_seq=open_offer.offer_seq,
                responder_seat=responder,
                decision=decision,
                from_seat=open_offer.from_seat,
                give=ResourceBag(**vars(open_offer.give)),
                get=ResourceBag(**vars(open_offer.get)),
                responder_resources=ResourceBag(**vars(r_snap.resources)),
                public_vp_responder=r_snap.public_vp_hint(),
                public_vp_proposer=p_snap.public_vp_hint(),
            )
        )

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        split = _split_soclog_line(line)
        if split is None:
            continue
        ts, etype, payload = split

        dedupe_key = _event_payload_key(etype, payload)
        if dedupe_key == last_payload:
            continue
        last_payload = dedupe_key
        last_ts = ts

        kv, segments = _payload_keyvals(payload)
        gid = kv.get("game")
        if gid:
            game_id = gid
            out.game_id = gid

        if etype == "SOCSitDown":
            nick = kv.get("nickname")
            pnum = kv.get("playerNumber")
            if nick and nick != "dummy" and pnum is not None:
                nick_to_seat[nick] = int(pnum)

        elif etype == "SOCPlayerElement":
            pn = kv.get("playerNum")
            at = kv.get("actionType")
            el = kv.get("elementType")
            val = kv.get("value")
            if pn is not None and at is not None and el is not None and val is not None:
                _apply_player_element(int(pn), int(at), int(el), int(val), snaps)

        elif etype == "GAME-TEXT-MESSAGE":
            inner = payload.lstrip("[").rstrip("]")
            _parse_game_text_message(inner, nick_to_seat, snaps)

        elif etype == "SOCMakeOffer":
            frm = int(kv.get("from", "0"))
            to_raw = kv.get("to", "true,true,true,true")
            give = _parse_bags_from_payload(segments, "give")
            get = _parse_bags_from_payload(segments, "get")
            offer_seq += 1
            offer = StacOffer(
                game_id=game_id or "",
                source_file=source_file,
                offer_seq=offer_seq,
                timestamp=last_ts,
                from_seat=frm,
                to_seats=_parse_bool_vector(to_raw),
                give=give,
                get=get,
            )
            attach_snapshots(offer)
            out.offers.append(offer)
            open_offer = offer

        elif etype == "SOCAcceptOffer":
            # Logs often emit AcceptOffer twice (server + client) with ClearOffer between.
            # Count a completed trade only while an offer is still open.
            if open_offer is not None:
                acc = int(kv.get("accepting", "-1"))
                record_decision(acc, "accept")
                out.completed_trades += 1
                close_offer()

        elif etype == "SOCRejectOffer":
            pn = kv.get("playerNumber")
            if pn is not None:
                record_decision(int(pn), "reject")

        elif etype == "SOCClearOffer":
            pn = kv.get("playerNumber")
            if pn is None:
                close_offer()
                continue
            pi = int(pn)
            if pi < 0:
                close_offer()
            elif open_offer is not None and pi == open_offer.from_seat:
                close_offer()
            elif open_offer is not None:
                record_decision(pi, "reject")
                close_offer()

    return out


def parse_soclog_text(text: str, source_file: str = "<inline>") -> ParsedSoclogGame:
    return parse_soclog_lines(text.splitlines(), source_file=source_file)


def parse_soclog_file(path: Path) -> ParsedSoclogGame:
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_soclog_text(text, source_file=str(path))


def find_soclog_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.soclog"))


def load_corpus(root: Path) -> tuple[list[ParsedSoclogGame], CorpusSummary]:
    files = find_soclog_files(root)
    games: list[ParsedSoclogGame] = []
    for fp in files:
        games.append(parse_soclog_file(fp))

    unique_offers = sum(len(g.offers) for g in games)
    decisions = [d for g in games for d in g.decisions]
    accepts = sum(1 for d in decisions if d.decision == "accept")
    rejects = sum(1 for d in decisions if d.decision == "reject")
    completed = sum(g.completed_trades for g in games)
    per_game = {g.source_file: g.completed_trades for g in games}

    summary = CorpusSummary(
        soclog_files=len(files),
        games=len(games),
        unique_offers=unique_offers,
        decisions=len(decisions),
        accepts=accepts,
        rejects=rejects,
        completed_trades=completed,
        per_game_completed=per_game,
    )
    return games, summary


def responder_net_resources(offer_from: int, give: ResourceBag, get: ResourceBag, responder: int) -> ResourceBag:
    """Cards the responder receives minus cards they pay (proposer gives ``give``, wants ``get``)."""
    _ = offer_from
    _ = responder
    recv = give
    pay = get
    return ResourceBag(
        wood=recv.wood - pay.wood,
        brick=recv.brick - pay.brick,
        sheep=recv.sheep - pay.sheep,
        wheat=recv.wheat - pay.wheat,
        ore=recv.ore - pay.ore,
    )


def predict_decision_heuristic(decision: StacTradeDecision, name: str) -> DecisionKind:
    """Offer-level baseline without engine replay."""
    name = name.lower()
    if name in ("always_accept", "accept_all"):
        return "accept"
    if name in ("always_reject", "reject_all"):
        return "reject"
    net = responder_net_resources(decision.from_seat, decision.give, decision.get, decision.responder_seat)
    if name in ("fair", "naive_fair", "card_count"):
        return "accept" if net.total() >= 0 else "reject"
    raise ValueError(f"Unknown heuristic {name!r}")