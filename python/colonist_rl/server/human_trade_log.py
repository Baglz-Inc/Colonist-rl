"""Opt-in JSONL logging of human domestic trade actions (not bot seats)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def logging_enabled() -> bool:
    return os.environ.get("COLONIST_LOG_HUMAN_TRADES", "").strip() in ("1", "true", "True", "yes")


def trade_actions_to_log() -> frozenset[int]:
    from colonist_rl import catan_engine as ce

    c = ce.constants()
    actions = {
        c["A_DOMESTIC"],
        c["A_TRADE_ACCEPT"],
        c["A_TRADE_REJECT"],
        c["A_TRADE_SUBMIT"],
    }
    for rel in range(3):
        actions.add(c["A_TRADE_CONFIRM"] + rel)
    return frozenset(actions)


def format_record(
    *,
    seed: int,
    seat: int,
    action: int,
    phase: str,
    offer_give: list[int] | None,
    offer_want: list[int] | None,
    replay_id: str,
    timestamp: float | None = None,
) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "seat": int(seat),
        "action": int(action),
        "phase": phase,
        "offer_give": list(offer_give) if offer_give is not None else None,
        "offer_want": list(offer_want) if offer_want is not None else None,
        "timestamp": (timestamp if timestamp is not None else time.time()),
        "replay_id": replay_id,
    }


def record_line(root: Path, row: dict[str, Any]) -> Path:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = root / "runs" / "human_trades"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{day}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return path


def maybe_log_human_trade(
    root: Path,
    *,
    seats: list[str],
    seat: int,
    action: int,
    phase: str,
    offer_give: list[int] | None,
    offer_want: list[int] | None,
    seed: int,
    replay_id: str,
) -> None:
    if not logging_enabled():
        return
    if seat >= len(seats) or seats[seat] != "Human":
        return
    if action not in trade_actions_to_log():
        return
    row = format_record(
        seed=seed,
        seat=seat,
        action=action,
        phase=phase,
        offer_give=offer_give,
        offer_want=offer_want,
        replay_id=replay_id,
    )
    record_line(root, row)