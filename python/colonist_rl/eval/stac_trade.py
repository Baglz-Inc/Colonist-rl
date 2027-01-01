"""Held-out benchmark for human STAC trade accept/reject decisions (offer-level only).

Does not replay JSettlers logs in the Rust engine. See ``colonist_rl.data.stac``.

    python -m colonist_rl.eval.stac_trade --root data/stac/stac-situated-2018-05-04
    python -m colonist_rl.eval.stac_trade --root ... --model fair
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from colonist_rl.data.stac import (
    DecisionKind,
    StacTradeDecision,
    load_corpus,
    predict_decision_heuristic,
)


def _default_corpus_root() -> Path:
    repo = Path(__file__).resolve().parents[3]
    return repo / "data" / "stac" / "stac-situated-2018-05-04"


def score_decisions(decisions: list[StacTradeDecision], model: str) -> dict[str, float | int | str]:
    if model.endswith(".pt") or model.endswith(".onnx"):
        return {
            "error": "GNN trade models need a full engine state; STAC parsing is offer-level only. "
            "Use a heuristic name such as fair, always_accept, or always_reject.",
            "model": model,
        }

    correct = 0
    for d in decisions:
        pred: DecisionKind = predict_decision_heuristic(d, model)
        if pred == d.decision:
            correct += 1
    n = len(decisions)
    acc = (correct / n) if n else 0.0
    return {
        "model": model,
        "decisions_scored": n,
        "correct": correct,
        "match_rate": acc,
    }


def report_stats(root: Path) -> int:
    if not root.is_dir():
        print(f"Corpus root not found: {root}", file=sys.stderr)
        print("Run: python scripts/download_stac.py", file=sys.stderr)
        return 1

    _, summary = load_corpus(root)

    out = {
        "corpus_root": str(root),
        "soclog_files": summary.soclog_files,
        "games": summary.games,
        "unique_offers": summary.unique_offers,
        "decision_records": summary.decisions,
        "accepts": summary.accepts,
        "rejects": summary.rejects,
        "completed_trades": summary.completed_trades,
        "completed_trades_per_game_min": min(summary.per_game_completed.values()) if summary.per_game_completed else 0,
        "completed_trades_per_game_max": max(summary.per_game_completed.values()) if summary.per_game_completed else 0,
        "completed_trades_per_game_mean": (
            sum(summary.per_game_completed.values()) / len(summary.per_game_completed)
            if summary.per_game_completed
            else 0.0
        ),
        "limitations": [
            "No Colonist engine replay; JSettlers rules differ.",
            "Public VP is a buildings hint from GAME-TEXT-MESSAGE only (no hidden VP cards).",
            "Resource counts can desync between SOCPlayerElement and chat snapshots.",
            "Clear-offer reject attribution may merge cancel and reject events.",
        ],
    }
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="STAC human trade decision benchmark (offer-level).")
    p.add_argument(
        "--root",
        type=Path,
        default=_default_corpus_root(),
        help="Extracted stac-situated-2018-05-04 directory",
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Heuristic name (fair, always_accept, always_reject). Checkpoint paths are not supported.",
    )
    args = p.parse_args(argv)
    root = args.root.resolve()

    if not root.is_dir():
        print(f"Corpus root not found: {root}", file=sys.stderr)
        return 1

    games, summary = load_corpus(root)
    decisions = [d for g in games for d in g.decisions]

    if args.model is None:
        return report_stats(root)

    score = score_decisions(decisions, args.model)
    payload = {
        "corpus_root": str(root),
        "games": summary.games,
        "unique_offers": summary.unique_offers,
        "decision_records": len(decisions),
        "score": score,
    }
    print(json.dumps(payload, indent=2))
    return 0 if "error" not in score else 2


if __name__ == "__main__":
    raise SystemExit(main())