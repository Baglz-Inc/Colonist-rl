"""PPO warm-start path resolution and KL floor (no torch import)."""

from __future__ import annotations

from pathlib import Path


def _linear(start: float, end: float, frac: float, until: float) -> float:
    if until <= 0:
        return end
    x = min(1.0, frac / until)
    return start + (end - start) * x


def _resolve_init_path(init_arg: str) -> str | None:
    for p in (init_arg, "models/hard.pt", "runs/imitation/model.pt"):
        if p and Path(p).exists():
            return p
    return None


def test_kl_floor_logic():
    decay = _linear(0.1, 0.0, 0.75, 0.5)
    assert decay < 0.02
    assert max(0.02, decay) == 0.02


def test_resolve_init_prefers_existing(tmp_path, monkeypatch):
    hard = tmp_path / "models" / "hard.pt"
    hard.parent.mkdir()
    hard.write_bytes(b"x")
    missing = tmp_path / "runs" / "imitation" / "model.pt"
    got = _resolve_init_path(str(missing))
    assert got is None
    monkeypatch.chdir(tmp_path)
    assert _resolve_init_path(str(missing)) == "models/hard.pt"