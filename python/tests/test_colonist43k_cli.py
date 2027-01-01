"""CLI smoke for colonist43k convert/stats on a tiny synthetic archive (no real Colonist files)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from colonist_rl.data import colonist43k, dataset_43k as D


def _write_synthetic_archive(path: Path, n: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for i in range(n):
            doc = D.synthetic_game(i)
            payload = json.dumps(doc).encode()
            name = f"games/synthetic_{i:05d}.json"
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            import io

            tf.addfile(info, io.BytesIO(payload))
    return path


def test_stats_and_convert_synthetic_archive(tmp_path: Path):
    archive = _write_synthetic_archive(tmp_path / "games.tar.gz", n=3)
    stats = colonist43k.cmd_stats(
        type("A", (), {"archive": str(archive), "limit": None, "out": str(tmp_path / "stats.json")})()
    )
    assert stats["games_total"] == 3
    assert stats["games_kept"] == 3

    out = tmp_path / "out"
    colonist43k.cmd_convert(
        type(
            "A",
            (),
            {
                "archive": str(archive),
                "out": str(out),
                "report": str(out / "report.md"),
                "sample_rate": 0.5,
                "workers": 2,
                "calib_games": 2,
                "seed": 0,
                "limit": None,
                "shard_size": 10_000,
                "resume": False,
            },
        )()
    )
    assert (out / "samples.npz").exists()
    assert (out / "summary.json").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["accepted"] == 3
    assert summary["samples"] > 0
