"""CLI for the public Colonist.io 43k-game dataset.

Convert games from a `.tar.gz` archive (streaming, multiprocess, resumable) into
imitation samples for this repo's trainer, and report filter / replay stats.

Users must obtain the archive themselves (Hugging Face:
`OrgadYron/catan_43k_games_dataset`). Do not commit raw Colonist game files.

Examples:
    python -m colonist_rl.data.colonist43k convert \\
        --archive ~/Downloads/games.tar.gz --out data/colonist_43k/

    python -m colonist_rl.data.colonist43k validate \\
        --archive /path/to/colonist_sample.tar.gz --report reports/sample_43k.md

    python -m colonist_rl.data.colonist43k stats --archive /path/to/colonist_sample.tar.gz
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from colonist_rl.data import dataset_43k as D
from colonist_rl.data.colonist_format import (
    SCHEMA,
    filter_reason,
    parse_raw,
)


def _iter_archive_members(archive: Path):
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            name = m.name
            base = os.path.basename(name)
            if not m.isfile() or not base.endswith(".json") or base.startswith("._"):
                continue
            yield m, base


def _extract_one(archive: Path, member_name: str, dest: Path) -> Path:
    with tarfile.open(archive, "r:gz") as tf:
        m = tf.getmember(member_name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tf.extractfile(m) as src, open(dest, "wb") as out:
            out.write(src.read())
    return dest


def list_games(archive: Path) -> list[str]:
    names = []
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            base = os.path.basename(m.name)
            if m.isfile() and base.endswith(".json") and not base.startswith("._"):
                names.append(m.name)
    return sorted(names)


def load_done(out_dir: Path) -> set[str]:
    path = out_dir / "done.txt"
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def append_done(out_dir: Path, game_id: str):
    with open(out_dir / "done.txt", "a") as f:
        f.write(game_id + "\n")


def _stats_from_doc(doc: dict) -> dict:
    reason = filter_reason(doc)
    if reason:
        return {"keep": False, "reason": reason}
    raw = parse_raw(doc)
    offers = accepts = rejects = counters = completed = decisions_est = 0
    for ev in raw.events:
        sc = ev.get("stateChange") or {}
        for t in (sc.get("gameLogState") or {}).values():
            text = (t or {}).get("text") or {}
            ty = text.get("type")
            if ty == SCHEMA["log_trade_offer"]:
                offers += 1
            elif ty == SCHEMA["log_player_trade"]:
                completed += 1
            elif ty in (
                SCHEMA["log_dice"],
                SCHEMA["log_bank_trade"],
                SCHEMA["log_dev_bought"],
                SCHEMA["log_dev_played"],
                SCHEMA["log_discard"],
                SCHEMA["log_build"],
                SCHEMA["log_setup_build"],
                SCHEMA["log_robber"],
            ):
                decisions_est += 1
        for off in ((sc.get("tradeState") or {}).get("activeOffers") or {}).values():
            if not off:
                continue
            for resp in (off.get("playerResponses") or {}).values():
                if resp == SCHEMA["trade_resp_accept"]:
                    accepts += 1
                elif resp == SCHEMA["trade_resp_reject"]:
                    rejects += 1
                elif resp == SCHEMA["trade_resp_counter"]:
                    counters += 1
    return {
        "keep": True,
        "reason": "ok",
        "turns": raw.total_turns or 0,
        "offers": offers,
        "accepts": accepts,
        "rejects": rejects,
        "counters": counters,
        "completed": completed,
        "decisions_est": decisions_est,
    }


def cmd_stats(args):
    archive = Path(args.archive)
    names = list_games(archive)
    if args.limit:
        names = names[: args.limit]
    kept = 0
    reasons = Counter()
    turns = []
    offers = []
    accepts = []
    rejects = []
    counters = []
    completed = []
    decisions = []
    with tarfile.open(archive, "r:gz") as tf:
        for name in names:
            m = tf.getmember(name)
            doc = json.loads(tf.extractfile(m).read())
            st = _stats_from_doc(doc)
            reasons[st["reason"]] += 1
            if not st["keep"]:
                continue
            kept += 1
            turns.append(st["turns"])
            offers.append(st["offers"])
            accepts.append(st["accepts"])
            rejects.append(st["rejects"])
            counters.append(st["counters"])
            completed.append(st["completed"])
            decisions.append(st["decisions_est"])
    report = {
        "archive": str(archive),
        "games_total": len(names),
        "games_kept": kept,
        "filter_reasons": dict(reasons),
        "mean_turns": float(np.mean(turns)) if turns else 0.0,
        "mean_decisions_est": float(np.mean(decisions)) if decisions else 0.0,
        "mean_trade_offers": float(np.mean(offers)) if offers else 0.0,
        "mean_trade_accept_events": float(np.mean(accepts)) if accepts else 0.0,
        "mean_trade_reject_events": float(np.mean(rejects)) if rejects else 0.0,
        "mean_trade_counter_events": float(np.mean(counters)) if counters else 0.0,
        "mean_trades_completed": float(np.mean(completed)) if completed else 0.0,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return report


def _convert_job(job):
    archive, member_name, game_id, conv, sample_rate, seed, tmp_root = job
    tmp = Path(tmp_root) / f"{game_id}.json"
    try:
        _extract_one(Path(archive), member_name, tmp)
        doc = json.loads(tmp.read_text())
        reason = filter_reason(doc)
        if reason:
            return {"id": game_id, "ok": False, "kind": "filter", "msg": reason}
        rp, res = D.replay_doc(doc, conv, sample_rate, seed, sample_trades=True)
        out = {
            "id": game_id,
            "ok": True,
            "notes": dict(rp.notes),
            "turns": rp.raw.total_turns,
            "trade_stats": res.get("trade_stats", {}),
            "n_samples": len(rp.samples),
            "events": res["events"],
            "winner": res["winner"],
        }
        if rp.samples:
            out["samples"] = D.samples_to_arrays(rp.samples, res["winner"])
        return out
    except D.ReplayError as err:
        return {"id": game_id, "ok": False, "kind": err.kind, "msg": str(err), "progress": err.progress}
    except Exception as err:
        return {"id": game_id, "ok": False, "kind": "schema", "msg": f"{type(err).__name__}: {err}"}
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def cmd_convert(args):
    archive = Path(args.archive)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list_games(archive)
    if args.limit:
        names = names[: args.limit]
    done = load_done(out_dir) if args.resume else set()
    pending = [(n, Path(n).stem) for n in names if Path(n).stem not in done]
    print(f"archive games {len(names)}; pending {len(pending)}; resume_done {len(done)}", flush=True)

    # Calibrate on the first kept games extracted to a temp dir.
    t0 = time.time()
    calib_docs = []
    with tarfile.open(archive, "r:gz") as tf, tempfile.TemporaryDirectory() as td:
        for n, gid in pending:
            if len(calib_docs) >= args.calib_games:
                break
            m = tf.getmember(n)
            doc = json.loads(tf.extractfile(m).read())
            if filter_reason(doc) is None:
                calib_docs.append(doc)
        if not calib_docs:
            # Fall back to any first file for convention search.
            m = tf.getmember(pending[0][0])
            calib_docs = [json.loads(tf.extractfile(m).read())]
        conv, top = D.calibrate(calib_docs)
    meta = {"convention": conv.label(), "top": top, "archive": str(archive)}
    (out_dir / "convention.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"convention {conv.label()}; top {top}", flush=True)

    kinds = Counter()
    notes = Counter()
    trade_stats = Counter()
    filtered = Counter()
    examples: dict[str, str] = {}
    parts = []
    accepted = 0
    turns = []
    decisions = []
    shard_i = 0

    def flush_parts():
        nonlocal parts, shard_i
        if not parts:
            return
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        path = out_dir / f"samples_{shard_i:04d}.npz"
        np.savez_compressed(path, **data)
        print(f"wrote {path} ({len(data['action'])} samples)", flush=True)
        shard_i += 1
        parts = []

    with tempfile.TemporaryDirectory() as td:
        jobs = [
            (str(archive), n, gid, conv, args.sample_rate, args.seed + i, td)
            for i, (n, gid) in enumerate(pending)
        ]
        workers = args.workers or max(1, mp.cpu_count() - 2)
        with mp.Pool(workers) as pool:
            for n, r in enumerate(pool.imap_unordered(_convert_job, jobs, chunksize=2)):
                append_done(out_dir, r["id"])
                if r["ok"]:
                    accepted += 1
                    notes.update(r.get("notes") or {})
                    trade_stats.update(r.get("trade_stats") or {})
                    if r.get("turns"):
                        turns.append(r["turns"])
                    decisions.append(r.get("n_samples") or 0)
                    if "samples" in r:
                        parts.append(r["samples"])
                        if sum(len(p["action"]) for p in parts) >= args.shard_size:
                            flush_parts()
                else:
                    kinds[r["kind"]] += 1
                    if r["kind"] == "filter":
                        filtered[r["msg"]] += 1
                    examples.setdefault(r["kind"], f"{r['id']}: {r['msg']}")
                if (n + 1) % 25 == 0:
                    print(f"{n + 1}/{len(pending)} accepted {accepted}", flush=True)
        flush_parts()

    # Merge shards into samples.npz when requested.
    shards = sorted(out_dir.glob("samples_*.npz"))
    n_samples = 0
    if shards:
        loaded = [dict(np.load(s, allow_pickle=True)) for s in shards]
        data = {k: np.concatenate([p[k] for p in loaded]) for k in loaded[0]}
        n_samples = len(data["action"])
        np.savez_compressed(out_dir / "samples.npz", **data)
        print(f"merged {len(shards)} shards -> {out_dir / 'samples.npz'} ({n_samples} samples)", flush=True)

    report_path = Path(args.report) if args.report else out_dir / "report.md"
    D.write_report(
        str(report_path),
        [Path(gid) for _, gid in pending],
        accepted,
        kinds,
        notes,
        examples,
        conv,
        top,
        n_samples,
        turns,
        time.time() - t0,
        args.sample_rate,
        filtered,
        trade_stats,
        decisions,
    )
    summary = {
        "pending": len(pending),
        "accepted": accepted,
        "accept_rate": accepted / max(1, len(pending)),
        "samples": n_samples,
        "seconds": time.time() - t0,
        "filter": dict(filtered),
        "reject_kinds": dict(kinds),
        "trade_stats": dict(trade_stats),
        "mean_decisions": float(np.mean(decisions)) if decisions else 0.0,
        "mean_turns": float(np.mean(turns)) if turns else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def cmd_validate(args):
    """Replay-validate games from an archive; write a report (same as convert without saving samples)."""
    args.sample_rate = args.sample_rate if args.sample_rate is not None else 0.0
    args.out = args.out or "data/colonist_43k_val"
    args.shard_size = 10**9
    args.resume = False
    # Reuse convert but drop sample persistence by rate 0 unless user set it.
    cmd_convert(args)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m colonist_rl.data.colonist43k")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="stream games from a tar.gz and write imitation samples")
    p_conv.add_argument("--archive", required=True, help="path to games.tar.gz")
    p_conv.add_argument("--out", default="data/colonist_43k/")
    p_conv.add_argument("--report", default=None)
    p_conv.add_argument("--sample-rate", type=float, default=1.0, help="fraction of multi-choice decisions to keep (trade respond always kept when sampled path runs)")
    p_conv.add_argument("--workers", type=int, default=0)
    p_conv.add_argument("--calib-games", type=int, default=12)
    p_conv.add_argument("--seed", type=int, default=0)
    p_conv.add_argument("--limit", type=int, default=None)
    p_conv.add_argument("--shard-size", type=int, default=50_000)
    p_conv.add_argument("--resume", action="store_true")
    p_conv.set_defaults(func=cmd_convert)

    p_val = sub.add_parser("validate", help="replay-validate an archive and write a report")
    p_val.add_argument("--archive", required=True)
    p_val.add_argument("--out", default="data/colonist_43k_val")
    p_val.add_argument("--report", default="reports/dataset_43k_report.md")
    p_val.add_argument("--sample-rate", type=float, default=0.0)
    p_val.add_argument("--workers", type=int, default=0)
    p_val.add_argument("--calib-games", type=int, default=12)
    p_val.add_argument("--seed", type=int, default=0)
    p_val.add_argument("--limit", type=int, default=None)
    p_val.add_argument("--shard-size", type=int, default=50_000)
    p_val.add_argument("--resume", action="store_true")
    p_val.set_defaults(func=cmd_validate)

    p_stats = sub.add_parser("stats", help="filter and trade stats without engine replay")
    p_stats.add_argument("--archive", required=True)
    p_stats.add_argument("--out", default=None)
    p_stats.add_argument("--limit", type=int, default=None)
    p_stats.set_defaults(func=cmd_stats)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
