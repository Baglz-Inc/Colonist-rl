# 43k sample replay report (220 games)

Source: local sample archive derived from `OrgadYron/catan_43k_games_dataset` (not committed).

## Filter

| Outcome | Count |
|---|---|
| Kept (base 4-player, no bots, mode/map/extension 0, has winner) | 204 |
| not_4p | 13 |
| bots | 2 |
| mode | 1 |

## Replay

Replay through `catan-core` with forced dice / steals / dev draws from the log:

- Accepted: **204 / 204 (100%)** of kept games
- Failure categories on kept games: none after schema fixes

Schema fixes versus the old README-based map:

- Resources: Colonist `1..5` → wood, brick, sheep, wheat, ore
- Log codes: dice `10`, bank trade `116`, player trade `115`, buy dev `1`, play dev `20`, discard `55`, …
- City upgrades often omit `owner` and only set `buildingType: 2` (use prior corner owner)

## Per kept game (log stats, not engine samples)

| Stat | Mean |
|---|---|
| Turns | 73.7 |
| Decision-like log lines (est.) | 182.5 |
| Domestic trade offers (type 118) | 35.1 |
| Accept response events | 13.9 |
| Reject response events | 92.0 |
| Counter response events | 1.7 |
| Completed domestic trades (type 115) | 6.7 |

## Convert runtime (full ~44k)

On an M-series laptop, expect about **30–90 minutes** for `colonist43k convert` over the full archive (CPU-bound; scale `--workers` to the machine).
