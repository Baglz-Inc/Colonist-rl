# Trade-aware validation (agent VM)

Smoke runs that prove the pipeline after the realistic-trade / STAC / trade-label work. **Not** strength claims.

## Bot trade rates (Rust tournament)

`cargo test --release -p catan-bots --test trade_tournament -- --nocapture`

400 games (100 boards × 4 seat rotations), Balanced / OwsPlus / CityEngine / RoadBuilder, seed 42:

| | Trade OFF | Trade ON (new heuristics) |
|---|---|---|
| Completed trades / game | 0 | **5.73** |
| Opens / game | 0 | 8.12 |
| Accepts / game | 0 | 6.57 |
| Rejects / game | 0 | 15.01 |
| Mean turns | 84.0 | 78.0 |

Mixed field (6 strategies + BoardAdaptive + Easy, seed 7): **5.29** completed trades per game.

## STAC situated corpus (offer-level)

```bash
python scripts/download_stac.py
python -m colonist_rl.eval.stac_trade --root data/stac/stac-situated-2018-05-04
```

| Metric | Value |
|---|---:|
| `.soclog` games | 45 |
| Unique offers | 882 |
| Accept/reject decisions | 423 (363 accept, 60 reject) |
| Completed trades | 363 |
| Completed trades / game (mean) | **8.07** (min 0, max 16) |

No engine replay; JSettlers ≠ Colonist rules. Licence CC BY-NC-SA 4.0; Asher et al., LREC 2016.

## Pipeline smoke (CPU)

```bash
python -m colonist_rl.train.imitation \
  --chunks 2 --games-per-chunk 80 --batch 128 --eval-games 32 \
  --out runs/imitation_trade_val --no-43k --hidden 64 --layers 2 --seed 0

python -m colonist_rl.train.ppo \
  --init runs/imitation_trade_val/model.pt --out runs/ppo_trade_val \
  --updates 3 --envs 16 --steps 24 --epochs 1 --minibatch 128 \
  --gate-every 999 --gate-games 32 --snapshot-every 999 \
  --hidden 64 --layers 2 --seed 1 --kl-anchor 0.05 --kl-floor 0.02

python scripts/eval_trade_model.py \
  --model runs/imitation_trade_val/model.pt --boards 24 \
  --out runs/imitation_trade_val/trade_eval.json

python -m colonist_rl.export_onnx \
  --model runs/imitation_trade_val/model.pt \
  --out runs/imitation_trade_val/hard.onnx
```

Measured on this agent VM (CPU):

- Imitation train ≈18 s for 2×80 games (trade labels chunk 1: 1288 TradeRespond candidates); full script wall ≈197 s including eval.
- PPO 3 updates ≈113 s including a 32-game gate; KL floor active.
- Tiny-net `eval_trade_model` (24 boards): model-seat accepts ≈0.29 / game, confirms ≈0.25 / game (bots complete some offers; tiny net does not open).
- ONNX export parity max abs diff ≈2.9e-6.

## Full Mac retrain

See README **Trade-aware agent** → **Full train on Apple Silicon**. Warm-start from `models/hard.pt` when present. Use `--kl-floor 0.02` and shared-seed / `--head-to-head` eval.
