# Trade-aware agent — validation report

This report records design and measured smoke results on the agent VM.
It does not claim published strength.

## Design

1. The policy head covers all domestic trade actions (`NUM_TOTAL_ACTIONS` = 267).
2. The public global observation appends a trade block (`TRADE_F` = 40).
3. `gnn.load` warm-starts a legacy 239-action / 114-global checkpoint when you supply `models/hard.pt`.
4. Hard and Grandmaster use `NetController` / `SearchController` on the full legal mask. They do not fall back to the trade heuristic.
5. Insights trade advice uses the value head on cloned engine states (accept then confirm versus reject). The panel shows win-probability deltas for the focus seat and for the offering seat.
6. Training enables `player_trade` in `VecEnv` and in bot-game generation. Compose edits are capped at 16. Counter depth is capped at 1.

Stack note: this change set is stacked on the UI / insights branch (`cursor/ui-insights-bde1`).

## Validation commands and results (CPU VM)

Imitation smoke:

```bash
python -m colonist_rl.train.imitation \
  --chunks 2 --games-per-chunk 80 --batch 128 --eval-games 32 \
  --out runs/imitation_trade_val --no-43k --hidden 64 --layers 2 --seed 0
```

- Train wall time ≈ 14 s (2 chunks).
- Eval used the arena default of 256 envs, so `n` in the report is 1024 even with `--eval-games 32`.
- `runs/imitation_trade_val/report.json`: vs Easy 17.7% (n=1024); vs teachers 2.1% (n=1024). Gate did not pass. These rates are from a tiny net and short data. Do not treat them as Hard strength.

PPO smoke:

```bash
python -m colonist_rl.train.ppo \
  --init runs/imitation_trade_val/model.pt --out runs/ppo_trade_val \
  --updates 3 --envs 16 --steps 24 --epochs 1 --minibatch 128 \
  --gate-every 999 --gate-games 32 --snapshot-every 999 \
  --hidden 64 --layers 2 --seed 1 --kl-anchor 0.05
```

- Wall time ≈ 88 s for 3 updates (last update always runs a gate).
- Samples per update ≈ 277 / 308 / 330. Gate share 0.50 (not promoted).

Trade activity eval (imitation smoke checkpoint, 24 boards vs Medium):

```bash
python scripts/eval_trade_model.py \
  --model runs/imitation_trade_val/model.pt --boards 24 \
  --out runs/imitation_trade_val/trade_eval.json
```

- Hard seat wins: 0 / 24 (0.0%). Not a strength claim.
- Mean domestic opens per game ≈ 81.9; rejects ≈ 66.3; accepts 0; confirms 0 on this short net.

ONNX:

```bash
python -m colonist_rl.export_onnx \
  --model runs/imitation_trade_val/model.pt \
  --out runs/imitation_trade_val/hard.onnx
```

- Python ONNX Runtime max abs diff ≈ 3.8e-6 (pass).

## Full run on Apple Silicon

Use the commands in the README section **Trade-aware agent**. Expected class of runtime matches the prior M3 Max imitation + PPO schedule (~70 minutes for 60 PPO updates), plus trade-phase cost. Evaluate with `scripts/eval_trade_model.py` and `vs_bots` against Medium. Publish only measured win rates and trade counts.
