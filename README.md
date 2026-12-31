# Colonist RL

**Play Catan in the browser against heuristic and RL-trained bots. The rules engine is in Rust.**

![Colonist RL web app](docs/web-app.png)

This project is a full stack for 4-player base Colonist rules. It has a fast Rust simulator, strategy bots, imitation and PPO training, and a React UI. The UI shows win chance, look-ahead search, player-to-player trading, and live agent insights.

## Features

- **Rules engine** — setup, dice, robber, builds, development cards, Longest Road / Largest Army, bank and harbor trades (4:1 / 3:1 / 2:1), and domestic player-to-player trades (propose, accept / reject / counter, confirm).
- **Hidden information** — card tracker and determinization for search. Look-ahead uses only what each seat can see. Multi-human seats on one socket do not show bot hands.
- **Bot tiers** — Easy, Medium (tuned Balanced), Hard (trained policy), Grandmaster (Hard + determinized look-ahead). Without a model file, Hard and Grandmaster use Medium.
- **RL pipeline** — imitation on bot games with domestic trades, masked PPO with a privileged critic, value refit, ONNX export. Policy covers bank and player trades (`NUM_TOTAL_ACTIONS` = 267).
- **Web app** — human vs bots, dice display, readable game log, trade panel, lobby options (seed, friendly robber, bot speed), game-over screen, and replay viewer.
- **Your hand tray** — always-visible tray under the board for the human seat (acting human in hotseat): large resource cards with counts, total cards, playable vs bought-this-turn development cards, what you can afford, and your port rates. Gains and losses flash after rolls, trades, steals, and discards. The player list stays compact (card counts only).
- **Agent insights** — live panel for any seat: value-head win chance over time, policy top moves (and Grandmaster search scores), trade advice (accept / reject / counter with win-probability deltas), Monte Carlo estimates for win / Longest Road / Largest Army / turns to win / exit VP mix, expected production, ports, and heuristic resource priority. Figures are labeled as estimates. Rollouts run in Rust off the main loop.
- **CI** — GitHub Actions runs Rust tests, Python tests (uv + maturin), and web lint/build.

![Agent insights panel](docs/insights-panel.png)

![Your hand tray](docs/your-hand.png)

![Lobby with seed and bot options](docs/lobby.png)

## Results

Numbers below come from `reports/`. In a 4-player field, **25% is break-even**.

| Result | Detail | Source |
|---|---|---|
| Tuned Balanced (Medium) | 33.0% win rate in a tuned strategy tournament | `reports/strategy_report.md` |
| Hard vs 3 Medium | 38.6% (95% CI 36.4–40.7), 2,000 games | `reports/e6_report.md` |
| Grandmaster vs 3 Medium | 60.0%, 200 games | `reports/grandmaster_eval.json` |
| Grandmaster vs 3 Hard | 38.4% (95% CI 36.3–40.6), 2,000 games | `reports/grandmaster_eval.json` |
| Hard vs Catanatron AlphaBeta | 62.5% (95% CI 55.6–68.9), 200 games | `reports/catanatron_benchmark.json` |
| Engine speed | 11,602 random games/s (target 10,000) | `reports/bench.json` |

Hard-gate wins vs each fixed strategy (2,048 games each): Easy 96.7%, Balanced 38.7%, OwsPlus 43.9%, DevCardRush 62.8%, CityEngine 55.9%, RoadBuilder 62.8%, PortMaster 41.7%, BoardAdaptive 43.6% (`reports/hard_gate.json`).

## Quick start

Needs **Rust**, **uv**, and **Node.js 20+**.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv sync --group dev
maturin develop --release --uv
cd web && npm install && cd ..
```

Run tests:

```bash
cargo test --release -p catan-core
cargo test --release -p catan-bots
python -m pytest
cd web && npm run lint && npm run build
```

Play in the browser (two terminals):

```bash
uvicorn colonist_rl.server.app:app --port 8000
cd web && npm run dev
```

Open the Vite URL. Pick a tier or **Human** for each seat, then **Start**.

Build the CLI with `cargo build --release -p catan-cli` (do not `cargo build` the whole workspace; `catan-py` links through maturin).

## Architecture

```text
                 ┌──────────────── web/ (React + Vite) ────────────────┐
                 │  board · trade · insights · win chance · replays    │
                 └──────────────────────┬──────────────────────────────┘
                                        │  /ws/game  /api/*
                 ┌──────────────────────▼──────────────────────────────┐
                 │     python/colonist_rl/server  (FastAPI)            │
                 │  tiers · insights · NetController · SearchController│
                 └──────────┬───────────────────────────┬──────────────┘
        PyO3 bindings       │                           │  train / eval
                 ┌──────────▼──────────┐     ┌──────────▼──────────────┐
                 │  crates/catan-py    │     │  train · eval · models  │
                 │  VecEnv · Game API  │     │  imitation · PPO · GNN  │
                 └──────────┬──────────┘     └─────────────────────────┘
                            │
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
  catan-core          catan-bots           catan-cli
  rules · obs         heuristics           tournaments
  trades · tracker    look-ahead · MC      experiments
```

| Part | Path | Role |
|---|---|---|
| Rules engine | `crates/catan-core` | Legal moves, observations, tracker, domestic trades |
| Bots | `crates/catan-bots` | Heuristics, tournaments, rollout search |
| CLI | `crates/catan-cli` | `catan-sim` benchmarks and strategy experiments |
| Bindings | `crates/catan-py` | `colonist_rl.catan_engine` for Python |
| Training / eval | `python/colonist_rl/` | Imitation, PPO, arena, Grandmaster, ONNX |
| Server | `python/colonist_rl/server` | WebSocket game sessions |
| UI | `web/` | React 19 client |
| Reports | `reports/` | Experiment outputs |

## Project layout

```text
crates/catan-core/     Rules, actions, observations, trade state
crates/catan-bots/     Easy + strategy bots, tournaments
crates/catan-cli/      catan-sim
crates/catan-py/       PyO3 extension
python/colonist_rl/    Train, eval, models, server, dataset tools
web/                   React + TypeScript + Vite UI
params/tuned/          Tuned strategy weights (Medium tier)
docs/                  README screenshots
reports/               Benchmark and training reports
.github/workflows/     CI
```

## Rules (summary)

4-player base Colonist rules:

- Snake-order setup; the second settlement gives its resources.
- Bank / harbor trades and domestic player trades (compose → respond → confirm).
- Discard half on a 7 when holding more than 7 cards.
- Dev deck: 14 knights, 5 VP, 2 road building, 2 year of plenty, 2 monopoly (one playable card per turn, not bought this turn).
- Longest Road (≥5) and Largest Army (≥3 knights) give 2 VP each; win at 10 VP on your turn.
- Optional friendly robber (off by default). Cap of 64 main-phase actions per turn (`Config::max_turn_actions`).

Domestic trade actions are part of the trained policy (`NUM_TOTAL_ACTIONS` = 267). The observation global vector appends a `TRADE_F` = 40 block for the open offer. Hard and Grandmaster select trade moves with the network. The insights panel scores accept / reject / counter with value-head win-probability deltas.

## Trade-aware agent

Design (warm-start friendly, ONNX kept):

- Expand the policy head from 239 to 267 actions (`A_DOMESTIC` … `NUM_TOTAL_ACTIONS`).
- Append trade state to the public global features (`GLOBAL_BASE_F` 114 + `TRADE_F` 40).
- Load a legacy checkpoint (`models/hard.pt` if present) by padding `glob_in` columns and `other_head` rows; train from scratch when no file is present.
- Insights trade advice clones the engine for accept-then-confirm versus reject, then reports win-probability deltas for you and for the offering seat.
- Training enables `player_trade` in `VecEnv` / bot-game generation. Compose edits are capped (`max_compose_edits` = 16) and counters are capped (`MAX_TRADE_COUNTERS` = 1) so games stay short enough for PPO.

### Short validation (this VM)

These runs prove the pipeline. They are not strength claims.

```bash
# Imitation smoke (≈15 s train + eval time depends on --eval-games)
python -m colonist_rl.train.imitation \
  --chunks 2 --games-per-chunk 80 --batch 128 --eval-games 32 \
  --out runs/imitation_trade_val --no-43k --hidden 64 --layers 2 --seed 0

# PPO smoke (set --gate-games small; the last update always runs a gate)
python -m colonist_rl.train.ppo \
  --init runs/imitation_trade_val/model.pt --out runs/ppo_trade_val \
  --updates 3 --envs 16 --steps 24 --epochs 1 --minibatch 128 \
  --gate-every 999 --gate-games 32 --snapshot-every 999 \
  --hidden 64 --layers 2 --seed 1 --kl-anchor 0.05

python scripts/eval_trade_model.py \
  --model runs/imitation_trade_val/model.pt --boards 24 \
  --out runs/imitation_trade_val/trade_eval.json

python -m colonist_rl.export_onnx \
  --model runs/imitation_trade_val/model.pt \
  --out runs/imitation_trade_val/hard.onnx
```

Measured on this agent VM (CPU): imitation train ≈14 s for 2×80 games; PPO 3 updates ≈88 s including a 32-game gate; ONNX export parity max abs diff ≈3.8e-6. See `reports/trade_aware_val.md`.

### Full train on Apple Silicon (owner Mac)

Place the prior Hard weights at `models/hard.pt` when you want a warm start (optional). Earlier non-trade runs lived under `runs/ppo` and `runs/imitation`.

```bash
# Stage A — imitation with domestic trades in the teacher games
python -m colonist_rl.train.imitation \
  --chunks 40 --games-per-chunk 1000 --batch 1024 \
  --out runs/imitation_trade --seed 0
# Expected runtime on M-series: on the order of the prior ~40k-game imitation (tens of minutes).

# Optional warm-start into PPO from models/hard.pt instead of imitation:
# python -c "from colonist_rl.models import gnn; gnn.save(gnn.load('models/hard.pt'), 'runs/imitation_trade/model.pt')"

# Stage B + C — PPO league then value refit
python -m colonist_rl.train.ppo \
  --init runs/imitation_trade/model.pt --out runs/ppo_trade \
  --updates 60 --envs 1024 --steps 128 --refit-value
# Expected runtime: similar to the prior ~70 min laptop PPO (6M learner decisions class),
# plus extra cost from trade phases (compose micro-actions). Prefer MPS.

# Export for the web client
python -m colonist_rl.export_onnx --model runs/ppo_trade/final.pt --out models/hard.onnx
cp runs/ppo_trade/final.pt models/hard.pt
cd web && npm run onnx-parity
```

### How to evaluate the new model versus current Hard

```bash
# Win rate and trade activity (opens / accepts / rejects / confirms)
python scripts/eval_trade_model.py \
  --model runs/ppo_trade/final.pt \
  --baseline models/hard.pt \
  --boards 512 \
  --out reports/trade_model_eval.json

# Classic Hard vs 3 Medium tournament (break-even is 25%)
python -c "
from colonist_rl.eval.arena import NetPolicy, vs_bots
from colonist_rl.models import gnn
import torch
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
net = gnn.load('runs/ppo_trade/final.pt', dev)
print(vs_bots(NetPolicy(net, dev, greedy=True), ['Balanced'], 2000).fmt(0))
"
```

Record only measured win rates and trade counts. Do not publish strength claims from short validation runs.

## Training and reproduction

1. **Imitation** — network copies tuned bots; games are generated in Rust during training (domestic trades on).

   ```bash
   python -m colonist_rl.train.imitation --chunks 40 --games-per-chunk 1000
   ```

2. **PPO league** — masked PPO, privileged critic, decaying KL to imitation, promotion gates on duplicate boards.

   ```bash
   python -m colonist_rl.train.ppo --init runs/imitation/model.pt --updates 60 --refit-value
   ```

3. **Value refit** — `--refit-value` fits the public win-chance head on final-policy games → `runs/ppo/final.pt`.

First laptop run (M3 Max, pre-trade policy): imitation 40k bot games; PPO 60 updates ≈ 6M learner decisions in ~70 minutes. Imitation vs 3 Easy: 92.7%; vs 3 tuned bots: 26.5%. PPO final vs 3 tuned bots: **44.7%** (95% CI 42.6–46.9), 2,048 games. Re-run the trade-aware schedule above before you compare a new Hard to those numbers.

Export ONNX and check parity:

```bash
python -m colonist_rl.export_onnx --model runs/ppo/final.pt --out models/hard.onnx
cd web && npm run onnx-parity
```

Strategy experiments (large CPU job):

```bash
cargo build --release -p catan-cli
./target/release/catan-sim experiments --boards 250000
```

The server loads the first model it finds: `models/hard.pt`, `runs/ppo/final.pt`, `runs/ppo/best.pt`, or `runs/imitation/model.pt` (override with `COLONIST_HARD_MODEL`). Trained weights under `models/` are not committed; without them, Hard and Grandmaster use Medium. `gnn.load` warm-starts legacy 239-action checkpoints when present.

## Limitations and roadmap

- Grandmaster look-ahead finishes turns with the Medium bot, not the network. TradeCompose uses the policy only (no look-ahead on micro-edits).
- Agent insights for Longest Road / Largest Army / exit mix use heuristic Monte Carlo rollouts. They do not use the trained net for the playout policy. Auxiliary heads (LR / LA / resource value) would need retraining to replace those estimates.
- Without `models/hard.pt` (or another candidate path), Hard and Grandmaster use Medium. Win-chance bars stay flat at 25% when no model is loaded.
- Trade-aware full training needs a long Mac (Apple Silicon) run; VM smoke runs only prove the pipeline.
- The optional 43k Colonist dataset is not in the repo; see `python/colonist_rl/data/` for the validator. Synthetic 43k player trades still use `external_trade` and do not add domestic action samples.

## Licence

[MIT](LICENSE) © 2026 William Baglole
