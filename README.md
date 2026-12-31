# Colonist RL

**Play Catan in the browser against heuristic and RL-trained bots. The rules engine is in Rust.**

![Colonist RL web app](docs/web-app.png)

This project is a full stack for 4-player base Colonist rules. It has a fast Rust simulator, strategy bots, imitation and PPO training, and a React UI. The UI shows win chance, look-ahead search, player-to-player trading, and live agent insights.

## Features

- **Rules engine** — setup, dice, robber, builds, development cards, Longest Road / Largest Army, bank and harbor trades (4:1 / 3:1 / 2:1), and domestic player-to-player trades (propose, accept / reject / counter, confirm).
- **Hidden information** — card tracker and determinization for search. Look-ahead uses only what each seat can see. Multi-human seats on one socket do not show bot hands.
- **Bot tiers** — Easy, Medium (tuned Balanced), Hard (trained policy), Grandmaster (Hard + determinized look-ahead). Without a model file, Hard and Grandmaster use Medium.
- **RL pipeline** — imitation on bot games, masked PPO with a privileged critic, value refit, ONNX export.
- **Web app** — human vs bots, resource and development cards, dice display, readable game log, trade panel, lobby options (seed, friendly robber, bot speed), game-over screen, and replay viewer.
- **Agent insights** — live panel for any seat: value-head win chance over time, policy top moves (and Grandmaster search scores), Monte Carlo estimates for win / Longest Road / Largest Army / turns to win / exit VP mix, expected production, ports, and heuristic resource priority. Figures are labeled as estimates. Rollouts run in Rust off the main loop.
- **CI** — GitHub Actions runs Rust tests, Python tests (uv + maturin), and web lint/build.

![Agent insights panel](docs/insights-panel.png)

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

Domestic trade actions sit **above** the 239-action policy head so trained networks keep working. Hard / Grandmaster fall back to the heuristic layer for trade-only decisions.

## Training and reproduction

1. **Imitation** — network copies tuned bots; games are generated in Rust during training.

   ```bash
   python -m colonist_rl.train.imitation --chunks 40 --games-per-chunk 1000
   ```

2. **PPO league** — masked PPO, privileged critic, decaying KL to imitation, promotion gates on duplicate boards.

   ```bash
   python -m colonist_rl.train.ppo --init runs/imitation/model.pt --updates 60 --refit-value
   ```

3. **Value refit** — `--refit-value` fits the public win-chance head on final-policy games → `runs/ppo/final.pt`.

First laptop run (M3 Max): imitation 40k bot games; PPO 60 updates ≈ 6M learner decisions in ~70 minutes. Imitation vs 3 Easy: 92.7%; vs 3 tuned bots: 26.5%. PPO final vs 3 tuned bots: **44.7%** (95% CI 42.6–46.9), 2,048 games.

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

The server loads the first model it finds: `models/hard.pt`, `runs/ppo/final.pt`, `runs/ppo/best.pt`, or `runs/imitation/model.pt` (override with `COLONIST_HARD_MODEL`). Trained weights under `models/` are not committed; without them, Hard and Grandmaster use Medium.

## Limitations and roadmap

- The network does not propose domestic trades yet (trade actions are outside the 239 policy head). Retrain with trading in the head for end-to-end RL trading.
- Grandmaster look-ahead finishes turns with the Medium bot, not the network.
- Agent insights for Longest Road / Largest Army / exit mix use heuristic Monte Carlo rollouts. They do not use the trained net for the playout policy. Auxiliary heads (LR / LA / resource value) would need retraining to replace those estimates.
- Without `models/hard.pt` (or another candidate path), Hard and Grandmaster use Medium. Win-chance bars stay flat at 25% when no model is loaded.
- Training runs here are short laptop runs; longer runs should strengthen the agent.
- Training `VecEnv` keeps `player_trade` off so imitation / PPO masks stay inside 239 actions.
- The optional 43k Colonist dataset is not in the repo; see `python/colonist_rl/data/` for the validator.

## Licence

[MIT](LICENSE) © 2026 William Baglole
