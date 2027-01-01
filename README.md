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
- Load a legacy or trade-aware checkpoint (`models/hard.pt` if present) by padding `glob_in` / `other_head` when needed; train from scratch when no file is present.
- Heuristic bots use production, next-build needs, scarcity, ports, and a per-bot `generosity` personality. They refuse trades that help a leader near 10 VP and support counters. Measured on 400 games (Balanced / OwsPlus / CityEngine / RoadBuilder, seed 42): **5.73 completed domestic trades per game** with trade ON (opens 8.12, accepts 6.57, rejects 15.01); mean turns 78.0 vs 84.0 with trade OFF. This is a bot-vs-bot rate, not a cited Colonist human baseline.
- Imitation soft-relabels TradeRespond accept/reject with value-head rollouts on stored engine states (`--trade-value-labels`, default on). PPO keeps a KL anchor to the imitation policy with `--kl-floor` (default 0.02) so the policy does not collapse to always-reject.
- Insights trade advice clones the engine for accept-then-confirm versus reject, then reports win-probability deltas.
- Training enables `player_trade` in `VecEnv` / bot-game generation. Compose edits are capped (`max_compose_edits` = 16) and counters are capped (`MAX_TRADE_COUNTERS` = 1).
- Opt-in human trade log: set `COLONIST_LOG_HUMAN_TRADES=1` to append web-UI human trade decisions to `runs/human_trades/*.jsonl`.

### STAC human trade benchmark (held-out)

The [STAC situated corpus](https://www.irit.fr/STAC/corpus.html) (JSettlers `.soclog` logs) is **CC BY-NC-SA 4.0**. Do not commit the data. Download and parse only:

```bash
python scripts/download_stac.py
python -m colonist_rl.eval.stac_trade --root data/stac/stac-situated-2018-05-04
```

Parser output is **offer-level** (bags, seats, targets, coarse inventory hints). Full replay into this Rust engine is not faithful (JSettlers vs Colonist rules), so the benchmark scores accept/reject match on offer features only (`--model fair` / `always_accept` / `always_reject`). Cite Asher, Hunter, Morey, Benamara & Afantenos, LREC 2016 (the STAC corpus).

### Short validation (this VM)

These runs prove the pipeline. They are not strength claims.

```bash
# Imitation smoke (trade-value labels on; tiny net)
python -m colonist_rl.train.imitation \
  --chunks 2 --games-per-chunk 80 --batch 128 --eval-games 32 \
  --out runs/imitation_trade_val --no-43k --hidden 64 --layers 2 --seed 0

# PPO smoke (KL floor keeps a small imitation anchor)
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

See `reports/trade_aware_val.md` for measured smoke times on this agent VM.

### Full train on Apple Silicon (owner Mac)

Place the current trade-aware Hard weights at `models/hard.pt` when you want a warm start (recommended; file is not in the repo). Prefer **MPS** (else CPU).

#### Optional: human games from the public Colonist 43k set

The Hugging Face set `OrgadYron/catan_43k_games_dataset` has 43,947 game JSON files in a `.tar.gz`. You must get the archive yourself. Do not commit raw games. Older public mirrors may be dead; use a source you can access.

```bash
python -m colonist_rl.data.colonist43k convert \
  --archive ~/Downloads/games.tar.gz \
  --out data/colonist_43k/ \
  --sample-rate 1.0 \
  --resume
# Expected runtime on an M-series laptop for ~44k games: about 30-90 minutes
# (CPU-bound Python replay; raise --workers until CPU saturates).
```

On the 220-game sample used in development: 204/220 kept as base 4-player human games. Replay through this engine succeeded on **204/204 (100%)** of kept games after schema fixes. Mean turns ~74. Mean domestic offers ~35 per kept game; mean completed trades ~6.7. See `reports/dataset_43k_sample_report.md`.

#### Imitation then PPO (human mix)

```bash
# Stage A — imitation: bot games + human 43k mix (or --human-only)
# Warm-starts from models/hard.pt when that file exists.
python -m colonist_rl.train.imitation \
  --chunks 40 --games-per-chunk 1000 --batch 1024 \
  --data43k data/colonist_43k/samples.npz --mix43k 0.5 \
  --out runs/imitation_human --seed 0
# Human-only alternative:
# python -m colonist_rl.train.imitation --human-only --chunks 40 \
#   --data43k data/colonist_43k/samples.npz --out runs/imitation_human --seed 0
# Expected runtime on M-series: tens of minutes (similar class to prior ~40k-game imitation),
# plus trade-label rollouts on TradeRespond samples.

# Stage B + C — PPO league (KL floor 0.02) then value refit
python -m colonist_rl.train.ppo \
  --init runs/imitation_human/model.pt --out runs/ppo_human \
  --updates 60 --envs 1024 --steps 128 --kl-anchor 0.1 --kl-floor 0.02 \
  --refit-value
# Expected runtime: similar to the prior ~70 min laptop PPO (~6M learner decisions class),
# plus compose-phase cost. Prefer MPS on Apple Silicon.

# Export for the web client
python -m colonist_rl.export_onnx --model runs/ppo_human/final.pt --out models/hard.onnx
cp runs/ppo_human/final.pt models/hard.pt
cd web && npm run onnx-parity
```

Bot-only trade-aware path (no human files): use `--no-43k` and dirs such as `runs/imitation_trade` / `runs/ppo_trade`.

### How to evaluate the new model versus current Hard

```bash
# Same board seeds for model and baseline; model-seat trade counts; optional head-to-head
python scripts/eval_trade_model.py \
  --model runs/ppo_human/final.pt \
  --baseline models/hard.pt \
  --boards 512 \
  --head-to-head \
  --out reports/trade_model_eval.json

# Classic Hard vs 3 Medium tournament (break-even is 25%)
python -c "
from colonist_rl.eval.arena import NetPolicy, vs_bots
from colonist_rl.models import gnn
import torch
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
net = gnn.load('runs/ppo_human/final.pt', dev)
print(vs_bots(NetPolicy(net, dev, greedy=True), ['Balanced'], 2000).fmt(0))
"

# Bot trade sanity (Rust)
cargo test --release -p catan-bots --test trade_tournament -- --nocapture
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
- The optional 43k Colonist dataset is not in the repo. Convert with `python -m colonist_rl.data.colonist43k`. Event codes come from the public sample, not the incomplete dataset README. Domestic completions use `external_trade`; offer/accept/reject samples use engine clones when the offer fits engine caps.
- **Do not scrape Colonist.io.** Only use a 43k export when you have rights to those files. Prefer bot-generated games and the STAC corpus (CC BY-NC-SA 4.0) when you do not.

## Licence

[MIT](LICENSE) © 2026 William Baglole

STAC corpus data (not shipped here) are **CC BY-NC-SA 4.0**; see `scripts/download_stac.py` and Asher et al., LREC 2016.
