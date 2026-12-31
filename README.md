# colonist-rl

A Catan simulator, a set of strategy bots, and a reinforcement-learning (RL) agent for 4-player base Colonist rules. The repository also has a web UI with 4 NPC tiers, a replay viewer, and a win-chance display.

## Contents

| Part | Location | Function |
|---|---|---|
| Rules engine | `crates/catan-core` | Base rules, legal-move masks, observations, and hidden-card tracking. |
| Bots | `crates/catan-bots` | Easy NPC, 7 strategy bots, tournaments, and look-ahead search. |
| CLI | `crates/catan-cli` | `catan-sim` for benchmarks, tournaments, tuning, and strategy experiments. |
| Python bindings | `crates/catan-py` | `colonist_rl.catan_engine`: parallel `VecEnv`, `Game`, and bot-game generation. |
| Training | `python/colonist_rl/train` | Imitation warm start (`imitation.py`) and PPO league (`ppo.py`). |
| Evaluation | `python/colonist_rl/eval` | Arena, Grandmaster search, and Catanatron benchmark. |
| Dataset | `python/colonist_rl/data` | Validator for the 43k Colonist games. |
| Server and UI | `python/colonist_rl/server`, `web/` | FastAPI WebSocket server and React client. |
| Reports | `reports/` | Results of the experiments. |

## Rules

The engine uses base Catan rules as Colonist plays them, with 4 players:

- Setup in snake order. The second settlement gives its resources.
- Bank and harbor trades (4:1 / 3:1 / 2:1). Domestic player-to-player trades: the current player may propose an offer, the others may accept, reject, or counter, and the proposer confirms with one partner or cancels.
- Discard half of the cards on a 7 when a player holds more than 7 cards.
- Development deck of 14 knights, 5 VP cards, 2 road building, 2 year of plenty, and 2 monopoly. A player can play 1 card for each turn, but not a card bought in the same turn.
- Longest Road (5 or more) and Largest Army (3 or more knights) give 2 VP each.
- A player wins with 10 VP, only on the player's own turn.
- The friendly robber is a configuration option. It is off by default.
- One turn can have a maximum of 64 main-phase actions (`Config::max_turn_actions`). After this, only "end turn" is legal. This stops a weak policy from stalling a game.

## Setup

Install Rust, `uv`, and Node.js 20 or later. Then do these steps:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv sync --group dev
maturin develop --release --uv
cd web && npm install && cd ..
```

For the Catanatron benchmark, also install the `bench` group:

```bash
uv sync --group dev --group bench
```

Do not use `cargo build` on the whole workspace. The `catan-py` crate links only through maturin. Use `cargo build --release -p catan-cli` for the CLI.

## Tests

```bash
cargo test --release -p catan-core
cargo test --release -p catan-bots
python -m pytest
cd web && npm run lint && npm run build
```

GitHub Actions runs the same Rust, Python (uv + maturin), and web lint/build checks on each pull request.

The Rust tests include a fuzz test of 10,000 random games and domestic-trade rule tests. The Python tests cover the bindings, the model, the symmetry augmentation, GAE, search, and the dataset validator.

## Strategy experiments

```bash
cargo build --release -p catan-cli
./target/release/catan-sim experiments --boards 250000
```

This runs 5 experiments (about 7 million games, about 17 minutes on 14 cores):

1. E1 is a tournament of the hand-written strategies.
2. E2 tunes each strategy and runs a tournament of the tuned strategies.
3. E3 analyzes the opening positions.
4. E4 tests each tactic module.
5. E5 tests the adaptive strategy.

The results go to `reports/strategy_report.md`. The tuned weights go to `params/tuned/`.

Main results:

- Tuning increased the win rate of every strategy by 5 to 12 points on new seeds. The largest single change was a lower city priority.
- Tuned Balanced is the strongest bot (33.0% in a 4-player field, where 25% is break-even). It is the Medium tier.
- Of the 9 tactic modules, only "avoid discard" (+4.3 points) and "rob the leader" (+1.0 point) gave a significant gain.
- The seat that plays first wins 27.3% of the games. The fourth seat wins 23.0%.

## Training

The training has 3 stages.

1. **Imitation (Stage A).** The network learns to copy the tuned strategy bots. The games are generated in Rust during training, so no dataset is stored. Each sample gets a random board symmetry (12 rotations and reflections).

   ```bash
   python -m colonist_rl.train.imitation --chunks 40 --games-per-chunk 1000
   ```

2. **PPO league (Stage B).** Masked PPO with a critic that can see hidden cards. A KL penalty keeps the policy near the imitation policy at the start and decreases to 0. A small VP reward decreases to 0 by 30% of the run. The opponents are: the policy itself (50%), old snapshots chosen by difficulty (25%), and the fixed Rust bots (25%). A new model becomes "best" only when it wins more than 50% of 2,000 duplicate-board games against the old best model, with 95% confidence.

   ```bash
   python -m colonist_rl.train.ppo --init runs/imitation/model.pt --updates 60 --refit-value
   ```

3. **Value refit (Stage C).** The `--refit-value` option fits the win-chance head again on games of the final policy. The output is `runs/ppo/final.pt`.

Use TensorBoard to monitor a run: `tensorboard --logdir runs`.

### Results of the first run

The first run used one M3 Max laptop. The imitation run had 40,000 bot games. The PPO run had 60 updates, with about 6 million learner decisions in 70 minutes. In a 4-player game, 25% is break-even.

| Stage | Opponents | Win rate | Games |
|---|---|---|---|
| Imitation | 3 Easy bots | 92.7% (95% CI 91.5 to 93.8) | 2,048 |
| Imitation | 3 tuned strategy bots | 26.5% (95% CI 24.6 to 28.5) | 2,048 |
| PPO, final | 3 tuned strategy bots | 44.7% (95% CI 42.6 to 46.9) | 2,048 |

The PPO model passed 5 of 6 promotion gates. At update 10, it won 59.4% of the head-to-head games against the imitation model. The gate at update 60 did not pass (50.5%), so the gain had become small. `runs/ppo/train_log.json` has the full log. A longer run, or a larger network, is the next step.

The Hard tier then played 2,048 duplicate-board games against 3 copies of each opponent (`reports/hard_gate.json`). The gate passes when the lower end of the 95% interval is above 25%.

| Opponent | Win rate | Gate |
|---|---|---|
| Easy | 96.7% (95% CI 95.8 to 97.4) | pass |
| Balanced | 38.7% (95% CI 36.6 to 40.8) | pass |
| OwsPlus | 43.9% (95% CI 41.8 to 46.1) | pass |
| DevCardRush | 62.8% (95% CI 60.7 to 64.9) | pass |
| CityEngine | 55.9% (95% CI 53.7 to 58.0) | pass |
| RoadBuilder | 62.8% (95% CI 60.7 to 64.9) | pass |
| PortMaster | 41.7% (95% CI 39.5 to 43.8) | pass |
| BoardAdaptive | 43.6% (95% CI 41.4 to 45.7) | pass |

The engine benchmark (`reports/bench.json`) ran 20,000 random games at 11,602 games/s. The target is 10,000 games/s.

## After RL (E6)

```bash
python -m colonist_rl.eval.e6 --model models/hard.pt --boards 500
```

The Hard agent played 2,000 games against 3 Medium bots and won 38.6% (95% CI 36.4 to 40.7). Full tables are in `reports/e6_report.md`.

- The agent started with an ore+wheat-heavy opening in 64.2% of games. Those games won 40.5%. Wood+brick-heavy starts won 31.2%.
- A start with no wheat won 23.0%. A start with no ore won 27.3%.
- Games that ended with 3 or more knights, or with Largest Army, won 55.3%. The agent held Largest Army in 44.9% of games.

### Network

The network is a graph network on the fixed board (19 tiles, 54 corners, 72 edges). It has 4 message-passing layers of width 96, with about 1.3 million parameters. Messages use small dense adjacency matrices. This is fast on Apple MPS and exports to ONNX as plain matrix products. The network has 3 outputs:

- the policy over 239 actions, with illegal actions masked;
- the win chance of each seat, from public information only;
- a critic value that also uses hidden cards. Only training uses this output.

## NPC tiers

| Tier | Engine |
|---|---|
| Easy | Greedy bot with random noise. |
| Medium | Tuned Balanced bot (`params/tuned/tiers.json`). |
| Hard | Trained network, best move by policy. |
| Grandmaster | Hard network plus look-ahead. For the top 6 moves, the Rust engine samples 24 hidden states that agree with what the player has seen, plays to the player's next turn, and scores the result with the win-chance head. Time limit: 500 ms. |

To compare the tiers:

```bash
python -m colonist_rl.eval.search --spec Grandmaster,Hard,Hard,Hard --boards 500 --out reports/grandmaster_eval.json
```

Results for the first model (`reports/grandmaster_eval.json`). Each board is played 4 times with the seats rotated:

| Tier | Opponents | Games | Win rate |
|---|---|---|---|
| Hard | 3 Medium | 200 | 41.5% |
| Grandmaster | 3 Medium | 200 | 60.0% |
| Grandmaster | 3 Hard | 2,000 | 38.4% (95% CI 36.3 to 40.6) |

The Grandmaster gate passes: the lower end of the interval is above 25%.

A Grandmaster move takes about 100 to 200 ms on the laptop.

## Web UI

```bash
uvicorn colonist_rl.server.app:app --port 8000
cd web && npm run dev
```

Open the address that Vite shows. Select a tier or "Human" for each seat, then select **Start**. The UI shows these items:

- the board, with the legal moves marked;
- a player-trade panel to build offers, answer incoming offers (accept / reject / counter), and confirm a partner;
- the win chance of each seat, from the value network, as a bar and as a graph over the game. When a human plays, the estimate uses only the information that the human can see;
- the top 3 moves of the network (you can turn this off);
- the look-ahead result for each Grandmaster move;
- the replay viewer for finished games (stored in `runs/replays/`).

The server uses the first model it finds in this order: `models/hard.pt`, `runs/ppo/final.pt`, `runs/ppo/best.pt`, `runs/imitation/model.pt`. The environment variable `COLONIST_HARD_MODEL` sets a different path. To serve the built UI from the server, run `npm run build` in `web/`.

## ONNX export

```bash
python -m colonist_rl.export_onnx --model runs/ppo/final.pt --out models/hard.onnx
cd web && npm run onnx-parity
```

The export command compares onnxruntime with PyTorch. The `onnx-parity` script compares onnxruntime-node with the same reference outputs. Both checks must have a maximum difference below 1e-4, and the best legal move must agree on all samples.

## Catanatron benchmark

```bash
python -m colonist_rl.eval.catanatron_adapter --model runs/ppo/final.pt --games 400
```

The agent plays inside Catanatron games against 3 bots of one type: WeightedRandom, ValueFunction, or AlphaBeta. A copy of each game runs in this engine and receives the Catanatron action log. The two engines have small rule differences (for example, the bank-shortage rule). When the hands or the bank differ, the copy takes the Catanatron values. The report counts these corrections. If the copy cannot continue, the agent plays random moves for the rest of that game, and the report counts the game as "desync". The results go to `reports/catanatron_benchmark.json`.

Results for the first model (Hard tier, without look-ahead). The agent plays 1 seat against 3 Catanatron bots, and 25% is break-even:

| Opponents | Games | Win rate | 95% CI | Desync games |
|---|---|---|---|---|
| 3 WeightedRandom | 400 | 100% | 99.0 to 100 | 0 |
| 3 ValueFunction | 400 | 65.8% | 61.0 to 70.2 | 2 |
| 3 AlphaBeta | 200 | 62.5% | 55.6 to 68.9 | 2 |

These numbers do not include the Grandmaster look-ahead. Catanatron rules are not the same as Colonist rules in all details, so use these results only as an approximate comparison.

## 43k Colonist games

The dataset is not in this repository. Put the JSON files in `data/games/`, then run:

```bash
python -m colonist_rl.data.dataset_43k --games data/games
```

The validator replays each game through the rules engine. It accepts a game only when every action is legal, the winner agrees, and the winner's VP agrees. It writes `reports/dataset_43k_report.md`, and it writes samples from the view of the acting player to `data/43k_samples.npz`. `imitation.py` uses that file when it is present.

The public README of the dataset does not give the full schema. All assumptions about key names and enums are in `SCHEMA` in `python/colonist_rl/data/colonist_format.py`. The coordinate convention is not assumed: the validator tries each supported convention on the first games and uses the one that replays the most games. The tests use synthetic games in the assumed format. The validator has not been run on the real files yet. If the report shows many `schema` rejections, change `SCHEMA` first.

## Limits

- Domestic trades use engine actions above the 239-action policy head. The Hard / Grandmaster network never proposes trades; when only trade replies are legal, those seats use the heuristic bot. Retrain the policy with trade actions in the head if you want the network to trade on its own.
- The Grandmaster look-ahead uses the Medium bot to finish turns, not the network.
- The training runs in this repository are short runs on one laptop. Longer runs will give a stronger agent.
- Training `VecEnv` games keep `player_trade` off so the imitation / PPO masks stay inside the 239 policy actions.
