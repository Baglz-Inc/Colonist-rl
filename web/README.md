# Colonist RL web UI

React 19 + TypeScript + Vite client for the Colonist RL server.

Talks to the FastAPI backend over `/api/*` and `/ws/game` (proxied in `vite.config.ts` during `npm run dev`).

## Scripts

```bash
npm install
npm run dev      # http://localhost:5173 with API proxy to :8000
npm run build    # production bundle in dist/
npm run lint
npm run onnx-parity   # needs models/hard.onnx and a fixture from export_onnx
```

Start the server first (from the repo root, with the venv active):

```bash
uvicorn colonist_rl.server.app:app --port 8000
```

## What it shows

- Hex board with legal moves marked
- Player trade panel (propose, respond, counter, confirm)
- Win-chance bar and graph from the value network
- Optional top-3 policy hints and Grandmaster search info
- Replay viewer for finished games

See the root [README](../README.md) for rules, bots, and training.
