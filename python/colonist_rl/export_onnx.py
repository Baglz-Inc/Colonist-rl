"""Export the policy and value heads to ONNX and write a parity fixture.

    python -m colonist_rl.export_onnx --model runs/ppo/final.pt --out models/hard.onnx

Inputs: tiles [B,19,8], verts [B,54,22], edges [B,72,5], glob [B,GLOBAL_F] (float32, seat-relative;
GLOBAL_F includes a domestic-trade block).
Outputs: logits [B,POLICY_ACTIONS] (unmasked; apply the legal mask before softmax; includes domestic
trades), value [B,4] (win-probability logits for the acting seat, then the next 3 seats in turn order).
The fixture holds real observations and the PyTorch outputs, for the onnxruntime-node test in web/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from colonist_rl import catan_engine as ce
from colonist_rl.models import gnn

INPUTS = ["tiles", "verts", "edges", "glob"]


class Exportable(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, tiles, verts, edges, glob):
        logits, value, _ = self.net(tiles, verts, edges, glob)
        return logits, value


def export(model_path: str, out: str, fixture: str, n: int = 16, tol: float = 1e-4) -> dict:
    net = gnn.load(model_path, "cpu").eval()
    mod = Exportable(net).eval()
    d = ce.generate_bot_games(2, ["Balanced"], 123, np.array([[0, 0, 0, 0]]))
    idx = np.linspace(0, len(d["action"]) - 1, n).astype(int)
    x = {k: torch.as_tensor(d[k][idx]) for k in INPUTS}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    batch = torch.export.Dim("batch", min=1, max=65536)
    torch.onnx.export(
        mod,
        tuple(x[k] for k in INPUTS),
        out,
        input_names=INPUTS,
        output_names=["logits", "value"],
        dynamic_shapes={k: {0: batch} for k in INPUTS},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    with torch.no_grad():
        ref_logits, ref_value = mod(*(x[k] for k in INPUTS))
    import onnxruntime as ort

    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    got_logits, got_value = sess.run(None, {k: x[k].numpy() for k in INPUTS})
    diff = max(float(np.abs(got_logits - ref_logits.numpy()).max()), float(np.abs(got_value - ref_value.numpy()).max()))
    fx = {
        "inputs": {k: {"shape": list(x[k].shape), "data": x[k].numpy().ravel().tolist()} for k in INPUTS},
        "mask": d["mask"][idx].astype(np.uint8).ravel().tolist(),
        "logits": ref_logits.numpy().ravel().tolist(),
        "value": ref_value.numpy().ravel().tolist(),
        "tolerance": tol,
    }
    Path(fixture).write_text(json.dumps(fx))
    res = {"onnx": out, "python_onnxruntime_max_abs_diff": diff, "pass": diff < tol, "fixture": fixture, "samples": n}
    print(json.dumps(res, indent=2))
    if diff >= tol:
        raise SystemExit("ONNX parity failed")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo/final.pt")
    ap.add_argument("--out", default="models/hard.onnx")
    ap.add_argument("--fixture", default="models/onnx_fixture.json")
    args = ap.parse_args(argv)
    export(args.model, args.out, args.fixture)


if __name__ == "__main__":
    main()
