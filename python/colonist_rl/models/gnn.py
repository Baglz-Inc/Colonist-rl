"""Board-structured GNN over the fixed Catan graph (19 tiles, 54 vertices, 72 edges).

The graph never changes, so message passing is a product with small dense adjacency matrices.
This is fast on MPS and exports to ONNX as plain MatMul ops.

The policy covers `POLICY_ACTIONS` (= `NUM_TOTAL_ACTIONS`, 267), including domestic trades.
Checkpoints trained on the old 239-action / 114-global layout warm-start via `load()`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from colonist_rl import catan_engine as ce

C = ce.constants()
TOPO = ce.topology_arrays()
NUM_ACTIONS = C["NUM_ACTIONS"]
POLICY_ACTIONS = C.get("POLICY_ACTIONS", C["NUM_TOTAL_ACTIONS"])
N_T, N_V, N_E = C["NUM_TILES"], C["NUM_VERTICES"], C["NUM_EDGES"]
N_OTHER = POLICY_ACTIONS - C["A_STEAL"]
LEGACY_GLOBAL_F = C.get("GLOBAL_BASE_F", 114)
LEGACY_OTHER = NUM_ACTIONS - C["A_STEAL"]


def _adjacency(rows, n_cols: int, normalize: bool = True) -> torch.Tensor:
    """Dense [len(rows), n_cols] matrix from padded index lists (-1 = no entry)."""
    idx = np.asarray(rows)
    a = torch.zeros(idx.shape[0], n_cols)
    for i, row in enumerate(idx):
        for j in row:
            if j >= 0:
                a[i, j] += 1.0
    if normalize:
        a = a / a.sum(1, keepdim=True).clamp(min=1.0)
    return a


class MLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or d_out
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))

    def forward(self, x):
        return self.net(x)


class MPLayer(nn.Module):
    def __init__(self, h: int, expand: int = 1):
        super().__init__()
        self.nv, self.nt, self.ne, self.ng = (nn.LayerNorm(h) for _ in range(4))
        self.v_mlp = MLP(5 * h, h, expand * h)
        self.t_mlp = MLP(3 * h, h, expand * h)
        self.e_mlp = MLP(4 * h, h, expand * h)
        self.g_mlp = MLP(4 * h, h, 2 * h)

    def forward(self, t, v, e, g, topo: "TopoBuffers"):
        tn, vn, en, gn = self.nt(t), self.nv(v), self.ne(e), self.ng(g)
        v_in = torch.cat(
            [vn, torch.matmul(topo.vv, vn), torch.matmul(topo.vt, tn), torch.matmul(topo.ve, en), gn[:, None].expand(-1, N_V, -1)],
            -1,
        )
        t_in = torch.cat([tn, torch.matmul(topo.tv, vn), gn[:, None].expand(-1, N_T, -1)], -1)
        e_in = torch.cat([en, torch.matmul(topo.ev, vn), torch.matmul(topo.et, tn), gn[:, None].expand(-1, N_E, -1)], -1)
        g_in = torch.cat([gn, vn.mean(1), tn.mean(1), en.mean(1)], -1)
        return t + self.t_mlp(t_in), v + self.v_mlp(v_in), e + self.e_mlp(e_in), g + self.g_mlp(g_in)


class TopoBuffers(nn.Module):
    """Fixed board graph as dense mean-aggregation matrices."""

    def __init__(self):
        super().__init__()
        self.register_buffer("vv", _adjacency(TOPO["vertex_neighbors"], N_V), persistent=False)
        self.register_buffer("vt", _adjacency(TOPO["vertex_tiles"], N_T), persistent=False)
        self.register_buffer("ve", _adjacency(TOPO["vertex_edges"], N_E), persistent=False)
        self.register_buffer("tv", _adjacency(TOPO["tile_vertices"], N_V), persistent=False)
        self.register_buffer("ev", _adjacency(TOPO["edge_vertices"], N_V, normalize=False), persistent=False)
        self.register_buffer("et", _adjacency(TOPO["edge_tiles"], N_T), persistent=False)


class CatanNet(nn.Module):
    """Policy over all legal actions (including domestic trades), public win head, privileged critic."""

    def __init__(self, hidden: int = 96, layers: int = 4, expand: int = 1):
        super().__init__()
        h = hidden
        self.config = {"hidden": hidden, "layers": layers, "expand": expand, "policy_actions": POLICY_ACTIONS, "global_f": C["GLOBAL_F"]}
        self.topo = TopoBuffers()
        self.tile_in = nn.Linear(C["TILE_F"], h)
        self.vert_in = nn.Linear(C["VERTEX_F"], h)
        self.edge_in = nn.Linear(C["EDGE_F"], h)
        self.glob_in = MLP(C["GLOBAL_F"], h, 2 * h)
        self.layers = nn.ModuleList(MPLayer(h, expand) for _ in range(layers))
        self.out_norm_v, self.out_norm_t, self.out_norm_e, self.out_norm_g = (nn.LayerNorm(h) for _ in range(4))
        self.settle_head = MLP(2 * h, 1, h)
        self.city_head = MLP(2 * h, 1, h)
        self.road_head = MLP(2 * h, 1, h)
        self.robber_head = MLP(2 * h, 1, h)
        self.other_head = MLP(4 * h, N_OTHER, 2 * h)
        self.value_head = MLP(4 * h, 4, h)
        self.priv_in = MLP(C["PRIV_F"], h, 2 * h)
        self.critic_head = MLP(5 * h, 1, 2 * h)

    def trunk(self, tiles, verts, edges, glob):
        t = self.tile_in(tiles)
        v = self.vert_in(verts)
        e = self.edge_in(edges)
        g = self.glob_in(glob)
        for layer in self.layers:
            t, v, e, g = layer(t, v, e, g, self.topo)
        t, v, e, g = self.out_norm_t(t), self.out_norm_v(v), self.out_norm_e(e), self.out_norm_g(g)
        pooled = torch.cat([g, v.mean(1), t.mean(1), e.mean(1)], -1)
        return t, v, e, g, pooled

    def forward(self, tiles, verts, edges, glob, priv=None):
        t, v, e, g, pooled = self.trunk(tiles, verts, edges, glob)
        gv = g[:, None].expand(-1, N_V, -1)
        logits = torch.cat(
            [
                self.settle_head(torch.cat([v, gv], -1)).squeeze(-1),
                self.city_head(torch.cat([v, gv], -1)).squeeze(-1),
                self.road_head(torch.cat([e, g[:, None].expand(-1, N_E, -1)], -1)).squeeze(-1),
                self.robber_head(torch.cat([t, g[:, None].expand(-1, N_T, -1)], -1)).squeeze(-1),
                self.other_head(pooled),
            ],
            -1,
        )
        value_logits = self.value_head(pooled)
        critic = None
        if priv is not None:
            critic = self.critic_head(torch.cat([pooled, self.priv_in(priv)], -1)).squeeze(-1)
        return logits, value_logits, critic


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -1e9)


def to_tensors(batch: dict, device, idx=None) -> dict:
    keys = ["tiles", "verts", "edges", "glob", "priv", "mask"]
    out = {}
    for k in keys:
        x = batch[k] if idx is None else batch[k][idx]
        out[k] = torch.as_tensor(x, device=device)
    return out


def save(model: CatanNet, path, extra: dict | None = None):
    torch.save({"config": model.config, "state": model.state_dict(), **(extra or {})}, path)


def _widen_linear(old: torch.Tensor, new_rows: int | None = None, new_cols: int | None = None) -> torch.Tensor:
    """Copy `old` into a larger matrix; new cells stay at the target tensor's init (caller fills)."""
    r = new_rows or old.shape[0]
    c = new_cols or old.shape[1]
    out = old.new_zeros(r, c)
    out[: old.shape[0], : old.shape[1]] = old
    return out


def _warmstart_state(model: CatanNet, state: dict) -> dict:
    """Map a legacy 239-action / 114-global checkpoint onto the trade-aware net."""
    out = dict(state)
    # glob_in: MLP first Linear may be smaller (114 → GLOBAL_F).
    for key in list(out):
        if key.startswith("glob_in.net.0.") and key in model.state_dict():
            tgt = model.state_dict()[key]
            src = out[key]
            if src.shape != tgt.shape:
                if src.ndim == 2 and src.shape[0] == tgt.shape[0] and src.shape[1] < tgt.shape[1]:
                    # weight [h, in]: pad input features with zeros (trade block starts inactive)
                    padded = tgt.clone()
                    padded.zero_()
                    padded[:, : src.shape[1]] = src
                    out[key] = padded
                elif src.ndim == 1 and src.shape == tgt.shape:
                    out[key] = src
                else:
                    # bias or unexpected — keep target init
                    out.pop(key)
        if key.startswith("other_head.net.2.") and key in model.state_dict():
            tgt = model.state_dict()[key]
            src = out[key]
            if src.shape != tgt.shape and src.ndim == 2 and src.shape[1] == tgt.shape[1] and src.shape[0] < tgt.shape[0]:
                # weight [out, in]: pad new trade action rows with small noise
                padded = tgt.clone()
                nn.init.zeros_(padded)
                padded[: src.shape[0]] = src
                # tiny noise on new rows so softmax is not exactly uniform-zero
                padded[src.shape[0] :] = 1e-3 * torch.randn_like(padded[src.shape[0] :])
                out[key] = padded
            elif src.shape != tgt.shape and src.ndim == 1 and src.shape[0] < tgt.shape[0]:
                padded = tgt.clone()
                padded.zero_()
                padded[: src.shape[0]] = src
                out[key] = padded
            elif src.shape != tgt.shape:
                out.pop(key)
    # Drop unexpected keys from older/newer layouts.
    model_keys = set(model.state_dict())
    return {k: v for k, v in out.items() if k in model_keys and model.state_dict()[k].shape == v.shape}


def load(path, device="cpu") -> CatanNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = {k: v for k, v in ck.get("config", {}).items() if k in ("hidden", "layers", "expand")}
    m = CatanNet(**cfg)
    state = ck["state"]
    try:
        m.load_state_dict(state, strict=True)
    except RuntimeError:
        warmed = _warmstart_state(m, state)
        missing, unexpected = m.load_state_dict(warmed, strict=False)
        # Missing keys keep random init (new trade rows / trade glob columns already handled).
        _ = missing, unexpected
    return m.to(device)
