"""Board-structured GNN over the fixed Catan graph (19 tiles, 54 vertices, 72 edges).

The graph never changes, so message passing is a product with small dense adjacency matrices.
This is fast on MPS and exports to ONNX as plain MatMul ops.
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
N_T, N_V, N_E = C["NUM_TILES"], C["NUM_VERTICES"], C["NUM_EDGES"]
N_OTHER = NUM_ACTIONS - C["A_STEAL"]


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
    """Policy over 239 actions, public 4-seat win-probability head, and a privileged critic."""

    def __init__(self, hidden: int = 96, layers: int = 4, expand: int = 1):
        super().__init__()
        h = hidden
        self.config = {"hidden": hidden, "layers": layers, "expand": expand}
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


def load(path, device="cpu") -> CatanNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CatanNet(**ck["config"])
    m.load_state_dict(ck["state"])
    return m.to(device)
