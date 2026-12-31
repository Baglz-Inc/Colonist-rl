"""The 12 rotations and reflections of the hex board as permutations of observations and actions."""

from __future__ import annotations

import numpy as np
import torch

from colonist_rl import catan_engine as ce

C = ce.constants()
T = ce.topology_arrays()
POLICY_ACTIONS = C.get("POLICY_ACTIONS", C["NUM_TOTAL_ACTIONS"])


def _action_perm(k: int) -> np.ndarray:
    """perm[old_action] = new_action for symmetry k.

    Domestic trade actions have no board geometry, so they stay fixed.
    """
    perm = np.arange(POLICY_ACTIONS)
    sv, se, st = T["sym_vertex"][k], T["sym_edge"][k], T["sym_tile"][k]
    for v in range(C["NUM_VERTICES"]):
        perm[C["A_SETTLE"] + v] = C["A_SETTLE"] + sv[v]
        perm[C["A_CITY"] + v] = C["A_CITY"] + sv[v]
    for e in range(C["NUM_EDGES"]):
        perm[C["A_ROAD"] + e] = C["A_ROAD"] + se[e]
    for t in range(C["NUM_TILES"]):
        perm[C["A_ROBBER"] + t] = C["A_ROBBER"] + st[t]
    return perm


class Symmetries:
    def __init__(self, device):
        n = T["sym_tile"].shape[0]
        self.n = n
        inv = lambda p: np.argsort(p)
        self.tile_inv = torch.as_tensor(np.stack([inv(T["sym_tile"][k]) for k in range(n)]), device=device)
        self.vert_inv = torch.as_tensor(np.stack([inv(T["sym_vertex"][k]) for k in range(n)]), device=device)
        self.edge_inv = torch.as_tensor(np.stack([inv(T["sym_edge"][k]) for k in range(n)]), device=device)
        perms = np.stack([_action_perm(k) for k in range(n)])
        self.act = torch.as_tensor(perms, device=device)
        self.act_inv = torch.as_tensor(np.stack([inv(p) for p in perms]), device=device)

    def apply(self, k: int, b: dict, actions: torch.Tensor | None = None):
        """Return a transformed copy of batch `b` (and actions) under symmetry k."""
        if k == 0:
            return b, actions
        out = dict(b)
        out["tiles"] = b["tiles"][:, self.tile_inv[k]]
        out["verts"] = b["verts"][:, self.vert_inv[k]]
        out["edges"] = b["edges"][:, self.edge_inv[k]]
        out["mask"] = b["mask"][:, self.act_inv[k]]
        if actions is not None:
            actions = self.act[k][actions]
        return out, actions
