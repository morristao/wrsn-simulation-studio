"""LP-BTS networks: graph proposal policy pi_theta and value critic V_phi.

Both networks share one sensor-graph encoder (edge-conditioned message passing
over a directed kNN graph, k=12, followed by one four-head self-attention
layer, width 64, no normalisation, no dropout).

* ``ProposalPolicy`` scores a variable-size candidate universe with a single
  shared scorer, so it is permutation-equivariant in the candidates and has no
  fixed output head: the same checkpoint applies to any number of stops.
  Candidate score = MLP over [candidate features, global max-pool of the
  candidate->sensor relation, masked local max-pool over in-range sensors
  (a learned null vector when no sensor is in range), graph summary].
* ``ValueCritic`` maps a state to a value in [0, 1] (sigmoid output); it is
  trained to regress the episode's terminal survival.

``build_features`` computes every input from the present state only (no
labels, no heuristic scores). Normalisers correspond to the canonical regime
(1000 m field, 150 J battery, 30 m charging radius).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

# Canonical-regime normalisers (see simulator/config.py).
FIELD = 1000.0
BATTERY = 150.0
RANGE = 30.0
SIM_TIME = 20000.0
CHARGER_MAX = 10000.0
TTD_NORM = 5000.0
KNN_EDGES = 12

SENSOR_DIM = 9
EDGE_DIM = 5
CAND_DIM = 6
CAND_SENSOR_DIM = 5
GLOBAL_DIM = 6


def build_features(state, candidate_xy=None, device=None):
    """Present-state features. Reconstructs TTD and all relations here; copies
    no labels and no heuristic score."""
    pos = np.asarray(state.sensor_positions, dtype=np.float32)
    energy = np.asarray(state.sensor_energies, dtype=np.float32)
    maximum = np.maximum(np.asarray(state.sensor_max_energies, dtype=np.float32), 1e-6)
    alive = np.asarray(state.sensor_alive, dtype=bool)
    rates = np.asarray(state.metadata.get("sensor_consumption_rates", ()), dtype=np.float32)
    if len(rates) != len(pos):
        rates = np.full(len(pos), float(state.sensor_consumption_rate or 0.0), dtype=np.float32)
    charger = np.asarray(state.charger_position, dtype=np.float32)
    n = len(pos)
    normalized = energy / maximum
    deficit = 1.0 - normalized
    ttd = np.divide(energy, np.maximum(rates, 1e-9), out=np.full_like(energy, 1e9), where=rates > 0)
    cd = np.linalg.norm(pos - charger, axis=1)
    sensor = np.stack((pos[:, 0] / FIELD, pos[:, 1] / FIELD, normalized, maximum / BATTERY,
                       rates * 1000.0, np.clip(ttd / TTD_NORM, 0, 10),
                       alive.astype(np.float32), cd / FIELD,
                       np.arange(n, dtype=np.float32) / max(1, n - 1)), 1)
    # kNN graph rather than the dense n^2 edge list: at n=250 dense is 62,500
    # edges per forward. Same message-passing semantics, bounded degree.
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    k = min(KNN_EDGES, n - 1)
    dst = np.argpartition(d2, k - 1, axis=1)[:, :k]
    src = np.repeat(np.arange(n), k)
    dst = dst.reshape(-1)
    delta = pos[dst] - pos[src]
    dist = np.linalg.norm(delta, axis=1)
    edge = np.stack((delta[:, 0] / FIELD, delta[:, 1] / FIELD, dist / FIELD,
                     (dist <= RANGE).astype(np.float32), (rates[src] - rates[dst]) * 1000.0), 1)
    t0 = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
    glob0 = np.asarray((float(state.current_time) / SIM_TIME,
                        charger[0] / FIELD, charger[1] / FIELD,
                        float(state.charger_energy) / max(float(state.charger_max_energy), 1e-6),
                        float(normalized[alive].mean()) if alive.any() else 0.0,
                        float(alive.sum()) / max(1, n)), np.float32)
    if candidate_xy is None:
        # Critic path: the encoder and value head never read candidate tensors,
        # so building the dense (M, N, 5) relation for them would be pure waste.
        return {"sensor": t0(sensor), "edge_index": t0(np.stack((src, dst)), torch.long),
                "edge": t0(edge), "global_state": t0(glob0)}
    coords = np.asarray(candidate_xy, dtype=np.float32).reshape(-1, 2)
    csd = np.linalg.norm(coords[:, None, :] - pos[None, :, :], axis=2)
    in_range = (csd <= RANGE) & alive[None, :]
    cand = np.stack((coords[:, 0] / FIELD, coords[:, 1] / FIELD,
                     np.linalg.norm(coords - charger, axis=1) / FIELD,
                     in_range.sum(1) / max(1, n), (in_range.sum(1) > 0).astype(np.float32),
                     (in_range * deficit[None, :]).sum(1) / max(1, n)), 1)
    rel = (pos[None, :, :] - coords[:, None, :]) / FIELD
    cs = np.concatenate((rel, in_range[:, :, None].astype(np.float32),
                         csd[:, :, None] / FIELD,
                         np.broadcast_to(deficit, (len(coords), n))[:, :, None]), -1)
    glob = np.asarray((float(state.current_time) / SIM_TIME,
                       charger[0] / FIELD, charger[1] / FIELD,
                       float(state.charger_energy) / max(float(state.charger_max_energy), 1e-6),
                       float(normalized[alive].mean()) if alive.any() else 0.0,
                       float(alive.sum()) / max(1, n)), np.float32)
    t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
    return {"sensor": t(sensor), "edge_index": t(np.stack((src, dst)), torch.long), "edge": t(edge),
            "candidate": t(cand), "candidate_sensor": t(cs), "global_state": t(glob),
            "candidate_sensor_mask": t(in_range, torch.bool)}


def build_candidate_features(state, candidate_xy, device=None):
    """Candidate-only tensors for a state that has already been encoded.

    Unlike :func:`build_features`, this deliberately skips construction of the
    sensor kNN graph.  It supports lazy policy expansion in the unified model:
    encode the leaf once for its value, then build these tensors only if MCTS
    later revisits and expands that leaf.
    """
    pos = np.asarray(state.sensor_positions, dtype=np.float32)
    energy = np.asarray(state.sensor_energies, dtype=np.float32)
    maximum = np.maximum(np.asarray(state.sensor_max_energies, dtype=np.float32), 1e-6)
    alive = np.asarray(state.sensor_alive, dtype=bool)
    charger = np.asarray(state.charger_position, dtype=np.float32)
    n = len(pos)
    deficit = 1.0 - energy / maximum
    coords = np.asarray(candidate_xy, dtype=np.float32).reshape(-1, 2)
    csd = np.linalg.norm(coords[:, None, :] - pos[None, :, :], axis=2)
    in_range = (csd <= RANGE) & alive[None, :]
    candidate = np.stack((
        coords[:, 0] / FIELD,
        coords[:, 1] / FIELD,
        np.linalg.norm(coords - charger, axis=1) / FIELD,
        in_range.sum(1) / max(1, n),
        (in_range.sum(1) > 0).astype(np.float32),
        (in_range * deficit[None, :]).sum(1) / max(1, n),
    ), 1)
    relation = (pos[None, :, :] - coords[:, None, :]) / FIELD
    candidate_sensor = np.concatenate((
        relation,
        in_range[:, :, None].astype(np.float32),
        csd[:, :, None] / FIELD,
        np.broadcast_to(deficit, (len(coords), n))[:, :, None],
    ), -1)
    tensor = lambda value, dtype=torch.float32: torch.as_tensor(
        value, dtype=dtype, device=device
    )
    return {
        "candidate": tensor(candidate),
        "candidate_sensor": tensor(candidate_sensor),
        "candidate_sensor_mask": tensor(in_range, torch.bool),
    }


class _Encoder(nn.Module):
    def __init__(self, width=64, heads=4):
        super().__init__()
        self.sensor = nn.Linear(SENSOR_DIM, width)
        self.edge = nn.Linear(EDGE_DIM, width)
        self.local = nn.Linear(width, width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.global_ = nn.Linear(GLOBAL_DIM, width)

    def forward(self, b):
        s = self.sensor(b["sensor"])
        src, dst = b["edge_index"]
        msg = torch.zeros_like(s)
        msg.index_add_(0, dst, torch.tanh(s[src] + self.edge(b["edge"])))
        s = s + torch.tanh(self.local(msg / max(1, s.shape[0] - 1)))
        att, _ = self.attn(s[None], s[None], s[None])
        s = s + att[0]
        g = s.mean(0) + self.global_(b["global_state"])
        return s, g


class ProposalPolicy(nn.Module):
    """One logit per candidate, shared scorer, permutation-equivariant."""

    def __init__(self, width=64, heads=4, zero_init=True):
        super().__init__()
        self.enc = _Encoder(width, heads)
        self.cand = nn.Linear(CAND_DIM, width)
        self.cs = nn.Linear(CAND_SENSOR_DIM, width)
        self.null = nn.Parameter(torch.zeros(width))
        self.head = nn.Sequential(nn.Linear(width * 4, width), nn.ReLU(), nn.Linear(width, 1))
        if zero_init:
            # identical logits for every candidate => uniform initial proposal
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def logits(self, b, chunk=256):
        s, g = self.enc(b)
        out = []
        M = b["candidate"].shape[0]
        for i in range(0, M, chunk):
            sl = slice(i, min(i + chunk, M))
            rel = s[None] + self.cs(b["candidate_sensor"][sl])
            m = b["candidate_sensor_mask"][sl]
            glob_cross = rel.max(1).values
            local_max = rel.masked_fill(~m[:, :, None], -1e9).max(1).values
            support = m.any(1)
            local = torch.where(support[:, None], local_max, self.null.expand_as(local_max))
            c = self.cand(b["candidate"][sl])
            out.append(self.head(torch.cat(
                (c, glob_cross, local, g.expand(c.shape[0], -1)), 1)).squeeze(-1))
        return torch.cat(out, 0)

    def forward(self, b):
        return self.logits(b)


class ValueCritic(nn.Module):
    """V_phi(s) in [0,1]: predicted terminal survival from state s.
    Sigmoid output, so the range is structural."""

    def __init__(self, width=64, heads=4):
        super().__init__()
        self.enc = _Encoder(width, heads)
        self.head = nn.Sequential(nn.Linear(width * 2, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, b):
        s, g = self.enc(b)
        h = torch.cat((s.mean(0), g), 0)
        return torch.sigmoid(self.head(h)).squeeze(-1)
