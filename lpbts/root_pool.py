"""Opt-in root-only candidate selection; no node-local random proposals.

The shortlist contains physical positions, not frozen recipient assignments.
Release search traversal, critic, edge accounting and simulator stay unchanged.
"""
from __future__ import annotations

from dataclasses import replace
import time

import numpy as np
import torch
from torch import nn

from mcts.az_region_search_env import RegionPlanningAction, recompute_recipients
from . import model as M
from .candidate_experiment import tree_diagnostics
from .search import LPBTSPlanner
from .strategy import LPBTSStrategy


FEATURE_SCHEMA = "root_pool_aggregate_v1"
FEATURE_NAMES = (
    "x", "y", "travel", "base_distance", "recipient_fraction", "mean_energy_ratio",
    "min_energy_ratio", "mean_deficit_ratio", "min_ttd", "mean_ttd",
    "critical_fraction", "mean_rate", "max_recipient_distance", "mean_recipient_distance",
    "time", "remaining_time", "charger_energy_ratio", "alive_fraction",
)


def selector_features(state, candidates):
    """Cheap root features; O(M*N) geometry, O(M) learned scoring, no graph net.

    Uses the state's actual radius/effective rates. Fixed scales match the
    canonical regime, without treating root recipient snapshots as authority.
    """
    pos = np.asarray(state.sensor_positions, dtype=np.float64)
    live = np.asarray(state.sensor_alive, dtype=bool)
    energy = np.asarray(state.sensor_energies, dtype=np.float64)
    maximum = np.maximum(np.asarray(state.sensor_max_energies), 1e-9)
    ratio = np.clip(energy / maximum, 0, 1)
    rates = np.asarray(state.metadata.get("sensor_consumption_rates", ()), dtype=float)
    if rates.shape != energy.shape:
        rates = np.full_like(energy, float(state.sensor_consumption_rate or 0))
    ttd = np.clip(energy / np.maximum(rates, 1e-9) / 5000, 0, 10)
    n = max(1, len(pos))
    rows = []
    for c in candidates:
        xy = np.asarray(c.position)
        distances = np.linalg.norm(pos - xy, axis=1)
        mask = live & (distances <= state.charging_range)
        count = int(mask.sum())
        if not count:
            raise ValueError("root candidate has no live recipients")
        rows.append((xy[0] / 1000, xy[1] / 1000,
            np.linalg.norm(xy - state.charger_position) / 1000,
            np.linalg.norm(xy - (state.base_position or state.charger_position)) / 1000,
            count / n, ratio[mask].mean(), ratio[mask].min(), (1 - ratio[mask]).mean(),
            ttd[mask].min(), ttd[mask].mean(), (ratio[mask] < .25).mean(),
            rates[mask].mean() * 1000, distances[mask].max() / 30,
            distances[mask].mean() / 30, state.current_time / 20000,
            max(0, state.end_time - state.current_time) / 20000,
            state.charger_energy / max(state.charger_max_energy, 1e-9), live.sum() / n))
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))


class CandidateSelector(nn.Module):
    """Shared scorer with mean/max set context; equivariant, no M x M attention.

    Multi-label usefulness logits, NOT a next-action softmax. A checkpoint must
    be trained on explicit labels before using LearnedSelector in an experiment.
    """
    def __init__(self, width=32):
        super().__init__()
        self.width = int(width)
        self.encode = nn.Sequential(nn.Linear(len(FEATURE_NAMES), width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, features):
        h = self.encode(features)
        context = torch.cat((h.mean(0), h.max(0).values)).expand(len(h), -1)
        return self.head(torch.cat((h, context), -1)).squeeze(-1)


class LearnedSelector:
    name = "learned_multilabel"

    def __init__(self, checkpoint):
        obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if obj.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("incompatible selector feature schema")
        if not obj.get("training_provenance"):
            raise ValueError("selector checkpoint requires training provenance")
        self.model = CandidateSelector(obj["width"])
        self.model.load_state_dict(obj["state_dict"])
        self.model.eval()

    def scores(self, state, candidates):
        with torch.no_grad():
            return self.model(torch.from_numpy(selector_features(state, candidates))).numpy()


class PolicyTopSelector:
    """Executable control only: root policy top-L, not a newly trained filter."""
    name = "frozen_policy_top_control"

    def __init__(self, policy):
        self.policy = policy.eval()

    def scores(self, state, candidates):
        with torch.no_grad():
            return self.policy.logits(M.build_features(state, [c.position for c in candidates])).numpy()


class RootPoolPlanner(LPBTSPlanner):
    def __init__(self, *args, selector, pool_size=32, no_repeat=True,
                 node_prior="policy", **kwargs):
        super().__init__(*args, **kwargs)
        if pool_size < 1 or self.edge_budget <= 0 or self.max_depth < 1:
            raise ValueError("pool size, budget and depth must be positive")
        if node_prior not in ("policy", "uniform"):
            raise ValueError("node_prior must be policy or uniform")
        self.selector = selector
        self.pool_size = int(pool_size)
        self.no_repeat = bool(no_repeat)
        self.node_prior = node_prior
        self.pool = []
        self.pool_report = {}

    def _expand(self, node):
        if node.expanded:
            return
        if node.terminal:
            node.expanded = True
            return
        if node.parent is None:
            started = time.perf_counter()
            full = self.gen.generate(node.state)
            if not full:
                node.expanded = True
                return
            scores = np.asarray(self.selector.scores(node.state, full), dtype=float)
            if scores.shape != (len(full),) or not np.isfinite(scores).all():
                raise ValueError("selector must emit one finite score per candidate")
            order = sorted(range(len(full)), key=lambda i: (-scores[i], full[i].canonical_action_id))
            selected = order[:self.pool_size]
            self.pool = [full[i] for i in selected]
            self.pool_report = {"selector": self.selector.name, "full_candidates": len(full),
                "pool_size": len(self.pool), "requested_pool_size": self.pool_size,
                "candidate_ids": [c.canonical_action_id for c in self.pool],
                "selection_seconds": time.perf_counter() - started,
                "no_repeat_within_path": self.no_repeat, "node_prior": self.node_prior,
                "candidate_generation_calls": 1, "selector_calls": 1,
                "exhausted_nodes": 0, "empty_coverage_filtered": 0}
        used = set()
        ancestor = node
        while self.no_repeat and ancestor.parent is not None:
            used.add(ancestor.action.canonical_action_id)
            ancestor = ancestor.parent
        entries = []
        for i, c in enumerate(self.pool):
            if c.canonical_action_id in used:
                continue
            indices = recompute_recipients(node.state, c.position)
            if not indices:
                self.pool_report["empty_coverage_filtered"] += 1
                continue
            # Snapshot metadata is refreshed; step still recomputes at arrival.
            current = replace(c, member_sensor_ids=tuple(int(node.state.sensor_ids[j]) for j in indices),
                              recipient_count=len(indices))
            entries.append((i, current))
        if not entries:
            # Pool exhaustion is a restricted-search cutoff, not physical death.
            # Keep node.V (critic), do not mark the state terminal.
            self.pool_report["exhausted_nodes"] += 1
            node.expanded = True
            return
        if self.node_prior == "policy":
            with torch.no_grad():
                logits = self.policy.logits(M.build_features(node.state, [c.position for _, c in entries]))
                p = torch.softmax(logits, 0).numpy().astype(float)
            self.policy_calls += 1
        else:
            p = np.full(len(entries), 1 / len(entries))
        node.M = len(entries)
        node.unique_k = len(entries)
        node.policy_entropy = float(-(p * np.log(np.maximum(p, 1e-300))).sum())
        node.beta_entropy = node.policy_entropy  # legacy trace field; no beta sampling in this planner
        node.edges = []
        for (i, c), prior in zip(entries, p):
            action = RegionPlanningAction(charger_id=node.state.charger_id,
                target_kind="charging_point", target_id=c.candidate_id, target_index=None,
                target_position=tuple(c.position), candidate_kind=c.kind,
                member_sensor_ids=c.member_sensor_ids, recipient_count_at_generation=c.recipient_count,
                action_source="root_pool_no_sampling")
            node.edges.append({"i": i, "action": c, "planning_action": action,
                "P": float(prior), "P_eff": float(prior), "beta": float(prior),
                "count": 1, "N": 0, "W": 0.0})
        node.expanded = True
        self.node_expansions += 1

    def search(self, state):
        self.pool = []
        self.pool_report = {}
        action, root = super().search(state)
        if self.last_root_record is not None:
            self.last_root_record["root_pool"] = {
                **self.pool_report, **tree_diagnostics(root, self.sims_run),
                "sampling": "none", "legacy_beta_and_count_fields": "compatibility_only"}
        return action, root


class RootPoolStrategy(LPBTSStrategy):
    """Execute only the root action; rebuild the shortlist next real decision."""
    def __init__(self, simulator, kwargs):
        super().__init__(simulator, kwargs)
        self.selector = kwargs.get("selector")
        if self.selector is None:
            raise ValueError("explicit selector required (learned checkpoint or named control)")
        self.pool_options = {k: kwargs[k] for k in
                             ("pool_size", "no_repeat", "node_prior") if k in kwargs}

    def _new_planner(self):
        self._last_planner = RootPoolPlanner(self.search_env, self.generator, self.policy, self.critic,
            selector=self.selector, edge_budget=self.cfg["edge_budget"],
            max_depth=self.cfg["max_depth"], c_puct=self.cfg["c_puct"], **self.pool_options)
        return self._last_planner

    def select_next_sensor_to_charge(self, charger, sensors):
        count = len(self.traces)
        target = super().select_next_sensor_to_charge(charger, sensors)
        if len(self.traces) > count:
            self.traces[-1]["root_pool"] = self._last_planner.last_root_record["root_pool"]
        return target
