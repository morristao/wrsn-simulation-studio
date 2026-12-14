"""Deterministic learned top-L refreshed once per expanded search state.

Unlike root_pool, every newly expanded state regenerates the full physical
candidate universe. Revisits to an already expanded node keep its edges.
"""
from __future__ import annotations

import time
import numpy as np
import torch

from mcts.az_region_search_env import RegionPlanningAction
from . import model as M
from .search import LPBTSPlanner
from .candidate_experiment import tree_diagnostics


class NodeLocalPlanner(LPBTSPlanner):
    def __init__(self, *args, selector, pool_size=8, no_repeat=True, **kwargs):
        super().__init__(*args, **kwargs)
        if pool_size < 1 or self.edge_budget <= 0 or self.max_depth < 1:
            raise ValueError("pool size, budget and depth must be positive")
        self.selector = selector
        self.pool_size = int(pool_size)
        self.no_repeat = bool(no_repeat)
        self.diagnostics = {}

    def _expand(self, node):
        if node.expanded:
            return
        if node.terminal:
            node.expanded = True
            return
        started = time.perf_counter()
        candidates = self.gen.generate(node.state)
        self.diagnostics["generation_seconds"] += time.perf_counter() - started
        self.diagnostics["generation_calls"] += 1
        self.diagnostics["full_candidates_total"] += len(candidates)
        if not candidates:
            # A restricted action-set cutoff must not change physical terminal value.
            node.expanded = True
            return
        started = time.perf_counter()
        scores = np.asarray(self.selector.scores(node.state, candidates), dtype=float)
        self.diagnostics["selector_seconds"] += time.perf_counter() - started
        self.diagnostics["selector_calls"] += 1
        if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
            raise ValueError("one finite selector score required per candidate")
        used = set()
        ancestor = node
        while self.no_repeat and ancestor.parent is not None:
            used.add(ancestor.action.canonical_action_id)
            ancestor = ancestor.parent
        # Score the full current-state universe (same set context as training),
        # then exclude visited positions and take the best available L.
        ordered = sorted((i for i, c in enumerate(candidates) if c.canonical_action_id not in used),
                         key=lambda i: (-scores[i], candidates[i].canonical_action_id))[:self.pool_size]
        if not ordered:
            node.expanded = True
            return
        kept = [candidates[i] for i in ordered]
        started = time.perf_counter()
        with torch.no_grad():
            prior = torch.softmax(self.policy.logits(M.build_features(
                node.state, [c.position for c in kept])), 0).numpy().astype(float)
        self.diagnostics["policy_seconds"] += time.perf_counter() - started
        self.policy_calls += 1
        node.M = len(candidates)
        node.unique_k = len(kept)
        node.policy_entropy = float(-(prior * np.log(np.maximum(prior, 1e-300))).sum())
        node.beta_entropy = node.policy_entropy  # legacy compatibility field; no sampling
        node.edges = []
        for i, c, p in zip(ordered, kept, prior):
            action = RegionPlanningAction(charger_id=node.state.charger_id,
                target_kind="charging_point", target_id=c.candidate_id, target_index=None,
                target_position=c.position, candidate_kind=c.kind,
                member_sensor_ids=c.member_sensor_ids, recipient_count_at_generation=c.recipient_count,
                action_source="node_local_learned_top_no_sampling")
            node.edges.append({"i": i, "action": c, "planning_action": action,
                "P": float(p), "P_eff": float(p), "beta": float(p), "count": 1, "N": 0, "W": 0.0})
        node.expanded = True
        self.node_expansions += 1
        self.diagnostics["retained_candidates_total"] += len(kept)
        if node.parent is None:
            self.diagnostics["root_full_candidates"] = len(candidates)
            self.diagnostics["root_selected_ids"] = [c.canonical_action_id for c in kept]

    def search(self, state):
        self.diagnostics = {"generation_calls": 0, "selector_calls": 0,
            "full_candidates_total": 0, "retained_candidates_total": 0,
            "generation_seconds": 0., "selector_seconds": 0., "policy_seconds": 0.,
            "pool_size": self.pool_size, "no_repeat": self.no_repeat, "sampling": "none"}
        started = time.perf_counter()
        action, root = super().search(state)
        seconds = time.perf_counter() - started
        if self.last_root_record is not None:
            self.last_root_record["node_local"] = {**self.diagnostics,
                **tree_diagnostics(root, self.sims_run), "search_seconds": seconds}
        return action, root
