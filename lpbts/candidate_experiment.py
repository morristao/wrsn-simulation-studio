"""Opt-in single-charger candidate compression / progressive unpruning.

The release planner, generator, checkpoints and physics are unchanged. These
classes are used only by scripts/run_candidate_experiment.py.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import time

from .search import LPBTSPlanner
from .strategy import LPBTSStrategy


VARIANTS = {
    "A": {"compress": False, "unprune": False},
    "B": {"compress": True, "unprune": False},
    "C": {"compress": False, "unprune": True},
    "D": {"compress": True, "unprune": True},
}
EXPERIMENT_CONFIG = {
    "representatives": 2,
    "unprune_initial": 2,
    "unprune_coefficient": 0.5,
    "unprune_exponent": 0.5,
    "unprune_order": "descending_sample_corrected_prior_then_policy_then_index",
    "active_prior": "renormalize_original_sample_corrected_weights_on_active_prefix",
}


def compress_coverage(candidates, representatives=2):
    """Preserve every exact live-recipient signature; retain original poses.

    First representative minimizes travel distance. Second minimizes maximum
    recipient distance among the remaining poses. Ties use canonical identity.
    No sensor union, new pose, urgency ranking, power or physics change.
    """
    if representatives not in (1, 2):
        raise ValueError("representatives must be 1 or 2")
    groups = defaultdict(list)
    for c in candidates:
        groups[tuple(sorted(c.member_sensor_ids))].append(c)
    kept = []
    for signature in sorted(groups):
        group = groups[signature]
        nearest = min(group, key=lambda c: (c.travel_distance, c.canonical_action_id))
        kept.append(nearest)
        if representatives == 2 and len(group) > 1:
            remaining = [c for c in group if c.canonical_action_id != nearest.canonical_action_id]
            if remaining:
                kept.append(min(remaining, key=lambda c: (
                    max(c.recipient_distances), c.canonical_action_id)))
    return sorted(kept, key=lambda c: c.canonical_stop_point_key)


class CoverageGenerator:
    def __init__(self, original, compress=False, representatives=2):
        self.original = original
        self.compress = bool(compress)
        self.representatives = int(representatives)
        self.last_report = {}
        self.total_seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.original, name)

    def generate(self, state):
        started = time.perf_counter()
        full = self.original.generate(state)
        kept = compress_coverage(full, self.representatives) if self.compress else full
        self.last_report = {
            "full_candidates": len(full), "retained_candidates": len(kept),
            "coverage_sets": len({tuple(sorted(c.member_sensor_ids)) for c in full}),
        }
        self.total_seconds += time.perf_counter() - started
        return kept


def tree_diagnostics(root, simulations):
    """Recover traversal and stopping distributions from actual edge visits.

    Endpoint multiplicity is incoming edge visits minus outgoing edge visits.
    Release backup omits a cached terminal/depth-limit endpoint itself, so its
    node.visit_count is insufficient. Incoming edge counts include these stops.
    """
    traversal = Counter()
    endpoints = Counter()
    horizons = []
    new_nodes = Counter()
    root_branch_depths = {}
    stack = [(root, None, simulations)]
    while stack:
        node, root_arm, incoming = stack.pop()
        outgoing = sum(e["N"] for e in node.edges)
        if outgoing:
            traversal[node.depth + 1] += outgoing
        stopped = incoming - outgoing
        if stopped < 0:
            raise AssertionError("negative endpoint multiplicity")
        if stopped:
            endpoints[node.depth] += stopped
            horizons.append((float(node.state.current_time - root.state.current_time), stopped))
        if node.parent is not None:
            new_nodes[node.depth] += 1
            root_branch_depths[root_arm] = max(root_branch_depths.get(root_arm, 0), node.depth)
        edge_visits = {e["i"]: e["N"] for e in node.edges}
        for arm, child in node.children.items():
            stack.append((child, arm if node.parent is None else root_arm, edge_visits[arm]))
    if sum(endpoints.values()) != simulations:
        raise AssertionError("simulation endpoints do not match simulation count")
    weighted = lambda counts: sum(k * v for k, v in counts.items()) / max(1, sum(counts.values()))
    return {
        "traversal_depth_hist": dict(sorted(traversal.items())),
        "simulation_endpoint_depth_hist": dict(sorted(endpoints.items())),
        "new_node_depth_hist": dict(sorted(new_nodes.items())),
        "simulation_depth_mean": weighted(endpoints),
        "simulation_depth_ge4_fraction": sum(v for k, v in endpoints.items() if k >= 4) / max(1, simulations),
        "simulation_depth_ge5_fraction": sum(v for k, v in endpoints.items() if k >= 5) / max(1, simulations),
        "simulation_horizon_seconds_mean": sum(t * n for t, n in horizons) / max(1, simulations),
        "new_node_depth_mean": weighted(new_nodes),
        "root_visited_arms": len(root_branch_depths),
        "root_arms_reaching_depth4": sum(d >= 4 for d in root_branch_depths.values()),
        "root_arms_reaching_depth5": sum(d >= 5 for d in root_branch_depths.values()),
    }


class ExperimentalPlanner(LPBTSPlanner):
    def __init__(self, *args, unprune=False, experiment_config=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.unprune = bool(unprune)
        self.experiment_config = {**EXPERIMENT_CONFIG, **(experiment_config or {})}
        self._ordered_edges = {}
        self.expand_seconds = self.value_seconds = 0.0
        self.candidate_full_total = self.candidate_kept_total = 0
        self.root_candidate_report = {}

    def _expand(self, node):
        was_expanded = node.expanded
        started = time.perf_counter()
        super()._expand(node)
        self.expand_seconds += time.perf_counter() - started
        if not was_expanded and node.edges:
            report = dict(self.gen.last_report)
            self.candidate_full_total += report["full_candidates"]
            self.candidate_kept_total += report["retained_candidates"]
            if node.parent is None:
                self.root_candidate_report = report
            if self.unprune:
                ordered = sorted(node.edges, key=lambda e: (-e["P_eff"], -e["P"], e["i"]))
                for e in ordered:
                    e["sample_pool_prior"] = e["P_eff"]
                self._ordered_edges[id(node)] = ordered

    def _value(self, node):
        started = time.perf_counter()
        value = super()._value(node)
        self.value_seconds += time.perf_counter() - started
        return value

    def active_count(self, visits, pool_size):
        cfg = self.experiment_config
        return min(pool_size, int(cfg["unprune_initial"]) + math.floor(
            cfg["unprune_coefficient"] * visits ** cfg["unprune_exponent"]))

    def _select(self, node):
        if not self.unprune:
            return super()._select(node)
        ordered = self._ordered_edges[id(node)]
        active = ordered[:self.active_count(node.visit_count, len(ordered))]
        mass = sum(e["sample_pool_prior"] for e in active)
        for e in node.edges:
            e["P_eff"] = 0.0
        for e in active:
            e["P_eff"] = e["sample_pool_prior"] / mass
        # Preserve release PUCT and ties on original edge order.
        original_edges = node.edges
        active_ids = {e["i"] for e in active}
        node.edges = [e for e in original_edges if e["i"] in active_ids]
        try:
            return super()._select(node)
        finally:
            node.edges = original_edges

    def search(self, state):
        self._ordered_edges.clear()
        self.expand_seconds = self.value_seconds = 0.0
        self.candidate_full_total = self.candidate_kept_total = 0
        generator_start = self.gen.total_seconds
        started = time.perf_counter()
        action, root = super().search(state)
        search_seconds = time.perf_counter() - started
        if self.last_root_record is not None:
            diagnostic_start = time.perf_counter()
            diagnostic = tree_diagnostics(root, self.sims_run)
            diagnostic.update({
                "root_candidates": self.root_candidate_report,
                "candidate_full_total": self.candidate_full_total,
                "candidate_retained_total": self.candidate_kept_total,
                "generator_seconds": self.gen.total_seconds - generator_start,
                "expand_seconds": self.expand_seconds,
                "value_seconds": self.value_seconds,
                "search_seconds": search_seconds,
                "root_active_arms_final": sum(e["P_eff"] > 0 for e in root.edges),
            })
            diagnostic["diagnostic_seconds"] = time.perf_counter() - diagnostic_start
            if sum(diagnostic["traversal_depth_hist"].values()) != self.edge_tokens:
                raise AssertionError("traversal diagnostics disagree with token accounting")
            self.last_root_record["experiment"] = diagnostic
        return action, root


class ExperimentalStrategy(LPBTSStrategy):
    def __init__(self, simulator, kwargs):
        super().__init__(simulator, kwargs)
        self.variant = kwargs.get("variant", "A")
        flags = VARIANTS[self.variant]
        self.experiment_config = {**EXPERIMENT_CONFIG, **kwargs.get("experiment_config", {})}
        self.generator = CoverageGenerator(self.generator, flags["compress"],
                                           self.experiment_config["representatives"])
        self.search_env.candidate_generator = self.generator
        self._last_planner = None
        self.progress_callback = kwargs.get("progress_callback")
        self.snapshot_callback = kwargs.get("snapshot_callback")

    def _new_planner(self):
        cfg = self.cfg
        self._last_planner = ExperimentalPlanner(
            self.search_env, self.generator, self.policy, self.critic,
            edge_budget=cfg["edge_budget"], max_depth=cfg["max_depth"], k=cfg["K"],
            tau=cfg["tau"], epsilon=cfg["epsilon"], c_puct=cfg["c_puct"],
            seed=cfg["seed"] + self.decision_count,
            unprune=VARIANTS[self.variant]["unprune"], experiment_config=self.experiment_config)
        return self._last_planner

    def select_next_sensor_to_charge(self, charger, sensors):
        if self.snapshot_callback:
            self.snapshot_callback(self.decision_count,
                                   self.state_adapter.extract_state(charger, sensors))
        previous = len(self.traces)
        target = super().select_next_sensor_to_charge(charger, sensors)
        if len(self.traces) > previous:
            self.traces[-1]["experiment"] = self._last_planner.last_root_record["experiment"]
            if self.progress_callback:
                self.progress_callback(self.traces[-1])
        return target
