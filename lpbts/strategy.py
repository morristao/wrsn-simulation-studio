"""LP-BTS as a live-simulator charging strategy, with a per-decision trace.

At each charging decision the strategy extracts the planning state from the
simulator, rebuilds the full stop-point universe from the live geometry,
runs ``LPBTSPlanner`` and returns the committed stop. The simulator then moves
the charger there and charges every live sensor within the charging radius
(one-to-many charging).

Serving uses only the frozen policy and critic inside the search; there is no
teacher, no handcrafted prior and no heuristic leaf evaluator in the loop.
"""
from __future__ import annotations

import collections
import hashlib
import math
import time

import numpy as np

from abstract_strategy import ChargingRouteStrategy
from mcts.az_region_search_env import RegionChargingSearchEnv
from mcts.az_state_adapter import StateAdapter
from nn.region_charging_candidates import RegionCandidateGenerator
from sensors import SimpleSensor

from .search import LPBTSPlanner

# Frozen configuration of the paper's LP-BTS (checkpoint B_K32).
DEFAULT_CONFIG = {
    "charging_range": 30.0,
    "edge_budget": 2048,       # B_edge: edge tokens per decision
    "max_depth": 16,           # safety ceiling only; never binding at B_edge=2048
    "K": 32,                   # proposal draws per expanded node (with replacement)
    "tau": 1.0,
    "epsilon": 0.05,
    "c_puct": 1.5,
    "seed": 300,               # planner seed = seed + decision index
    "base_station_charging_power": 50.0,
}


def state_hash(state) -> str:
    h = hashlib.sha256()
    for a in (state.sensor_energies, state.sensor_alive, state.sensor_positions):
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    h.update(repr((round(float(state.current_time), 6), round(float(state.charger_energy), 6),
                   tuple(round(float(x), 6) for x in state.charger_position))).encode())
    return h.hexdigest()


class LPBTSStrategy(ChargingRouteStrategy):
    """kwargs: ``policy``, ``critic`` (required); any key of DEFAULT_CONFIG;
    ``record_full_root`` (bool) to store the full root proposal distribution."""

    def __init__(self, simulator, kwargs):
        super().__init__(simulator)
        kwargs = dict(kwargs or {})
        self.cfg = {**DEFAULT_CONFIG, **{k: kwargs[k] for k in DEFAULT_CONFIG if k in kwargs}}
        self.state_adapter = StateAdapter(simulator)
        # Full candidate universe: every canonical stop point, no cap, no ranking.
        self.generator = RegionCandidateGenerator(
            charging_range=self.cfg["charging_range"], hard_cap=10 ** 9, full_candidate_mode=True)
        self.search_env = RegionChargingSearchEnv(
            candidate_generator=self.generator, charging_range=self.cfg["charging_range"],
            use_urgency_prior=True, root_action_universe_reuse=False, include_base_action=False,
            base_station_charging_power=self.cfg["base_station_charging_power"],
            mirror_live_base_recharge=True)
        self.policy = kwargs["policy"]
        self.critic = kwargs["critic"]
        self.policy_sha = kwargs.get("policy_sha", "")
        self.critic_sha = kwargs.get("critic_sha", "")
        self.record_full_root = bool(kwargs.get("record_full_root", False))
        self.decision_count = 0
        self.fallback_count = 0
        self.traces = []

    def _new_planner(self):
        return LPBTSPlanner(
            self.search_env, self.generator, self.policy, self.critic,
            edge_budget=self.cfg["edge_budget"], max_depth=self.cfg["max_depth"],
            k=self.cfg["K"], tau=self.cfg["tau"], epsilon=self.cfg["epsilon"],
            c_puct=self.cfg["c_puct"], seed=self.cfg["seed"] + self.decision_count)

    def _choose_committed_search_action(self, planner, action, root):
        """Hook for opt-in self-play action sampling.

        The released strategy remains deterministic: its planner's most-visit
        action is returned untouched.  Experimental strategies may override
        this after the MCTS target has been recorded.
        """
        return action

    def select_next_sensor_to_charge(self, charger, sensors):
        self.decision_count += 1
        t0 = time.perf_counter()
        state = self.state_adapter.extract_state(charger, sensors)
        planner = self._new_planner()
        action, root = planner.search(state)
        action = self._choose_committed_search_action(planner, action, root)
        secs = time.perf_counter() - t0
        if action is None:
            self.fallback_count += 1
            target = min((s for s in sensors if s.is_alive()),
                         key=lambda s: s.get_energy(), default=None)
            return target or SimpleSensor(-1, 0.0, 0.0, charger.get_position())
        rec = planner.last_root_record
        full = rec.get("full") or {}
        edges = rec["edges"]
        qs = [(e["W"] / e["N"]) if e["N"] > 0 else None for e in edges]
        us = [self.cfg["c_puct"] * e["P_eff"] * math.sqrt(root.visit_count + 1.0) / (1.0 + e["N"])
              for e in edges]
        depth_hist = collections.Counter(planner.leaf_depths)
        trace = {
            "decision_index": self.decision_count - 1,
            "sim_time": float(state.current_time),
            "state_hash": state_hash(state),
            "policy_sha": self.policy_sha, "critic_sha": self.critic_sha,
            "config": dict(self.cfg),
            "charger": {"position": [float(x) for x in state.charger_position],
                        "energy": float(state.charger_energy),
                        "max_energy": float(state.charger_max_energy)},
            "alive": int(np.count_nonzero(state.sensor_alive)),
            # compact per-decision snapshot; static arrays (positions, max
            # energies, rates) are stored once per episode by the runner, so the
            # trainers can rebuild features without a replay.
            "snapshot": {"sensor_energies": np.asarray(state.sensor_energies, dtype=np.float32).tolist(),
                         "sensor_alive": np.asarray(state.sensor_alive, dtype=bool).tolist()},
            "M": rec["M"], "unique_k": rec["unique_k"],
            "policy_entropy": rec["policy_entropy"], "beta_entropy": rec["beta_entropy"],
            "root_V": rec["root_V"],
            "sampled": [{"candidate_id": e["action"].candidate_id,
                         "canonical_action_id": e["action"].canonical_action_id,
                         "kind": e["action"].kind,
                         "xy": [float(e["action"].position[0]), float(e["action"].position[1])],
                         "recipients": int(e["action"].recipient_count),
                         "P": e["P"], "beta": e["beta"], "count": e["count"],
                         "P_eff": e["P_eff"], "N": e["N"], "Q": q, "U": u,
                         "score": (q if q is not None else rec["root_V"]) + u}
                        for e, q, u in zip(edges, qs, us)],
            "pi_search": rec["pi_search"], "selected_edge": rec["selected_edge"],
            "selected_canonical_action_id": edges[rec["selected_edge"]]["action"].canonical_action_id,
            "search": {"edge_tokens": planner.edge_tokens, "simulations": planner.sims_run,
                       "leaf_depth_hist": {str(k): v for k, v in sorted(depth_hist.items())},
                       "effective_depth_mean": float(np.mean(planner.leaf_depths)) if planner.leaf_depths else 0.0,
                       "max_depth": int(max(planner.leaf_depths) if planner.leaf_depths else 0),
                       "node_expansions": planner.node_expansions,
                       "step_calls": planner.step_calls, "policy_calls": planner.policy_calls,
                       "critic_calls": planner.critic_calls,
                       "early_descents": planner.early_descents,
                       "root_visits": root.visit_count},
            "decision_secs": round(secs, 3),
        }
        if rec.get("root_noise") is not None:
            trace["search"]["root_noise"] = rec["root_noise"]
        if "selfplay_action_temperature" in rec:
            trace["search"]["selfplay_action_temperature"] = rec["selfplay_action_temperature"]
            trace["search"]["selfplay_action_distribution"] = rec[
                "selfplay_action_distribution"
            ]
        if self.record_full_root and full:
            P = full["P"]; beta = full["beta"]
            top = np.argsort(-P)[:32]
            trace["root_full"] = {
                "M": int(full["M"]),
                "candidate_ids": [c.canonical_action_id for c in full["cands"]],
                "P_top32_idx": top.tolist(), "P_top32": P[top].tolist(),
                "beta_top32": beta[top].tolist(),
                "draw_multiplicities": full["counts"].tolist(),
                "sampled_idx": full["idx"].tolist(),
                "proposal_seed": self.cfg["seed"] + self.decision_count - 1,
            }
        self.traces.append(trace)
        return SimpleSensor(-1, energy=0.0, max_energy=0.0,
                            position=tuple(action.target_position))

    def get_charge_targets(self, charger, sensors):
        p = charger.get_position(); r = float(charger.get_charging_range())
        return [s for s in sensors if s.is_alive() and math.dist(p, s.get_position()) <= r]

    def get_selection_trace(self):
        return list(self.traces)
