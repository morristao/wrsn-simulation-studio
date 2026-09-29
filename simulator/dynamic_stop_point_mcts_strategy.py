"""Handcrafted stop-point MCTS - the bootstrap teacher of LP-BTS.

The live simulator keeps movement, recipient recomputation and charging
physics; this strategy only decides where the charger stops. At each decision
it extracts a planning state, generates the geometric stop-point candidates
capped to the 32 most urgent (handcrafted ranking), searches them with PUCT
(64 simulations, depth 3) using the environment's urgency prior and
handcrafted leaf evaluator, and returns the selected stop. There is no
learned component.
"""
from __future__ import annotations

import math
import time

from abstract_strategy import ChargingRouteStrategy
from mcts.az_evaluator import HeuristicEvaluator
from mcts.az_mcts_planner import MCTSPlanner
from mcts.az_region_search_env import RegionChargingSearchEnv
from mcts.az_state_adapter import StateAdapter
from nn.region_charging_candidates import RegionCandidateGenerator
from sensors import SimpleSensor

FROZEN_SIMULATIONS = 64
FROZEN_MAX_DEPTH = 3
FROZEN_CANDIDATE_CAP = 32
FROZEN_PUCT_C = 1.5


class DynamicStopPointMCTSStrategy(ChargingRouteStrategy):
    """Stop-point action space searched by a handcrafted MCTS."""

    def __init__(self, simulator, kwargs):
        super().__init__(simulator)
        kwargs = dict(kwargs or {})
        self.state_adapter = StateAdapter(simulator)
        self.charging_range = float(kwargs.get("charging_range", 30.0))
        self.candidate_cap = int(kwargs.get("candidate_cap", FROZEN_CANDIDATE_CAP))
        self.decision_count = 0
        self.fallback_count = 0
        self._selection_trace = []
        self.candidate_generator = RegionCandidateGenerator(
            charging_range=self.charging_range, hard_cap=self.candidate_cap, allowed_kinds=None)
        self.search_env = RegionChargingSearchEnv(
            candidate_generator=self.candidate_generator,
            charging_range=self.charging_range,
            use_urgency_prior=True,
            root_action_universe_reuse=False,
            include_base_action=False,
        )
        self.mcts_planner = MCTSPlanner(
            search_env=self.search_env,
            num_simulations=int(kwargs.get("mcts_num_simulations", FROZEN_SIMULATIONS)),
            max_depth=int(kwargs.get("mcts_max_depth", FROZEN_MAX_DEPTH)),
            random_seed=int(kwargs.get("mcts_random_seed", 0)),
            use_puct=True,
            puct_c=float(kwargs.get("puct_c", FROZEN_PUCT_C)),
            expansion_top_k=self.candidate_cap,
            evaluator=HeuristicEvaluator(self.search_env),
        )

    def select_next_sensor_to_charge(self, charger, sensors):
        self.decision_count += 1
        started = time.perf_counter()
        state = self.state_adapter.extract_state(charger, sensors)
        legal = self.search_env.legal_actions(state)
        if not legal:
            # no stop point at all: serve the lowest-energy live sensor
            self.fallback_count += 1
            target = min((s for s in sensors if s.is_alive()),
                         key=lambda s: s.get_energy(), default=None)
            return target or SimpleSensor(-1, 0.0, 0.0, charger.get_position())

        action = self.mcts_planner.search(state)
        if action not in legal:
            self.fallback_count += 1
            action = legal[0]
        self._selection_trace.append({
            "time": float(getattr(self.simulator, "current_time", 0.0)),
            "charger_id": int(getattr(charger, "charger_id", 0)),
            "x": float(action.target_position[0]),
            "y": float(action.target_position[1]),
            "selected_action_id": str(action.target_id),
            "legal_action_count": len(legal),
            "decision_latency_ms": (time.perf_counter() - started) * 1000.0,
        })
        return SimpleSensor(-1, energy=0.0, max_energy=0.0,
                            position=tuple(action.target_position))

    def get_charge_targets(self, charger, sensors):
        """Live in-range recipients at the current pose; charger physics rechecks."""
        position = charger.get_position()
        radius = float(charger.get_charging_range())
        return [s for s in sensors
                if s.is_alive() and math.dist(position, s.get_position()) <= radius]

    def get_selection_trace(self):
        return list(self._selection_trace)
