"""Opt-in strategy wiring unified policy-value inference into S1 MCTS."""
from __future__ import annotations

from .s1_simulation_experiment import S1FixedSimulationStrategy
from .unified_search import UnifiedFixedSimulationPUCTPlanner


class UnifiedS1FixedSimulationStrategy(S1FixedSimulationStrategy):
    def __init__(self, simulator, kwargs):
        kwargs = dict(kwargs or {})
        self.unified_model = kwargs["unified_model"]
        self.root_dirichlet_epsilon = float(kwargs.get("root_dirichlet_epsilon", 0.0))
        self.root_dirichlet_total_concentration = float(
            kwargs.get("root_dirichlet_total_concentration", 10.0)
        )
        self.selfplay_temperature = float(kwargs.get("selfplay_temperature", 0.0))
        self.selfplay_temperature_decisions = int(
            kwargs.get("selfplay_temperature_decisions", 0)
        )
        if self.selfplay_temperature < 0.0:
            raise ValueError("selfplay_temperature must be non-negative")
        if self.selfplay_temperature_decisions < 0:
            raise ValueError("selfplay_temperature_decisions must be non-negative")
        kwargs.setdefault("policy", self.unified_model)
        kwargs.setdefault("critic", self.unified_model)
        kwargs.setdefault("policy_sha", kwargs.get("unified_sha", ""))
        kwargs.setdefault("critic_sha", kwargs.get("unified_sha", ""))
        self.unified_sha = str(kwargs.get("unified_sha", ""))
        super().__init__(simulator, kwargs)
        self.cfg["root_dirichlet_epsilon"] = self.root_dirichlet_epsilon
        self.cfg["root_dirichlet_total_concentration"] = (
            self.root_dirichlet_total_concentration
        )
        self.cfg["selfplay_temperature"] = self.selfplay_temperature
        self.cfg["selfplay_temperature_decisions"] = (
            self.selfplay_temperature_decisions
        )

    def _new_planner(self):
        return UnifiedFixedSimulationPUCTPlanner(
            self.search_env,
            self.generator,
            self.unified_model,
            edge_budget=self.cfg["edge_budget"],
            simulation_budget=self.simulation_budget,
            support_mode=self.support_mode,
            max_depth=self.cfg["max_depth"],
            k=self.cfg["K"],
            tau=self.cfg["tau"],
            epsilon=self.cfg["epsilon"],
            c_puct=self.cfg["c_puct"],
            seed=self.cfg["seed"] + self.decision_count,
            root_dirichlet_epsilon=self.root_dirichlet_epsilon,
            root_dirichlet_total_concentration=self.root_dirichlet_total_concentration,
        )

    def _choose_committed_search_action(self, planner, action, root):
        if action is None or self.selfplay_temperature_decisions <= 0:
            return action
        if self.decision_count > self.selfplay_temperature_decisions:
            return action
        # Use the planner's RNG so the sampled action is bound to the MCTS seed
        # and remains reproducible from the trace/configuration.
        sampled, index, distribution = planner.select_root_action(
            root, temperature=self.selfplay_temperature
        )
        if sampled is None:
            return action
        planner.last_root_record["selected_edge"] = int(index)
        planner.last_root_record["selfplay_action_temperature"] = self.selfplay_temperature
        planner.last_root_record["selfplay_action_distribution"] = distribution
        return sampled

    def select_next_sensor_to_charge(self, charger, sensors):
        previous = len(self.traces)
        target = super().select_next_sensor_to_charge(charger, sensors)
        if len(self.traces) > previous:
            trace = self.traces[-1]
            trace["unified_model_sha256"] = self.unified_sha
            trace["search"]["unified_encoder_calls"] = trace["search"]["critic_calls"]
            trace["search"]["shared_encoder_cache"] = True
        return target


__all__ = ["UnifiedS1FixedSimulationStrategy"]
