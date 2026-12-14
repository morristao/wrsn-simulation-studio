"""Opt-in S1 sampled-32 versus all-open fixed-simulation experiment."""
from __future__ import annotations

from .coverage_selector_experiment import CoverageSelectorStrategy
from .simulation_search import FixedSimulationPUCTPlanner, SUPPORT_MODES


class S1FixedSimulationStrategy(CoverageSelectorStrategy):
    """S1 candidate support with an exact completed-simulation budget."""

    def __init__(self, simulator, kwargs):
        kwargs = dict(kwargs or {})
        if kwargs.get("selector_method", "S1") != "S1":
            raise ValueError("S1FixedSimulationStrategy requires selector_method='S1'")
        kwargs["selector_method"] = "S1"
        self.simulation_budget = int(kwargs.get("simulation_budget", 800))
        self.support_mode = str(kwargs.get("support_mode", "sampled32"))
        if self.simulation_budget < 1:
            raise ValueError("simulation_budget must be positive")
        if self.support_mode not in SUPPORT_MODES:
            raise ValueError(f"support_mode must be one of {SUPPORT_MODES}")
        super().__init__(simulator, kwargs)
        self.cfg["budget_mode"] = "completed_simulations"
        self.cfg["simulation_budget"] = self.simulation_budget
        self.cfg["support_mode"] = self.support_mode

    def _new_planner(self):
        return FixedSimulationPUCTPlanner(
            self.search_env,
            self.generator,
            self.policy,
            self.critic,
            edge_budget=self.cfg["edge_budget"],
            simulation_budget=self.simulation_budget,
            support_mode=self.support_mode,
            max_depth=self.cfg["max_depth"],
            k=self.cfg["K"],
            tau=self.cfg["tau"],
            epsilon=self.cfg["epsilon"],
            c_puct=self.cfg["c_puct"],
            seed=self.cfg["seed"] + self.decision_count,
        )

    def select_next_sensor_to_charge(self, charger, sensors):
        previous = len(self.traces)
        target = super().select_next_sensor_to_charge(charger, sensors)
        if len(self.traces) > previous:
            trace = self.traces[-1]
            trace["search"]["budget_mode"] = "completed_simulations"
            trace["search"]["simulation_budget"] = self.simulation_budget
            trace["search"]["support_mode"] = self.support_mode
            if trace["search"]["simulations"] != self.simulation_budget:
                raise AssertionError("fixed-simulation planner did not exhaust its exact budget")
        return target


__all__ = ["S1FixedSimulationStrategy"]
