from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from .az_search_env import PlanningAction, SearchEnv
from .az_state_adapter import PlanningState


class Evaluator(ABC):
    """Policy-prior and value interface used by the teacher MCTS."""

    @abstractmethod
    def action_prior(
        self,
        state: PlanningState,
        action: PlanningAction,
        legal_actions: Optional[Sequence[PlanningAction]] = None,
    ) -> float:
        """Return the prior score/probability for one legal action."""

    @abstractmethod
    def evaluate(self, state: PlanningState) -> float:
        """Return a scalar value estimate for one planning state."""

    def evaluate_batch(self, states: Sequence[PlanningState]) -> list[float]:
        return [self.evaluate(state) for state in states]

    def action_priors(
        self,
        state: PlanningState,
        legal_actions: Sequence[PlanningAction],
    ) -> list[float]:
        return [self.action_prior(state, action, legal_actions) for action in legal_actions]


class HeuristicEvaluator(Evaluator):
    """Adapter exposing the search environment's handcrafted prior and leaf value."""

    def __init__(self, search_env: SearchEnv):
        self.search_env = search_env

    def action_prior(
        self,
        state: PlanningState,
        action: PlanningAction,
        legal_actions: Optional[Sequence[PlanningAction]] = None,
    ) -> float:
        return self.search_env.action_prior(state, action)

    def evaluate(self, state: PlanningState) -> float:
        return self.search_env.evaluate(state)
