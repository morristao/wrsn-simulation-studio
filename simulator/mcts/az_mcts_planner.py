"""Handcrafted stop-point MCTS used as the bootstrap *teacher* of LP-BTS.

This is the fixed search-based expert of the paper's training procedure
(64 simulations of depth 3 per decision, PUCT with the search environment's
hand-designed urgency prior and leaf evaluator, 32-candidate cap). It is
used only to generate the imitation corpus for the bootstrap checkpoint A;
LP-BTS itself never queries it (see ``lpbts/``).

Semantics (unchanged from the planner that generated the paper's corpus):
children are expanded in descending prior order, PUCT selection breaks exact
score ties with the planner's seeded ``random.Random``, leaves are scored by
the evaluator, values are backed up as a running mean, and the executed
action is the root child with the largest (visit count, mean value).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .az_evaluator import Evaluator, HeuristicEvaluator
from .az_search_env import PlanningAction, SearchEnv
from .az_state_adapter import PlanningState


@dataclass
class MCTSNode:
    state: PlanningState
    parent: Optional["MCTSNode"] = None
    action_from_parent: Optional[PlanningAction] = None
    children: list["MCTSNode"] = field(default_factory=list)
    untried_actions: list[PlanningAction] = field(default_factory=list)
    visit_count: int = 0
    value_sum: float = 0.0
    depth: int = 0
    prior: float = 1.0

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0


class MCTSPlanner:
    def __init__(
        self,
        search_env: SearchEnv,
        num_simulations: int = 32,
        max_depth: int = 3,
        exploration_c: float = 1.4,
        random_seed: Optional[int] = None,
        use_puct: bool = False,
        puct_c: float = 1.5,
        order_actions_by_prior: bool = True,
        evaluator: Optional[Evaluator] = None,
        expansion_top_k: Optional[int] = None,
    ):
        self.search_env = search_env
        self.evaluator = evaluator if evaluator is not None else HeuristicEvaluator(search_env)
        self.num_simulations = max(1, int(num_simulations))
        self.max_depth = max(1, int(max_depth))
        self.exploration_c = float(exploration_c)
        self.random = random.Random(random_seed)
        self.use_puct = bool(use_puct)
        self.puct_c = float(puct_c)
        self.order_actions_by_prior = bool(order_actions_by_prior)
        self.expansion_top_k = int(expansion_top_k) if expansion_top_k is not None else None
        self.last_root: Optional[MCTSNode] = None
        self.last_step_calls = 0
        self.last_evaluator_calls = 0
        self.last_expanded_node_count = 0
        self.last_max_depth_reached = 0

    # ------------------------------------------------------------------ priors
    def _uses_domain_prior(self) -> bool:
        return bool(getattr(self.search_env, "use_urgency_prior", False))

    def _action_prior(self, state, action, legal_actions=None) -> float:
        if not self._uses_domain_prior():
            return 1.0
        return float(self.evaluator.action_prior(state, action, legal_actions))

    def _order_actions(self, state, actions):
        if not actions or not (self.order_actions_by_prior and self._uses_domain_prior()):
            return actions
        scores = list(self.evaluator.action_priors(state, actions))
        return [action for _, action in sorted(zip(scores, actions),
                                               key=lambda item: item[0], reverse=True)]

    @staticmethod
    def _dedupe_canonical_stop_point_actions(actions):
        """Merge provenance variants of the same physical stop point.

        A region action advertises a callable ``canonical_action_id``; the
        representative of each group is chosen by stable proposal id, never by
        prior, visit count or insertion order.
        """
        groups: dict[str, list[PlanningAction]] = {}
        passthrough: list[PlanningAction] = []
        for action in actions:
            canonical = getattr(action, "canonical_action_id", None)
            if callable(canonical):
                groups.setdefault(str(canonical()), []).append(action)
            else:
                passthrough.append(action)
        merged = [min(group, key=lambda a: str(getattr(a, "target_id", "")))
                  for _, group in sorted(groups.items())]
        return passthrough + merged

    def _apply_expansion_top_k(self, actions):
        if self.expansion_top_k is None or len(actions) <= self.expansion_top_k:
            return actions
        return actions[: self.expansion_top_k]

    # ------------------------------------------------------------------- tree
    def _make_node(self, state, parent=None, action_from_parent=None, depth=0,
                   prior=1.0, legal_actions_override: Optional[Sequence[PlanningAction]] = None):
        if self.search_env.is_terminal(state) or depth >= self.max_depth:
            actions = []
        elif legal_actions_override is not None:
            actions = list(legal_actions_override)
        else:
            actions = self.search_env.legal_actions(state)
        actions = self._dedupe_canonical_stop_point_actions(actions)
        actions = self._order_actions(state, actions)
        actions = [] if depth >= self.max_depth else self._apply_expansion_top_k(actions)
        return MCTSNode(state=state, parent=parent, action_from_parent=action_from_parent,
                        untried_actions=list(actions), depth=depth, prior=float(prior))

    def _uct_score(self, parent: MCTSNode, child: MCTSNode) -> float:
        if self.use_puct:
            exploration = (self.puct_c * child.prior * math.sqrt(parent.visit_count + 1.0)
                           / (1.0 + child.visit_count))
            return child.q_value + exploration
        exploration = self.exploration_c * math.sqrt(
            math.log(parent.visit_count + 1.0) / (child.visit_count + 1.0))
        return child.q_value + exploration

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        best_score = float("-inf")
        best_children = []
        for child in node.children:
            score = self._uct_score(node, child)
            if score > best_score:
                best_score = score
                best_children = [child]
            elif score == best_score:
                best_children.append(child)
        return self.random.choice(best_children)

    def _expand(self, node: MCTSNode) -> MCTSNode:
        legal_actions = [child.action_from_parent for child in node.children
                         if child.action_from_parent is not None]
        legal_actions.extend(node.untried_actions)
        if self.order_actions_by_prior and self._uses_domain_prior():
            action_index = 0
        else:
            action_index = self.random.randrange(len(node.untried_actions))
        action = node.untried_actions.pop(action_index)
        child_state = self.search_env.step(node.state, action)
        self.last_step_calls += 1
        sibling_count = len(node.children) + len(node.untried_actions) + 1
        prior = self._action_prior(node.state, action, legal_actions)
        if not self._uses_domain_prior():
            prior = 1.0 / max(1, sibling_count)
        child = self._make_node(child_state, parent=node, action_from_parent=action,
                                depth=node.depth + 1, prior=prior)
        node.children.append(child)
        self.last_expanded_node_count += 1
        self.last_max_depth_reached = max(self.last_max_depth_reached, child.depth)
        return child

    def _evaluate_node(self, node: MCTSNode) -> float:
        self.last_evaluator_calls += 1
        return self.evaluator.evaluate(node.state)

    @staticmethod
    def _backup(node: MCTSNode, value: float) -> None:
        current = node
        while current is not None:
            current.visit_count += 1
            current.value_sum += value
            current = current.parent

    @staticmethod
    def _fallback_action(root_state: PlanningState) -> PlanningAction:
        position = (root_state.base_position if root_state.base_position is not None
                    else root_state.charger_position)
        return PlanningAction(charger_id=root_state.charger_id, target_kind="base",
                              target_id=None, target_index=None,
                              target_position=tuple(position))

    # ----------------------------------------------------------------- search
    def search(self, root_state: PlanningState) -> PlanningAction:
        self.last_step_calls = 0
        self.last_evaluator_calls = 0
        self.last_expanded_node_count = 0
        self.last_max_depth_reached = 0
        begin = getattr(self.search_env, "begin_decision_legal_action_cache", None)
        cache_active = callable(begin)
        if cache_active:
            begin()
        try:
            root_actions = self._dedupe_canonical_stop_point_actions(
                self.search_env.legal_actions(root_state))
            set_root_universe = getattr(self.search_env, "set_decision_root_action_universe", None)
            if callable(set_root_universe):
                set_root_universe(root_state, root_actions)
            if not root_actions:
                return self._fallback_action(root_state)

            root = self._make_node(root_state, depth=0, legal_actions_override=root_actions)
            for _ in range(self.num_simulations):
                node = root
                while (not self.search_env.is_terminal(node.state)
                       and node.depth < self.max_depth
                       and node.is_fully_expanded()
                       and node.children):
                    node = self._select_child(node)
                if (not self.search_env.is_terminal(node.state)
                        and node.depth < self.max_depth
                        and node.untried_actions):
                    node = self._expand(node)
                self._backup(node, self._evaluate_node(node))

            self.last_root = root
            selected = (max(root.children, key=lambda c: (c.visit_count, c.q_value))
                        if root.children else None)
            if selected is None or selected.action_from_parent is None:
                return self._fallback_action(root_state)
            return selected.action_from_parent
        finally:
            if cache_active:
                end = getattr(self.search_env, "end_decision_legal_action_cache", None)
                if callable(end):
                    end()
