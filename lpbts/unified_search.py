"""Fixed-simulation S1 PUCT driven by one cached unified policy-value model."""
from __future__ import annotations

import numpy as np
import torch

from mcts.az_region_search_env import RegionPlanningAction

from . import model as M
from .search import Node
from .simulation_search import FixedSimulationPUCTPlanner


class UnifiedNode(Node):
    __slots__ = ("representation",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.representation = None


class UnifiedFixedSimulationPUCTPlanner(FixedSimulationPUCTPlanner):
    """Use one encoder call per reached state for both value and lazy policy."""

    def __init__(self, search_env, generator, unified_model, **kwargs):
        self.unified_model = unified_model.eval()
        self.encoder_calls = 0
        super().__init__(
            search_env, generator, unified_model, unified_model, **kwargs
        )

    def _make_node(self, state, depth, parent=None, action=None, terminal=False):
        return UnifiedNode(state, depth, parent=parent, action=action, terminal=terminal)

    def _ensure_representation(self, node: UnifiedNode):
        if node.representation is None:
            features = M.build_features(node.state, None, device=self.device)
            with torch.no_grad():
                node.representation = self.unified_model.encode(features)
                node.V = float(self.unified_model.value_from_cache(node.representation))
            self.encoder_calls += 1
            self.critic_calls += 1
        return node.representation

    def _value(self, node):
        if node.terminal:
            alive = int(np.count_nonzero(node.state.sensor_alive))
            return alive / max(1, len(node.state.sensor_ids))
        self._ensure_representation(node)
        return node.V

    @staticmethod
    def _planning_action(node, candidate, source):
        return RegionPlanningAction(
            charger_id=node.state.charger_id,
            target_kind="charging_point",
            target_id=candidate.candidate_id,
            target_index=None,
            target_position=(float(candidate.position[0]), float(candidate.position[1])),
            candidate_kind=candidate.kind,
            member_sensor_ids=tuple(int(value) for value in candidate.member_sensor_ids),
            recipient_count_at_generation=int(candidate.recipient_count),
            action_source=source,
        )

    def _expand(self, node):
        if node.expanded:
            return
        if node.terminal:
            node.expanded = True
            return
        representation = self._ensure_representation(node)
        candidates = self.gen.generate(node.state)
        if not candidates:
            node.terminal = True
            node.expanded = True
            return
        xy = np.asarray([candidate.position for candidate in candidates], dtype=np.float64)
        candidate_features = M.build_candidate_features(node.state, xy, device=self.device)
        with torch.no_grad():
            logits = self.unified_model.policy_logits_from_cache(
                representation, candidate_features
            )
            probabilities = torch.softmax(logits, 0)
        self.policy_calls += 1
        prior = probabilities.detach().cpu().numpy().astype(np.float64)
        prior /= prior.sum()
        count = len(candidates)
        node.M = count
        node.policy_entropy = float(-(prior * np.log(np.maximum(prior, 1e-300))).sum())

        if self.support_mode == "sampled32":
            tempered = np.exp(np.log(np.maximum(prior, 1e-300)) / self.tau)
            tempered /= tempered.sum()
            beta = (1.0 - self.epsilon) * tempered + self.epsilon / count
            beta /= beta.sum()
            draws = self.np_rng.choice(count, size=self.K, replace=True, p=beta)
            indices, multiplicities = np.unique(draws, return_counts=True)
            beta_hat = multiplicities / float(self.K)
            weights = (
                beta_hat / np.maximum(beta[indices], 1e-300)
            ) * prior[indices]
            effective = weights / weights.sum() if weights.sum() > 0 else np.full(
                len(indices), 1.0 / len(indices)
            )
            source = "lpbts_s1_unified_sampled32"
        else:
            beta = prior.copy()
            draws = np.arange(count, dtype=np.int64)
            indices = draws.copy()
            multiplicities = np.ones(count, dtype=np.int64)
            effective = prior.copy()
            source = "lpbts_s1_unified_all_open"

        node.beta_entropy = float(-(beta * np.log(np.maximum(beta, 1e-300))).sum())
        node.unique_k = len(indices)
        node.edges = [
            {
                "i": int(index),
                "action": candidates[int(index)],
                "planning_action": self._planning_action(
                    node, candidates[int(index)], source
                ),
                "P": float(prior[int(index)]),
                "beta": float(beta[int(index)]),
                "count": int(multiplicity),
                "P_eff": float(effective_value),
                "N": 0,
                "W": 0.0,
            }
            for index, multiplicity, effective_value in zip(
                indices, multiplicities, effective
            )
        ]
        node.expanded = True
        self.node_expansions += 1
        if node.parent is None:
            self._root_full = {
                "M": count,
                "P": prior,
                "beta": beta,
                "draws": draws,
                "cands": candidates,
                "idx": indices,
                "counts": multiplicities,
                "p_eff": effective,
            }

    def search(self, root_state):
        self.encoder_calls = 0
        return super().search(root_state)


__all__ = ["UnifiedFixedSimulationPUCTPlanner", "UnifiedNode"]
