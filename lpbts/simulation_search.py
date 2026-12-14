"""Opt-in fixed-simulation PUCT for the S1 search-support experiment.

The released LP-BTS planner is intentionally untouched: it stops on traversed
edge tokens.  This module instead completes an exact number of root-to-leaf
simulations.  Traversed edges and real transition calls remain diagnostics, so
deeper simulations cost more compute but do not reduce the number of completed
simulations.
"""
from __future__ import annotations

import numpy as np
import torch

from mcts.az_region_search_env import RegionPlanningAction

from . import model as M
from .search import LPBTSPlanner, Node, _structural_terminal


SUPPORT_MODES = ("sampled32", "all_open")


class FixedSimulationPUCTPlanner(LPBTSPlanner):
    """PUCT with either released sampled support or all generated actions."""

    def __init__(self, *args, simulation_budget: int = 800,
                 support_mode: str = "sampled32",
                 root_dirichlet_epsilon: float = 0.0,
                 root_dirichlet_total_concentration: float = 10.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if int(simulation_budget) < 1:
            raise ValueError("simulation_budget must be positive")
        if support_mode not in SUPPORT_MODES:
            raise ValueError(f"support_mode must be one of {SUPPORT_MODES}")
        self.simulation_budget = int(simulation_budget)
        self.support_mode = support_mode
        self.root_dirichlet_epsilon = float(root_dirichlet_epsilon)
        self.root_dirichlet_total_concentration = float(
            root_dirichlet_total_concentration
        )
        if not 0.0 <= self.root_dirichlet_epsilon <= 1.0:
            raise ValueError("root_dirichlet_epsilon must be in [0, 1]")
        if (not np.isfinite(self.root_dirichlet_total_concentration)
                or self.root_dirichlet_total_concentration <= 0.0):
            raise ValueError("root_dirichlet_total_concentration must be finite and positive")
        self.root_noise_record = None

    def _make_node(self, state, depth, parent=None, action=None, terminal=False):
        return Node(state, depth, parent=parent, action=action, terminal=terminal)

    def _apply_root_dirichlet_noise(self, root):
        """Perturb only the self-play root prior, never the model output.

        AlphaZero-style exploration mixes a symmetric Dirichlet draw into the
        legal-action prior at the root.  ``total_concentration`` is divided by
        the variable S1 support size so the overall noise shape is comparable
        between states with different numbers of candidates.
        """
        self.root_noise_record = {
            "enabled": False,
            "epsilon": self.root_dirichlet_epsilon,
            "total_concentration": self.root_dirichlet_total_concentration,
        }
        if self.root_dirichlet_epsilon == 0.0 or not root.edges:
            return
        count = len(root.edges)
        alpha = self.root_dirichlet_total_concentration / count
        noise = self.np_rng.dirichlet(np.full(count, alpha, dtype=np.float64))
        raw = np.asarray([edge["P_eff"] for edge in root.edges], dtype=np.float64)
        noisy = (1.0 - self.root_dirichlet_epsilon) * raw + self.root_dirichlet_epsilon * noise
        noisy /= noisy.sum()
        for edge, value in zip(root.edges, noisy):
            edge["P_eff"] = float(value)
        self.root_noise_record = {
            "enabled": True,
            "epsilon": self.root_dirichlet_epsilon,
            "total_concentration": self.root_dirichlet_total_concentration,
            "per_action_alpha": float(alpha),
            "raw_prior_entropy": float(-np.sum(raw * np.log(np.maximum(raw, 1e-300)))),
            "noisy_prior_entropy": float(-np.sum(noisy * np.log(np.maximum(noisy, 1e-300)))),
        }

    def select_root_action(self, root, *, temperature: float = 0.0):
        """Choose a committed self-play action from root visit counts.

        ``temperature=0`` is deterministic most-visit evaluation.  Positive
        temperature samples from ``N^(1/tau)`` using the planner's seeded RNG.
        The returned probabilities are recorded for reproducibility only.
        """
        if not np.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be finite and non-negative")
        edges = root.edges
        if not edges:
            return None, None, []
        visits = np.asarray([edge["N"] for edge in edges], dtype=np.float64)
        if temperature <= 1e-8:
            index = max(
                range(len(edges)),
                key=lambda i: (
                    edges[i]["N"],
                    root.children[edges[i]["i"]].q
                    if edges[i]["i"] in root.children else -1e18,
                ),
            )
            probabilities = np.zeros(len(edges), dtype=np.float64)
            probabilities[index] = 1.0
        else:
            # Scaling cancels in normalization and keeps low-temperature powers
            # bounded by one, even with large visit counts.
            maximum = visits.max()
            weights = (np.power(visits / maximum, 1.0 / temperature)
                       if maximum > 0.0 else np.ones(len(edges), dtype=np.float64))
            probabilities = weights / weights.sum()
            index = int(self.np_rng.choice(len(edges), p=probabilities))
        return edges[index]["planning_action"], index, probabilities.tolist()

    def _expand(self, node):
        if self.support_mode == "sampled32":
            return super()._expand(node)
        if node.expanded:
            return
        if node.terminal:
            node.expanded = True
            return
        candidates = self.gen.generate(node.state)
        if not candidates:
            node.terminal = True
            node.expanded = True
            return
        xy = np.asarray([candidate.position for candidate in candidates], dtype=np.float64)
        features = M.build_features(node.state, xy, device=self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.policy.logits(features), 0)
        self.policy_calls += 1
        prior = probabilities.detach().cpu().numpy().astype(np.float64)
        prior /= prior.sum()
        node.M = len(candidates)
        node.policy_entropy = float(-(prior * np.log(np.maximum(prior, 1e-300))).sum())
        node.beta_entropy = node.policy_entropy
        node.unique_k = len(candidates)

        def planning_action(candidate):
            return RegionPlanningAction(
                charger_id=node.state.charger_id,
                target_kind="charging_point",
                target_id=candidate.candidate_id,
                target_index=None,
                target_position=(float(candidate.position[0]), float(candidate.position[1])),
                candidate_kind=candidate.kind,
                member_sensor_ids=tuple(int(x) for x in candidate.member_sensor_ids),
                recipient_count_at_generation=int(candidate.recipient_count),
                action_source="lpbts_s1_all_open",
            )

        node.edges = [
            {
                "i": index,
                "action": candidate,
                "planning_action": planning_action(candidate),
                "P": float(prior[index]),
                "beta": float(prior[index]),
                "count": 1,
                "P_eff": float(prior[index]),
                "N": 0,
                "W": 0.0,
            }
            for index, candidate in enumerate(candidates)
        ]
        node.expanded = True
        self.node_expansions += 1
        if node.parent is None:
            indices = np.arange(len(candidates), dtype=np.int64)
            self._root_full = {
                "M": len(candidates),
                "P": prior,
                "beta": prior.copy(),
                "draws": indices,
                "cands": candidates,
                "idx": indices,
                "counts": np.ones(len(candidates), dtype=np.int64),
                "p_eff": prior.copy(),
            }

    def search(self, root_state):
        self.node_expansions = 0
        self.step_calls = 0
        self.policy_calls = 0
        self.critic_calls = 0
        self.leaf_depths = []
        self.leaf_values = []
        self.early_descents = 0
        self.edge_tokens = 0
        self.sims_run = 0
        self._root_full = None
        self.env.begin_decision_legal_action_cache()
        try:
            root = self._make_node(
                root_state, 0, terminal=_structural_terminal(self.env, root_state)
            )
            self._expand(root)
            self._apply_root_dirichlet_noise(root)
            root.V = self._value(root)
            if root.terminal or not root.edges:
                self.last_root_record = None
                return None, root

            for _ in range(self.simulation_budget):
                self.sims_run += 1
                node, path = root, []
                while True:
                    if not node.expanded:
                        self._expand(node)
                    if node.terminal or node.depth >= self.max_depth or not node.edges:
                        value = node.V
                        leaf_depth = node.depth
                        break
                    edge = self._select(node)
                    if edge["N"] > 0 and any(other["N"] == 0 for other in node.edges):
                        self.early_descents += 1
                    path.append((node, edge))
                    self.edge_tokens += 1
                    child = node.children.get(edge["i"])
                    if child is None:
                        next_state = self.env.step(node.state, edge["planning_action"])
                        self.step_calls += 1
                        child = self._make_node(
                            next_state,
                            node.depth + 1,
                            parent=node,
                            action=edge["action"],
                            terminal=_structural_terminal(self.env, next_state),
                        )
                        child.V = self._value(child)
                        if child.terminal:
                            child.expanded = True
                        node.children[edge["i"]] = child
                        value = child.V
                        leaf_depth = child.depth
                        path.append((child, None))
                        break
                    node = child
                self.leaf_depths.append(leaf_depth)
                self.leaf_values.append(value)
                for visited_node, edge in path:
                    visited_node.visit_count += 1
                    visited_node.value_sum += value
                    if edge is not None:
                        edge["N"] += 1
                        edge["W"] += value

            total = sum(edge["N"] for edge in root.edges)
            search_policy = [edge["N"] / total for edge in root.edges]
            best_index = max(
                range(len(root.edges)),
                key=lambda index: (
                    root.edges[index]["N"],
                    root.children[root.edges[index]["i"]].q
                    if root.edges[index]["i"] in root.children else -1e18,
                ),
            )
            self.last_root_record = {
                "pi_search": search_policy,
                "selected_edge": best_index,
                "edges": root.edges,
                "root_V": root.V,
                "M": root.M,
                "policy_entropy": root.policy_entropy,
                "beta_entropy": root.beta_entropy,
                "unique_k": root.unique_k,
                "root_noise": self.root_noise_record,
                "full": self._root_full,
            }
            return root.edges[best_index]["planning_action"], root
        finally:
            self.env.end_decision_legal_action_cache()


__all__ = ["FixedSimulationPUCTPlanner", "SUPPORT_MODES"]
