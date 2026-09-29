"""LP-BTS search: node-local proposal sampling + edge-budget PUCT.

At every newly reached tree state s:

  * build the full candidate universe C(s) (no cap, no heuristic ranking);
  * P_theta(.|s) = softmax of the proposal policy over all of C(s);
  * beta(.|s)    = (1 - eps) * Temper(P_theta, tau) + eps * Uniform(C(s));
  * draw K IID samples from beta WITH replacement; duplicates collapse to the
    unique sampled arms, and the draw multiplicities are kept;
  * the node's child edges are frozen for the rest of this search.

Sampling-corrected prior over the unique sampled arms:
  beta_hat(a) = count(a) / K,   P_eff(a) ∝ (beta_hat(a) / beta(a)) * P_theta(a)

Selection: Score(a) = Q(s,a) + c_puct * P_eff(a) * sqrt(N(s)+1) / (1+N(s,a)),
with Q of an unvisited edge set to V_phi(s) (critic first-play urgency).
Leaves are valued by the critic V_phi; terminal states by their exact
survival fraction. Transitions use the search environment's model.

Budget: one *edge token* per parent->child traversal, cached or newly
expanded alike; simulations keep starting while tokens < B_edge and a
started simulation always finishes. ``max_depth`` is a non-binding safety
ceiling. The executed action is the root edge with the most visits (ties
broken by the child's mean value).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from mcts.az_region_search_env import RegionPlanningAction

from . import model as M


class Node:
    __slots__ = ("state", "depth", "parent", "action", "visit_count", "value_sum",
                 "terminal", "V", "expanded", "edges", "children", "M", "policy_entropy",
                 "beta_entropy", "unique_k")

    def __init__(self, state, depth, parent=None, action=None, terminal=False):
        self.state = state; self.depth = depth; self.parent = parent; self.action = action
        self.visit_count = 0; self.value_sum = 0.0
        self.terminal = bool(terminal); self.V = 0.0; self.expanded = False
        self.edges = []          # list of dicts, frozen once expanded
        self.children = {}       # candidate index -> Node
        self.M = 0; self.policy_entropy = 0.0; self.beta_entropy = 0.0; self.unique_k = 0

    @property
    def q(self):
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0


def _structural_terminal(env, state):
    checker = getattr(env, "_is_nonterminal_live_state", None)
    if callable(checker):
        return not checker(state)
    return env.is_terminal(state)


class LPBTSPlanner:
    def __init__(self, search_env, generator, policy, critic, *, edge_budget=2048,
                 max_depth=16, k=32, tau=1.0, epsilon=0.05, c_puct=1.5, seed=0,
                 device=None):
        self.env = search_env; self.gen = generator
        self.policy = policy.eval(); self.critic = critic.eval()
        self.edge_budget = float(edge_budget); self.max_depth = int(max_depth)
        self.K = int(k); self.tau = float(tau); self.epsilon = float(epsilon)
        self.c_puct = float(c_puct); self.device = device
        self.np_rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
        self.last_root_record = None
        self.node_expansions = 0; self.step_calls = 0; self.policy_calls = 0
        self.critic_calls = 0; self.leaf_depths = []; self.leaf_values = []
        self.early_descents = 0; self.edge_tokens = 0; self.sims_run = 0
        self._root_full = None

    # -- node expansion: C(s) -> P -> beta -> sample K --------------------
    def _expand(self, node):
        if node.expanded:
            # once a node has its sampled child set, it is frozen for this search
            return
        if node.terminal:
            node.expanded = True; return
        cands = self.gen.generate(node.state)
        if not cands:
            node.terminal = True; node.expanded = True; return
        xy = np.asarray([c.position for c in cands], dtype=np.float64)
        feats = M.build_features(node.state, xy, device=self.device)
        with torch.no_grad():
            logits = self.policy.logits(feats)
            P = torch.softmax(logits, 0)
        self.policy_calls += 1
        p = P.detach().cpu().numpy().astype(np.float64)
        n_cand = len(p)
        tempered = np.exp((np.log(np.maximum(p, 1e-300))) / self.tau)
        tempered /= tempered.sum()
        beta = (1.0 - self.epsilon) * tempered + self.epsilon / n_cand
        beta = beta / beta.sum()
        draws = self.np_rng.choice(n_cand, size=self.K, replace=True, p=beta)
        idx, counts = np.unique(draws, return_counts=True)
        beta_hat = counts / float(self.K)
        w = (beta_hat / np.maximum(beta[idx], 1e-300)) * p[idx]
        s = w.sum()
        p_eff = (w / s) if s > 0 else np.full(len(idx), 1.0 / len(idx))
        node.M = n_cand
        node.policy_entropy = float(-(p * np.log(np.maximum(p, 1e-300))).sum())
        node.beta_entropy = float(-(beta * np.log(np.maximum(beta, 1e-300))).sum())
        node.unique_k = int(len(idx))

        def planning_action(c):
            return RegionPlanningAction(
                charger_id=node.state.charger_id, target_kind="charging_point",
                target_id=c.candidate_id, target_index=None,
                target_position=(float(c.position[0]), float(c.position[1])),
                candidate_kind=c.kind,
                member_sensor_ids=tuple(int(x) for x in c.member_sensor_ids),
                recipient_count_at_generation=int(c.recipient_count),
                action_source="lpbts_node_local_sample")
        node.edges = [{"i": int(j), "action": cands[int(j)],
                       "planning_action": planning_action(cands[int(j)]),
                       "P": float(p[int(j)]),
                       "beta": float(beta[int(j)]), "count": int(cc),
                       "P_eff": float(pe), "N": 0, "W": 0.0}
                      for j, cc, pe in zip(idx, counts, p_eff)]
        node.expanded = True
        self.node_expansions += 1
        if node.parent is None:
            self._root_full = {"M": n_cand, "P": p, "beta": beta, "draws": draws,
                               "cands": cands, "idx": idx, "counts": counts, "p_eff": p_eff}

    def _value(self, node):
        if node.terminal:
            alive = int(np.count_nonzero(node.state.sensor_alive))
            return alive / max(1, len(node.state.sensor_ids))
        feats = M.build_features(node.state, None, device=self.device)
        with torch.no_grad():
            v = float(self.critic(feats))
        self.critic_calls += 1
        return v

    def _select(self, node):
        best, best_score = None, -float("inf")
        sqrt_n = math.sqrt(node.visit_count + 1.0)
        for e in node.edges:
            child = node.children.get(e["i"])
            q = child.q if (child is not None and child.visit_count > 0) else node.V
            u = self.c_puct * e["P_eff"] * sqrt_n / (1.0 + e["N"])
            score = q + u
            if score > best_score:
                best_score, best = score, e
        return best

    def search(self, root_state):
        self.node_expansions = 0; self.step_calls = 0; self.policy_calls = 0
        self.critic_calls = 0; self.leaf_depths = []; self.leaf_values = []
        self.early_descents = 0; self.edge_tokens = 0; self.sims_run = 0
        self._root_full = None
        self.env.begin_decision_legal_action_cache()
        root = Node(root_state, 0, terminal=_structural_terminal(self.env, root_state))
        self._expand(root)
        root.V = self._value(root)
        if root.terminal or not root.edges:
            self.last_root_record = None
            self.env.end_decision_legal_action_cache()
            return None, root

        while self.edge_tokens < self.edge_budget:
            self.sims_run += 1
            node, path = root, []
            while True:
                if not node.expanded:
                    # every newly reached tree state gets its own C(s), policy,
                    # beta and node-local sample, the first time search descends into it
                    self._expand(node)
                if node.terminal or node.depth >= self.max_depth or not node.edges:
                    value = node.V; break
                e = self._select(node)
                if e["N"] > 0 and any(x["N"] == 0 for x in node.edges):
                    self.early_descents += 1
                path.append((node, e))
                self.edge_tokens += 1          # one token per parent->child traversal
                child = node.children.get(e["i"])
                if child is None:
                    nxt = self.env.step(node.state, e["planning_action"])
                    self.step_calls += 1
                    child = Node(nxt, node.depth + 1, parent=node, action=e["action"],
                                 terminal=_structural_terminal(self.env, nxt))
                    child.V = self._value(child)
                    if child.terminal:
                        child.expanded = True
                    node.children[e["i"]] = child
                    self.leaf_depths.append(child.depth); self.leaf_values.append(child.V)
                    value = child.V
                    path.append((child, None))
                    break
                node = child
            for n, e in path:
                n.visit_count += 1; n.value_sum += value
                if e is not None:
                    e["N"] += 1; e["W"] += value

        total = sum(e["N"] for e in root.edges)
        pi = [e["N"] / total if total > 0 else 1.0 / len(root.edges) for e in root.edges]
        best_i = max(range(len(root.edges)),
                     key=lambda i: (root.edges[i]["N"],
                                    root.children[root.edges[i]["i"]].q
                                    if root.edges[i]["i"] in root.children else -1e18))
        self.last_root_record = {"pi_search": pi, "selected_edge": best_i,
                                 "edges": root.edges, "root_V": root.V,
                                 "M": root.M, "policy_entropy": root.policy_entropy,
                                 "beta_entropy": root.beta_entropy, "unique_k": root.unique_k,
                                 "full": self._root_full}
        self.env.end_decision_legal_action_cache()
        return root.edges[best_i]["planning_action"], root
