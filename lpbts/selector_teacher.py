"""Offline, approximate beam teacher for root-pool membership distillation.

All root candidates receive an actual one-step transition and critic value.
Subsequent beam expansion is restricted and heuristic: labels describe this
teacher's elite route sample, not action optimality or impossibility.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from mcts.az_region_search_env import RegionPlanningAction, recompute_recipients
from . import model as M


TEACHER_CONFIG = {"depth": 4, "beam_width": 8, "expansion_width": 64,
    "elite_routes": 8, "value": "frozen_critic_or_exact_terminal_survival",
    "beam_diversity": "at_most_one_prefix_per_first_action",
    "deeper_candidates": "half_root_one_step_value_half_current_deficit_ttd_per_travel",
    "target": "frequency_of_position_in_final_elite_routes",
    "negative_meaning": "absent_from_approximate_elite_sample_not_proven_bad"}


@dataclass
class Route:
    state: object
    path: tuple
    value: float


def action_at(state, candidate):
    indices = recompute_recipients(state, candidate.position)
    if not indices:
        return None
    return RegionPlanningAction(charger_id=state.charger_id, target_kind="charging_point",
        target_id=candidate.candidate_id, target_index=None, target_position=candidate.position,
        candidate_kind=candidate.kind,
        member_sensor_ids=tuple(int(state.sensor_ids[i]) for i in indices),
        recipient_count_at_generation=len(indices), action_source="offline_beam_teacher")


def elite_targets(routes, count):
    """Soft empirical path membership; an unobserved action is not implied bad."""
    targets = np.zeros(count, dtype=np.float32)
    for route in routes:
        targets[list(set(route.path))] += 1 / len(routes)
    return targets


class BeamTeacher:
    def __init__(self, env, critic, config=None):
        self.env = env
        self.critic = critic.eval()
        self.cfg = {**TEACHER_CONFIG, **(config or {})}
        if self.cfg["expansion_width"] < 2 or min(self.cfg[k] for k in
                ("depth", "beam_width", "elite_routes")) < 1:
            raise ValueError("invalid teacher widths/depth")
        self.transitions = self.critic_calls = 0

    def value(self, state):
        if not self.env._is_nonterminal_live_state(state):
            return float(np.mean(state.sensor_alive))
        self.critic_calls += 1
        with torch.no_grad():
            return float(self.critic(M.build_features(state)))

    def retain(self, routes, candidates):
        ordered = sorted(routes, key=lambda r: (-r.value, tuple(
            candidates[i].canonical_action_id for i in r.path)))
        kept, first = [], set()
        for r in ordered:
            if r.path[0] in first:
                continue
            first.add(r.path[0])
            kept.append(r)
            if len(kept) == self.cfg["beam_width"]:
                break
        return kept

    def continuation_indices(self, route, candidates, root_values, coverage):
        state = route.state
        alive = np.asarray(state.sensor_alive)
        energy = np.asarray(state.sensor_energies)
        maximum = np.maximum(np.asarray(state.sensor_max_energies), 1e-9)
        rates = np.asarray(state.metadata.get("sensor_consumption_rates", ()), dtype=float)
        if rates.shape != energy.shape:
            rates = np.full_like(energy, float(state.sensor_consumption_rate or 0))
        ttd = energy / np.maximum(rates, 1e-9)
        urgency = alive * (1 - np.clip(energy / maximum, 0, 1)) / (60 + np.maximum(ttd, 0))
        xy = np.asarray([c.position for c in candidates])
        travel = np.linalg.norm(xy - state.charger_position, axis=1) / max(state.charger_velocity, 1e-9)
        scores = (coverage @ urgency) / (60 + travel)
        available = [i for i in range(len(candidates)) if i not in route.path
                     and np.any(coverage[i] & alive)]
        key = lambda i: candidates[i].canonical_action_id
        half = self.cfg["expansion_width"] // 2
        root_order = sorted(available, key=lambda i: (-root_values[i], key(i)))
        current_order = sorted(available, key=lambda i: (-scores[i], key(i)))
        chosen = list(dict.fromkeys(root_order[:half] + current_order[:half]))
        # Fill duplicate slots, preserving a deterministic current-state ranking.
        chosen = list(dict.fromkeys(chosen + current_order))[:self.cfg["expansion_width"]]
        return chosen

    def search(self, state, candidates):
        self.transitions = self.critic_calls = 0
        if not candidates:
            raise ValueError("teacher requires nonempty root candidates")
        xy = np.asarray([c.position for c in candidates], dtype=np.float64)
        pos = np.asarray(state.sensor_positions, dtype=np.float64)
        coverage = np.linalg.norm(xy[:, None] - pos[None], axis=2) <= state.charging_range
        root_values = np.full(len(candidates), -np.inf)
        first_routes = []
        for i, c in enumerate(candidates):
            action = action_at(state, c)
            if action is None:
                raise ValueError("root candidate must cover a live sensor")
            nxt = self.env.step(state, action)
            self.transitions += 1
            value = self.value(nxt)
            root_values[i] = value
            first_routes.append(Route(nxt, (i,), value))
        beam = self.retain(first_routes, candidates)
        completed = []
        for _ in range(1, self.cfg["depth"]):
            expanded = []
            for route in beam:
                if not self.env._is_nonterminal_live_state(route.state):
                    completed.append(route)
                    continue
                indices = self.continuation_indices(route, candidates, root_values, coverage)
                if not indices:
                    completed.append(route)
                for i in indices:
                    action = action_at(route.state, candidates[i])
                    nxt = self.env.step(route.state, action)
                    self.transitions += 1
                    expanded.append(Route(nxt, (*route.path, i), self.value(nxt)))
            if not expanded:
                beam = []
                break
            beam = self.retain(expanded, candidates)
        final = self.retain(completed + beam, candidates)[:self.cfg["elite_routes"]]
        if not final:
            raise RuntimeError("teacher produced no route")
        targets = elite_targets(final, len(candidates))
        return {"targets": targets, "observed": np.ones(len(candidates), dtype=bool),
            "root_values": root_values,
            "routes": [{"indices": list(r.path), "value": r.value,
                "end_time": float(r.state.current_time),
                "alive": int(np.count_nonzero(r.state.sensor_alive))} for r in final],
            "transitions": self.transitions, "critic_calls": self.critic_calls,
            "root_actions_evaluated": len(first_routes), "config": dict(self.cfg)}
