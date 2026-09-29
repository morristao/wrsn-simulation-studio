"""Shared helpers for the LP-BTS training scripts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mcts.az_state_adapter import PlanningState, StateAdapter
from nn.region_charging_candidates import RegionCandidateGenerator

from . import scenario as S
from .teacher import TeacherStrategy


def parse_seeds(text: str) -> list[int]:
    """'1000-1119' or '800,801,805' or a mix: '800-809,900'."""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def load_json(path):
    return json.loads(Path(path).read_text())


class StateInjector:
    """Rebuild a live planning state from a stored snapshot.

    A training-scenario simulator for the episode's seed is built once; each
    call writes the stored energies, alive flags, charger pose/energy and time
    into it and extracts the state through the live ``StateAdapter``. Features
    therefore use the same effective per-sensor consumption rates as serving.
    """

    def __init__(self, seed: int, rate: float = S.RATE):
        r = S.resolved_exp_for(S.SCALE, rate, int(seed), S.HORIZON)
        self.sim = S.build_simulator(r, TeacherStrategy, {})
        self.adapter = StateAdapter(self.sim)
        self.charger = self.sim.chargers[0]
        self.gen = RegionCandidateGenerator(charging_range=30.0, hard_cap=10 ** 9,
                                            full_candidate_mode=True)

    def inject(self, energies, alive, charger_position, charger_energy, current_time):
        for s, e, a in zip(self.sim.sensors, energies, alive):
            s.set_energy(float(e)); s.set_alive(bool(a))
        self.charger.set_position(tuple(map(float, charger_position)))
        self.charger.energy = float(charger_energy)
        self.sim.current_time = float(current_time)
        return self.adapter.extract_state(self.charger, self.sim.sensors)

    def from_teacher_snapshot(self, d):
        return self.inject(d["sensor_energies"], d["sensor_alive"], d["charger_position"],
                           d["charger_energy"], d["current_time"])

    def from_search_trace(self, t):
        return self.inject(t["snapshot"]["sensor_energies"], t["snapshot"]["sensor_alive"],
                           t["charger"]["position"], t["charger"]["energy"], t["sim_time"])


class InjectorCache(dict):
    def get_for(self, seed: int, rate: float = S.RATE) -> StateInjector:
        if seed not in self:
            self[seed] = StateInjector(seed, rate)
        return self[seed]


def state_from_trace(ep: dict, tr: dict) -> PlanningState:
    """Planning state rebuilt from an episode row + one search trace, without a
    simulator (used by the critic trainer). Per-sensor rates are the episode's
    stored base consumption rates."""
    n = len(ep["sensor_positions"])
    return PlanningState(
        current_time=tr["sim_time"], end_time=20000.0, sensor_ids=tuple(range(n)),
        sensor_positions=np.asarray(ep["sensor_positions"], dtype=np.float64),
        sensor_energies=np.asarray(tr["snapshot"]["sensor_energies"], dtype=np.float64),
        sensor_max_energies=np.asarray(ep["sensor_max_energies"], dtype=np.float64),
        sensor_alive=np.asarray(tr["snapshot"]["sensor_alive"], dtype=bool),
        charger_id=0, charger_position=tuple(tr["charger"]["position"]),
        charger_energy=tr["charger"]["energy"], charger_max_energy=tr["charger"]["max_energy"],
        base_position=(500.0, 500.0), charger_velocity=5.0,
        charging_range=ep["charging_range"], charging_power=10.0, charging_efficiency=0.9,
        sensor_consumption_rate=None,
        metadata={"sensor_consumption_rates": tuple(ep["sensor_consumption_rates"])})
