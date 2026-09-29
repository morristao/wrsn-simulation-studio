"""Bootstrap teacher: handcrafted stop-point MCTS, used only to build the
imitation corpus for checkpoint A.

The teacher searches a 32-candidate stop-point set with PUCT (64 simulations,
depth 3) using the search environment's handcrafted urgency prior and leaf
evaluator. After checkpoint A it is never queried again: LP-BTS training
continues from its own search, and LP-BTS serving contains no teacher.
"""
from __future__ import annotations

import time

import numpy as np

from dynamic_stop_point_mcts_strategy import DynamicStopPointMCTSStrategy

from . import scenario as S

# Frozen teacher parameters (the planner seed is fixed, not the scenario seed).
TEACHER_KWARGS = {
    "charging_range": 30.0,
    "candidate_cap": 32,
    "mcts_num_simulations": 64,
    "mcts_max_depth": 3,
    "mcts_random_seed": 300,
    "puct_c": 1.5,
}


class TeacherStrategy(DynamicStopPointMCTSStrategy):
    """The teacher, recording the planning state and its chosen stop at every decision."""

    def __init__(self, simulator, kwargs=None):
        super().__init__(simulator, {**TEACHER_KWARGS, **(kwargs or {})})
        self.snapshots = []

    def select_next_sensor_to_charge(self, charger, sensors):
        state = self.state_adapter.extract_state(charger, sensors)
        snap = {
            "decision_index": self.decision_count,
            "current_time": float(state.current_time),
            "charger_position": [float(x) for x in state.charger_position],
            "charger_energy": float(state.charger_energy),
            "charger_max_energy": float(state.charger_max_energy),
            "sensor_energies": np.asarray(state.sensor_energies, dtype=np.float32).tolist(),
            "sensor_alive": np.asarray(state.sensor_alive, dtype=bool).tolist(),
            "alive": int(np.count_nonzero(state.sensor_alive)),
        }
        self.snapshots.append(snap)
        target = super().select_next_sensor_to_charge(charger, sensors)
        tr = self._selection_trace[-1] if self._selection_trace else None
        # pair the trace entry with THIS decision by simulation time; a mismatch
        # means the decision skipped the planner (e.g. no legal stop point)
        if tr is not None and abs(float(tr["time"]) - snap["current_time"]) < 1e-6:
            snap["chosen"] = {"x": tr["x"], "y": tr["y"],
                              "selected_action_id": str(tr["selected_action_id"]),
                              "legal_action_count": int(tr["legal_action_count"])}
        else:
            snap["chosen"] = None
        return target


def run_teacher_episode(seed: int, sim_time: float = S.HORIZON) -> dict:
    """One teacher episode on the seed-generated training scenario."""
    r = S.resolved_exp_for(S.SCALE, S.RATE, seed, sim_time)
    sim = S.build_simulator(r, TeacherStrategy, {})
    t0 = time.perf_counter()
    sim.run()
    summary = sim.data_logger.get_summary(sim)
    st = sim.route_strategy
    return {"seed": int(seed), "rate": S.RATE,
            "terminal_survival": float(summary["sensor_survival_rate"]),
            "decisions": len(st.snapshots), "secs": round(time.perf_counter() - t0, 1),
            "fallback": st.fallback_count,
            "charging_range": float(r["UAV_CHARGING_RANGE"]),
            "snapshots": st.snapshots}
