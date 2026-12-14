#!/usr/bin/env python3
"""Short matched node8 diagnostic: original selector vs low-yield eligibility filter.

The filter is an experiment-only candidate eligibility rule. It removes a stop
only when its projected recipients average >=99% energy and the total sensor
energy delivered by an ideal full charge is <5 J. No simulator physics change.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpbts import episodes as E
from lpbts.node_local import NodeLocalPlanner
from lpbts.root_pool import LearnedSelector
from lpbts.strategy import LPBTSStrategy
from mcts.az_region_search_env import RegionPlanningAction
from scripts.run_node8_comparison import (CHECKPOINT, CONFIG, ExperimentIncomplete,
    atomic_json, make_sim, reference_path, stalled_window)

FILTER = {"mean_energy_ratio_min": 0.99, "projected_sensor_energy_gain_max_j": 5.0}


class EligibleGenerator:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.report = {"calls": 0, "candidates_seen": 0, "excluded": 0,
                       "empty_filtered_nodes": 0, "last_node": None}

    def reset_report(self):
        self.report = {"calls": 0, "candidates_seen": 0, "excluded": 0,
                       "empty_filtered_nodes": 0, "last_node": None}

    def generate(self, state):
        candidates = self.wrapped.generate(state)
        self.report["calls"] += 1
        self.report["candidates_seen"] += len(candidates)
        if not candidates:
            return candidates
        pos = np.asarray(state.sensor_positions, dtype=float)
        energy = np.asarray(state.sensor_energies, dtype=float)
        maximum = np.maximum(np.asarray(state.sensor_max_energies, dtype=float), 1e-9)
        alive = np.asarray(state.sensor_alive, dtype=bool)
        rates = np.asarray(state.metadata.get("sensor_consumption_rates", ()), dtype=float)
        if rates.shape != energy.shape:
            rates = np.full_like(energy, float(state.sensor_consumption_rate or 0.0))
        velocity = max(float(state.charger_velocity or 0.0), 1e-9)
        power = float(state.charging_power)
        lam = float(state.metadata.get("charging_lambda", 36.0))
        beta = float(state.metadata.get("charging_beta", 30.0))
        xy = np.asarray([candidate.position for candidate in candidates], dtype=float)
        distances = np.linalg.norm(xy[:, None, :] - pos[None, :, :], axis=2)
        travel = np.linalg.norm(xy - np.asarray(state.charger_position), axis=1) / velocity
        arrival = np.maximum(0.0, energy[None, :] - rates[None, :] * travel[:, None])
        recipients = alive[None, :] & (arrival > 0.0) & (distances <= float(state.charging_range))
        counts = recipients.sum(axis=1)
        ratios = arrival / maximum[None, :]
        mean_ratio = np.divide((ratios * recipients).sum(axis=1), counts,
            out=np.zeros(len(candidates), dtype=float), where=counts > 0)
        per_sensor_rate = (lam / np.square(distances + beta)) * np.divide(power, counts,
            out=np.zeros(len(candidates), dtype=float), where=counts > 0)[:, None]
        charge_times = np.divide(maximum[None, :] - arrival, per_sensor_rate,
            out=np.zeros_like(arrival), where=per_sensor_rate > 0)
        dwell = np.where(recipients, charge_times, 0.0).max(axis=1)
        after_drain = np.maximum(0.0, arrival - rates[None, :] * dwell[:, None])
        expected_gain = (np.maximum(0.0, maximum[None, :] - after_drain) * recipients).sum(axis=1)
        excluded = (counts > 0) & (mean_ratio >= FILTER["mean_energy_ratio_min"]) & \
                   (expected_gain < FILTER["projected_sensor_energy_gain_max_j"])
        kept = [candidate for candidate, reject in zip(candidates, excluded) if not reject]
        removed = [{"position": [float(xy[i, 0]), float(xy[i, 1])],
            "recipient_count": int(counts[i]), "mean_energy_ratio": float(mean_ratio[i]),
            "expected_gain_j": float(expected_gain[i])}
            for i in np.flatnonzero(excluded)[:8]]
        self.report["excluded"] += len(removed)
        self.report["excluded"] += max(0, int(excluded.sum()) - len(removed))
        if not kept:
            # Avoid converting selector pruning into a synthetic terminal state.
            self.report["empty_filtered_nodes"] += 1
            kept = candidates
        node_report = {"candidate_count": len(candidates), "retained_count": len(kept),
            "excluded_count": int(excluded.sum()), "excluded_examples": removed}
        self.report["last_node"] = node_report
        if self.report["calls"] == 1:
            self.report["root_node"] = node_report
        return kept


class DiagnosisStrategy(LPBTSStrategy):
    def __init__(self, simulator, kwargs):
        super().__init__(simulator, kwargs)
        self.filtered = bool(kwargs.get("filtered", False))
        if self.filtered:
            self.generator = EligibleGenerator(self.generator)
            self.search_env.candidate_generator = self.generator
        self.selector = kwargs["selector"]
        self.max_time = float(kwargs["max_time"])
        self.progress_path = Path(kwargs["progress_path"])
        self.variant_label = "filtered" if self.filtered else "original"

    def _new_planner(self):
        return NodeLocalPlanner(self.search_env, self.generator, self.policy, self.critic,
            selector=self.selector, pool_size=8, no_repeat=True, edge_budget=2048,
            max_depth=16, seed=300 + self.decision_count)

    def select_next_sensor_to_charge(self, charger, sensors):
        current = float(self.simulator.current_time)
        if current >= self.max_time:
            raise ExperimentIncomplete({"kind": "short_horizon", "time": current,
                                        "decisions": self.decision_count})
        guard = CONFIG["experiment_guard"]
        times = [trace["sim_time"] for trace in self.traces] + [current]
        if stalled_window(times, guard["window_actions"], guard["minimum_advance_seconds"]):
            raise ExperimentIncomplete({"kind": "stalled", "time": current,
                "decisions": self.decision_count, "window": guard["window_actions"],
                "advance_seconds": times[-1] - times[-guard["window_actions"]-1]})
        if self.filtered:
            self.generator.reset_report()
        target = super().select_next_sensor_to_charge(charger, sensors)
        self.traces[-1]["diagnosis_method"] = self.variant_label
        if self.filtered:
            self.traces[-1]["eligibility"] = dict(self.generator.report)
            edge = self.traces[-1]["sampled"][self.traces[-1]["selected_edge"]]
            self.traces[-1]["selected_action_details"] = {"position": edge["xy"],
                "recipient_count": edge["recipients"], "candidate_score": edge["score"]}
        atomic_json(self.progress_path, {"decision": len(self.traces),
            "sim_time": self.traces[-1]["sim_time"], "alive": self.traces[-1]["alive"],
            "selected_action": self.traces[-1]["selected_canonical_action_id"],
            "eligibility": self.traces[-1].get("eligibility"),
            "search": self.traces[-1]["search"]})
        return target


def run_one(family, seed, variant, out, max_time):
    torch.set_num_threads(1)
    ref = json.loads(reference_path(family, seed).read_text())
    snap_path = ROOT / "results/candidate_round1/snapshots" / f"{family}_s{seed}_early.pkl"
    snapshot = pickle.loads(snap_path.read_bytes())
    import config as simulator_config
    for key, value in snapshot["runtime_config"].items():
        setattr(simulator_config, key, value)
    filtered = variant == "filtered"
    kwargs = {"policy": E.load_policy(), "critic": E.load_critic(),
        "selector": LearnedSelector(CHECKPOINT), "filtered": filtered, "max_time": max_time,
        "progress_path": out / f"{family}_{seed}_{variant}_progress.json",
        "policy_sha": hashlib.sha256(E.DEFAULT_POLICY.read_bytes()).hexdigest(),
        "critic_sha": hashlib.sha256(E.DEFAULT_CRITIC.read_bytes()).hexdigest()}
    sim = make_sim(ref, DiagnosisStrategy, kwargs)
    started = time.perf_counter()
    stop = None
    try:
        sim.run()
    except ExperimentIncomplete as exc:
        stop = exc.reason
    strategy = sim.route_strategy
    value = {"family": family, "seed": seed, "variant": variant,
        "max_sim_time": max_time, "filter": FILTER if filtered else None,
        "status": "completed" if stop is None else stop["kind"], "stop_reason": stop,
        "sim_time": float(sim.current_time), "wall_seconds": time.perf_counter() - started,
        "decisions": len(strategy.traces), "traces": strategy.traces,
        "partial_alive_fraction": float(np.mean([sensor.is_alive() for sensor in sim.sensors])),
        "summary": E.summary_row(sim.data_logger.get_summary(sim)),
        "initial_state_sha256": ref["scenario"]["initial_state_sha256"]}
    target = out / f"{family}_{seed}_{variant}.json"
    atomic_json(target, value)
    return {"file": str(target), "status": value["status"], "decisions": value["decisions"],
            "sim_time": value["sim_time"], "wall_seconds": value["wall_seconds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/stagnation_diagnosis_v2")
    parser.add_argument("--min-gain-j", type=float, default=5.0,
                        help="exclude if projected total sensor gain is below this many joules")
    parser.add_argument("--min-mean-energy-ratio", type=float, default=0.99)
    args = parser.parse_args()
    if args.min_gain_j < 0 or not 0 <= args.min_mean_energy_ratio <= 1:
        parser.error("thresholds must be nonnegative and the energy ratio must be in [0, 1]")
    FILTER["projected_sensor_energy_gain_max_j"] = args.min_gain_j
    FILTER["mean_energy_ratio_min"] = args.min_mean_energy_ratio
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Same archived states that exhibited clear stagnation in the prior run.
    tasks = [("uniform", 701, 1046.1823373951383),
             ("clustered", 900, 2116.8476049871942)]
    jobs = [(family, seed, "filtered", out, limit)
            for family, seed, limit in tasks]
    results = []
    for family, seed, variant, directory, limit in jobs:
        path = directory / f"{family}_{seed}_{variant}.json"
        if path.exists():
            row = json.loads(path.read_text())
            results.append({"file": str(path), "status": row["status"],
                "decisions": row["decisions"], "sim_time": row["sim_time"], "cached": True})
            continue
        result = run_one(family, seed, variant, directory, limit)
        results.append(result)
        print(json.dumps(result), flush=True)
    atomic_json(out / "run_index.json", {"protocol": {"seeds": tasks, "shared_start_states": True,
        "baseline_source": "results/node8_comparison_v2/episodes/*_node8.json (same seeds, previously observed stall)",
        "edge_budget": 2048, "pool_size": 8, "selector_sha256": "fea381d3583f2c4047156fdac613dbaefe44a8c4d21f0ab85f406956a0a25106",
        "mean_energy_ratio_min": args.min_mean_energy_ratio,
        "projected_sensor_energy_gain_max_j": args.min_gain_j,
        "filter": FILTER, "max_simulated_time": "uniform 1046.18s; clustered 2116.85s (event loop may stop after that time)",
        "stagnation_guard": CONFIG["experiment_guard"]}, "results": results})


if __name__ == "__main__":
    main()
