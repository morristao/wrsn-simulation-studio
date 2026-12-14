#!/usr/bin/env python3
"""Fresh-seed node8 vs low-yield eligibility filter full-horizon experiment.

This is an experiment-only comparison. It does not modify simulator physics or
the release planner. Generated worlds and traces stay under ignored results/.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lpbts import episodes as E, scenario as S, worlds as W
from lpbts.node_local import NodeLocalPlanner
from lpbts.root_pool import LearnedSelector
from lpbts.strategy import LPBTSStrategy
from scripts.run_candidate_experiment import make_simulator
from scripts.run_node8_comparison import (CHECKPOINT, CONFIG, ExperimentIncomplete,
    atomic_json, make_sim, stalled_window)
from scripts.run_stagnation_diagnosis import EligibleGenerator
import config as simulator_config


class FreshDiagnosisStrategy(LPBTSStrategy):
    def __init__(self, simulator, kwargs):
        super().__init__(simulator, kwargs)
        self.filtered = bool(kwargs["filtered"])
        if self.filtered:
            self.generator = EligibleGenerator(self.generator)
            self.search_env.candidate_generator = self.generator
        self.selector = kwargs["selector"]
        self.limit = float(kwargs["limit"])
        self.progress = Path(kwargs["progress"])
        self.episode_cpu_started = time.process_time()
        self.variant_label = "filtered5j" if self.filtered else "node8"

    def _new_planner(self):
        return NodeLocalPlanner(self.search_env, self.generator, self.policy, self.critic,
            selector=self.selector, pool_size=8, no_repeat=True, edge_budget=2048,
            max_depth=16, seed=300 + self.decision_count)

    def select_next_sensor_to_charge(self, charger, sensors):
        guard = CONFIG["experiment_guard"]
        current = float(self.simulator.current_time)
        if current >= self.limit:
            raise ExperimentIncomplete({"kind": "horizon", "time": current,
                                        "decisions": self.decision_count})
        times = [trace["sim_time"] for trace in self.traces] + [current]
        # Diagnostic early stop: five consecutive selections of the same action
        # with <=5 s total simulated-time progress. This avoids spending another
        # 24 full search budgets merely to confirm an already visible loop.
        if len(self.traces) >= 5:
            tail = self.traces[-5:]
            selected = [trace.get("selected_canonical_action_id") for trace in tail]
            if len(set(selected)) == 1 and times[-1] - times[-6] <= 5.0:
                raise ExperimentIncomplete({"kind": "repeat_loop_diagnostic", "time": current,
                    "decisions": self.decision_count, "window_actions": 5,
                    "advance_seconds": times[-1] - times[-6]})
        if stalled_window(times, guard["window_actions"], guard["minimum_advance_seconds"]):
            raise ExperimentIncomplete({"kind": "stalled", "time": current,
                "decisions": self.decision_count, "advance_seconds": times[-1] - times[-guard["window_actions"]-1]})
        if self.decision_count >= guard["maximum_decisions"] or time.process_time() - self.episode_cpu_started >= guard["maximum_cpu_seconds"]:
            raise ExperimentIncomplete({"kind": "resource_limit", "time": current,
                "decisions": self.decision_count, "cpu_seconds": time.process_time() - self.episode_cpu_started})
        if self.filtered:
            self.generator.reset_report()
        previous = len(self.traces)
        result = super().select_next_sensor_to_charge(charger, sensors)
        if len(self.traces) > previous:
            trace = self.traces[-1]
            trace["diagnosis_method"] = self.variant_label
            if self.filtered:
                trace["eligibility"] = dict(self.generator.report)
            atomic_json(self.progress, {"decisions": len(self.traces), "time": trace["sim_time"],
                "alive": trace["alive"], "method": self.variant_label,
                "eligibility": trace.get("eligibility")})
        return result


def create_reference(family, seed):
    horizon = 30000.0 if family == "uniform" else 20000.0
    # The A strategy is used only to construct and hash the initial state.
    sim, scenario = make_simulator(family, seed, "A", 2048)
    ref = {"family": family, "seed": seed, "horizon": horizon, "scenario": scenario}
    name = f"{family}_s{seed}"
    refs = ROOT / "results/stagnation_generalization/references"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / f"{name}.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2) + "\n")
    snapshot_dir = ROOT / "results/candidate_round1/snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {"runtime_config": {k: getattr(simulator_config, k) for k in S._CONFIG_OVERRIDE_KEYS
                                   if hasattr(simulator_config, k)}}
    (snapshot_dir / f"{name}_early.pkl").write_bytes(pickle.dumps(snapshot, protocol=pickle.HIGHEST_PROTOCOL))
    return ref


def run_one(ref, variant, output):
    torch.set_num_threads(1)
    family, seed = ref["family"], ref["seed"]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{family}_{seed}_{variant}.json"
    if target.exists():
        row = json.loads(target.read_text())
        if row.get("initial_state_sha256") != ref["scenario"]["initial_state_sha256"]:
            raise RuntimeError(f"cached state mismatch: {target}")
        return {"file": str(target), "status": row["status"], "cached": True}
    horizon = float(ref["horizon"])
    # Carry filtered cases just past the corresponding known failure region.
    # These are diagnostic prefixes, not terminal survival evaluations.
    limit = 1300.0 if family == "uniform" else 2600.0
    filtered = variant == "filtered5j"
    kwargs = {"policy": E.load_policy(), "critic": E.load_critic(),
        "selector": LearnedSelector(CHECKPOINT), "filtered": filtered, "limit": limit,
        "progress": out / f"{family}_{seed}_{variant}_progress.json",
        "policy_sha": hashlib.sha256(E.DEFAULT_POLICY.read_bytes()).hexdigest(),
        "critic_sha": hashlib.sha256(E.DEFAULT_CRITIC.read_bytes()).hexdigest()}
    sim = make_sim(ref, FreshDiagnosisStrategy, kwargs)
    wall, cpu = time.perf_counter(), time.process_time()
    stop = None
    try:
        sim.run()
    except ExperimentIncomplete as exc:
        stop = exc.reason
    elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
    strategy = sim.route_strategy
    summary = E.summary_row(sim.data_logger.get_summary(sim))
    row = {"family": family, "seed": seed, "variant": variant, "status": "completed" if stop is None else stop["kind"],
        "stop_reason": stop, "horizon": horizon, "diagnostic_cap": limit, "sim_time": float(sim.current_time),
        "wall_seconds": elapsed, "cpu_seconds": cpu_elapsed, "decisions": len(strategy.traces),
        "partial_alive_fraction": float(np.mean([s.is_alive() for s in sim.sensors])),
        "summary": summary, "traces": strategy.traces,
        "initial_state_sha256": ref["scenario"]["initial_state_sha256"],
        "filter": {"mean_energy_ratio_min": 0.99, "projected_sensor_energy_gain_max_j": 5.0} if filtered else None}
    atomic_json(target, row)
    return {"file": str(target), "status": row["status"], "sim_time": row["sim_time"],
        "alive": row["partial_alive_fraction"], "decisions": row["decisions"],
        "wall_seconds": elapsed, "cpu_seconds": cpu_elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/stagnation_generalization")
    parser.add_argument("--uniform-seeds", type=int, nargs="+", default=[703, 704])
    parser.add_argument("--clustered-seeds", type=int, nargs="+", default=[903, 904])
    parser.add_argument("--variants", nargs="+", choices=["node8", "filtered5j"], default=["node8", "filtered5j"])
    args = parser.parse_args()
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for family, seeds in (("uniform", args.uniform_seeds), ("clustered", args.clustered_seeds)):
        for seed in seeds:
            ref_file = ROOT / "results/stagnation_generalization/references" / f"{family}_s{seed}.json"
            ref = json.loads(ref_file.read_text()) if ref_file.exists() else create_reference(family, seed)
            for variant in args.variants:
                result = run_one(ref, variant, out)
                results.append(result)
                print(json.dumps(result), flush=True)
                atomic_json(out / "run_index.json", {"protocol": {"families": {"uniform": args.uniform_seeds,
                    "clustered": args.clustered_seeds}, "variants": args.variants, "horizons": {"uniform": 30000,
                    "clustered": 20000}, "diagnostic_caps": {"uniform": 1300, "clustered": 2600},
                    "early_repeat_stop": {"same_action_decisions": 5, "max_sim_time_advance_seconds": 5},
                    "edge_budget": 2048, "pool_size": 8,
                    "selector_sha256": E.sha256_of(CHECKPOINT), "policy_sha256": E.sha256_of(E.DEFAULT_POLICY),
                    "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC), "filter": {"mean_energy_ratio_min": 0.99,
                    "projected_sensor_energy_gain_max_j": 5.0}, "guard": CONFIG["experiment_guard"]}, "results": results})


if __name__ == "__main__":
    main()
