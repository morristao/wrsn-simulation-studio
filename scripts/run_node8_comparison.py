#!/usr/bin/env python3
"""Full closed-loop comparison: release, root32 and node8.

Reuse audited release episodes, run both new methods on exactly those initial
worlds, and measure fresh serial matched-state timings for all three methods.
"""
import os
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import pickle
import platform
import subprocess
import time
import zipfile
import numpy as np
import torch
import networkx

from lpbts import episodes as E, scenario as S, worlds as W, model as M
from lpbts.search import LPBTSPlanner
from lpbts.strategy import LPBTSStrategy
from lpbts.root_pool import LearnedSelector, RootPoolPlanner
from lpbts.node_local import NodeLocalPlanner
from lpbts.candidate_experiment import tree_diagnostics
from alive_auc import alive_auc_from_logger
import config as simulator_config

REFERENCE = ROOT / "results/candidate_round1"
CHECKPOINT = ROOT / "checkpoints/trained/selector_pilot_v1/selector.pt"
FAMILIES = {"uniform": [700, 701, 702], "clustered": [900, 901, 902]}
CONFIG = {"edge_budget": 2048, "max_depth": 16, "node8_size": 8, "root32_size": 32,
    "new_methods_no_repeat": True, "node_prior": "frozen_policy_on_retained_actions",
    "selector_training": "frozen_selector_pilot_v1_epoch54_no_retraining",
    "experiment_guard": {"window_actions": 24, "minimum_advance_seconds": 30.,
                         "maximum_decisions": 1024, "maximum_cpu_seconds": 7200.}}


class ExperimentIncomplete(RuntimeError):
    def __init__(self, reason):
        super().__init__(str(reason))
        self.reason = reason


def stalled_window(times, window=24, minimum_advance=30.):
    """An experiment stop classification, never a change to selected actions."""
    return len(times) >= window + 1 and times[-1] - times[-window-1] <= minimum_advance


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def reference_path(family, seed):
    return REFERENCE / "episodes" / f"{family}_s{seed}_A.json"


def verify_reference():
    manifest = json.loads((REFERENCE / "manifest.json").read_text())
    inventory = json.loads((ROOT / "docs/experiments/candidate_round1_artifacts.json").read_text())
    # Every original source dependency still matches, including reference wrapper.
    for path, digest in manifest["source_files"].items():
        if E.sha256_of(ROOT / path) != digest:
            raise RuntimeError(f"reference source changed: {path}")
    for key, current in (("torch", str(torch.__version__)), ("numpy", np.__version__), ("networkx", networkx.__version__)):
        if manifest[key] != current:
            raise RuntimeError(f"reference numerical runtime changed: {key}")
    for key, path in (("policy_sha256", E.DEFAULT_POLICY), ("critic_sha256", E.DEFAULT_CRITIC)):
        if E.sha256_of(path) != manifest[key]:
            raise RuntimeError(f"reference checkpoint changed: {key}")
    if E.sha256_of(CHECKPOINT) != "fea381d3583f2c4047156fdac613dbaefe44a8c4d21f0ab85f406956a0a25106":
        raise RuntimeError("selector differs from the frozen pilot checkpoint")
    hashes = {}
    for family, seeds in FAMILIES.items():
        for seed in seeds:
            path = reference_path(family, seed)
            digest = E.sha256_of(path)
            if digest != inventory[str(path.relative_to(ROOT))]["sha256"]:
                raise RuntimeError("reference artifact hash mismatch")
            snapshot = REFERENCE / "snapshots" / f"{family}_s{seed}_early.pkl"
            if E.sha256_of(snapshot) != inventory[str(snapshot.relative_to(ROOT))]["sha256"]:
                raise RuntimeError("reference snapshot hash mismatch")
            row = json.loads(path.read_text())
            if row["variant"] != "A" or row["pilot"] or row["edge_budget"] != 2048 or row["fallback"]:
                raise RuntimeError("invalid reference episode")
            guard = CONFIG["experiment_guard"]
            if row["cpu_seconds"] >= guard["maximum_cpu_seconds"] or row["decisions"] >= guard["maximum_decisions"]:
                raise RuntimeError("reference would violate experiment resource guard")
            times = [t["sim_time"] for t in row["traces"]]
            if any(stalled_window(times[:i], guard["window_actions"], guard["minimum_advance_seconds"])
                   for i in range(guard["window_actions"] + 1, len(times) + 1)):
                raise RuntimeError("reference would trigger stagnation guard")
            hashes[str(path.relative_to(ROOT))] = digest
    return hashes


def seal(out, workers):
    reference_hashes = verify_reference()
    paths = [p for folder in ("lpbts", "simulator", "tests") for p in (ROOT / folder).rglob("*.py")]
    paths += [ROOT / "scripts/run_node8_comparison.py", ROOT / "docs/experiments/node8_comparison_protocol.md"]
    sources = {str(p.relative_to(ROOT)): E.sha256_of(p) for p in sorted(paths)}
    digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    value = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_files": sources,
        "implementation_sha256": digest, "reference_episode_hashes": reference_hashes,
        "reference_manifest_sha256": E.sha256_of(REFERENCE / "manifest.json"),
        "selector_sha256": E.sha256_of(CHECKPOINT), "policy_sha256": E.sha256_of(E.DEFAULT_POLICY),
        "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC), "config": CONFIG, "families": FAMILIES,
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "numpy": np.__version__, "networkx": networkx.__version__, "threads": 1},
        "episode_workers": workers}
    target = out / "manifest.json"
    if target.exists():
        old = json.loads(target.read_text())
        for key in ("implementation_sha256", "reference_episode_hashes", "selector_sha256",
                    "policy_sha256", "critic_sha256", "config", "families", "runtime"):
            if old[key] != value[key]:
                raise RuntimeError(f"incompatible resume: {key}")
        return old
    atomic_json(target, value)
    (out / "requirements.freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(ROOT / path, path)
    return value


def planner_for(variant, strategy, decision_count):
    args = (strategy.search_env, strategy.generator, strategy.policy, strategy.critic)
    cfg = {"edge_budget": 2048, "max_depth": 16, "seed": 300 + decision_count}
    if variant == "release":
        return LPBTSPlanner(*args, **cfg)
    cls, size = (RootPoolPlanner, 32) if variant == "root32" else (NodeLocalPlanner, 8)
    return cls(*args, selector=strategy.selector, pool_size=size, no_repeat=True, **cfg)


class ComparisonStrategy(LPBTSStrategy):
    def __init__(self, sim, kwargs):
        super().__init__(sim, kwargs)
        self.variant = kwargs["variant"]
        self.selector = kwargs["selector"]
        self.progress = kwargs.get("progress")
        self.episode_cpu_started = time.process_time()

    def _new_planner(self):
        self._last_planner = planner_for(self.variant, self, self.decision_count)
        return self._last_planner

    def select_next_sensor_to_charge(self, charger, sensors):
        guard = CONFIG["experiment_guard"]
        current = float(self.simulator.current_time)
        times = [t["sim_time"] for t in self.traces] + [current]
        if stalled_window(times, guard["window_actions"], guard["minimum_advance_seconds"]):
            raise ExperimentIncomplete({"kind": "stalled", "time": current,
                "decisions": self.decision_count, "window": guard["window_actions"],
                "advance_seconds": times[-1] - times[-guard["window_actions"]-1]})
        if self.decision_count >= guard["maximum_decisions"] or time.process_time() - self.episode_cpu_started >= guard["maximum_cpu_seconds"]:
            raise ExperimentIncomplete({"kind": "resource_limit", "time": current,
                "decisions": self.decision_count, "cpu_seconds": time.process_time() - self.episode_cpu_started})
        previous = len(self.traces)
        target = super().select_next_sensor_to_charge(charger, sensors)
        if len(self.traces) > previous:
            p = self._last_planner
            if self.variant == "node8":
                diagnostic = p.last_root_record["node_local"]
            elif self.variant == "root32":
                diagnostic = p.last_root_record["root_pool"]
            else:
                raise RuntimeError("full release episodes are imported from audited reference")
            self.traces[-1]["comparison"] = diagnostic
            self.traces[-1]["comparison_method"] = self.variant
            if self.progress:
                self.progress(self.traces[-1])
        return target


def make_sim(reference, strategy_cls, kwargs):
    family = reference["family"]
    if family == "uniform":
        world = reference["scenario"]["world"]
        sim = W.build_world_simulator(world, strategy_cls, kwargs, horizon=reference["horizon"])
        if W.physical_fingerprint(sim, world, horizon=reference["horizon"]) != reference["scenario"]["physics_sha256"]:
            raise AssertionError("physics fingerprint mismatch")
    else:
        sim = S.build_simulator(reference["scenario"]["resolved_config"], strategy_cls, kwargs)
    initial = sim.route_strategy.state_adapter.extract_state(sim.charger, sim.sensors)
    initialized = {"positions": initial.sensor_positions.tolist(), "energies": initial.sensor_energies.tolist(),
        "max_energies": initial.sensor_max_energies.tolist(), "alive": initial.sensor_alive.tolist(),
        "metadata": initial.metadata, "charger_position": initial.charger_position,
        "charger_energy": initial.charger_energy, "horizon": reference["horizon"],
        "events": sorted((e.__class__.__name__, float(e.time_end)) for e in sim.event_queue)}
    digest = hashlib.sha256(json.dumps(initialized, sort_keys=True).encode()).hexdigest()
    if digest != reference["scenario"]["initial_state_sha256"]:
        raise AssertionError("initial state mismatch")
    return sim


def episode(job):
    family, seed, variant, output, manifest = job
    out = Path(output)
    destination = out / "episodes" / f"{family}_{seed}_{variant}.json"
    if destination.exists():
        row = json.loads(destination.read_text())
        if row["implementation_sha256"] != manifest["implementation_sha256"]:
            raise RuntimeError("cached source mismatch")
        return {"tag": destination.stem, "cached": True}
    torch.set_num_threads(1)
    reference = json.loads(reference_path(family, seed).read_text())
    progress_path = out / "progress" / f"{family}_{seed}_{variant}.json"
    def progress(trace):
        atomic_json(progress_path, {"decision": trace["decision_index"] + 1,
            "time": trace["sim_time"], "alive": trace["alive"], "seconds": trace["decision_secs"],
            "depth": trace["comparison"]["simulation_depth_mean"]})
    sim = make_sim(reference, ComparisonStrategy, {"policy": E.load_policy(), "critic": E.load_critic(),
        "selector": LearnedSelector(CHECKPOINT), "variant": variant, "progress": progress,
        "policy_sha": manifest["policy_sha256"], "critic_sha": manifest["critic_sha256"]})
    started, cpu = time.perf_counter(), time.process_time()
    stop_reason = None
    try:
        sim.run()
    except ExperimentIncomplete as exc:
        stop_reason = exc.reason
    seconds, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
    strategy = sim.route_strategy
    summary = sim.data_logger.get_summary(sim)
    value = {"family": family, "seed": seed, "variant": variant,
        "implementation_sha256": manifest["implementation_sha256"],
        "baseline_reused": False, "initial_state_sha256": reference["scenario"]["initial_state_sha256"],
        "completed": stop_reason is None, "status": "completed" if stop_reason is None else stop_reason["kind"],
        "stop_reason": stop_reason,
        "horizon": reference["horizon"], "secs": seconds, "cpu_seconds": cpu_seconds,
        "decisions": len(strategy.traces), "fallback": strategy.fallback_count,
        "survival": float(summary["sensor_survival_rate"]) if stop_reason is None else None,
        "summary": E.summary_row(summary),
        "alive_auc": alive_auc_from_logger(sim.data_logger, sensor_count=len(sim.sensors), horizon=reference["horizon"]) if stop_reason is None else None,
        "partial_observation": None if stop_reason is None else {
            "time": float(sim.current_time), "alive_fraction": float(np.mean([s.is_alive() for s in sim.sensors]))},
        "selector_sha256": manifest["selector_sha256"], "policy_sha256": manifest["policy_sha256"],
        "critic_sha256": manifest["critic_sha256"], "traces": strategy.traces,
        "final_sensor_energy": [float(s.get_energy()) for s in sim.sensors],
        "final_charger_energy": float(sim.charger.energy)}
    atomic_json(destination, value)
    atomic_json(progress_path, {"finished": True, "completed": value["completed"], "status": value["status"],
        "stop_reason": stop_reason, "decisions": len(strategy.traces), "survival": value["survival"]})
    return {"tag": destination.stem, "secs": seconds, "survival": value["survival"],
            "status": value["status"], "decisions": value["decisions"]}


def replay(job):
    family, seed, variant, output, manifest = job
    out = Path(output)
    destination = out / "replay" / f"{family}_{seed}_{variant}.json"
    if destination.exists():
        old = json.loads(destination.read_text())
        if old["implementation_sha256"] != manifest["implementation_sha256"]:
            raise RuntimeError("cached replay source mismatch")
        return {"tag": destination.stem, "cached": True}
    torch.set_num_threads(1)
    reference = json.loads(reference_path(family, seed).read_text())
    snapshot_path = REFERENCE / "snapshots" / f"{family}_s{seed}_early.pkl"
    snapshot = pickle.loads(snapshot_path.read_bytes())
    for key, value in snapshot["runtime_config"].items():
        setattr(simulator_config, key, value)
    sim = make_sim(reference, ComparisonStrategy, {"policy": E.load_policy(), "critic": E.load_critic(),
        "selector": LearnedSelector(CHECKPOINT), "variant": variant})
    strategy, state = sim.route_strategy, snapshot["state"]
    candidates = strategy.generator.generate(state)
    strategy.selector.scores(state, candidates)
    with torch.no_grad():
        strategy.critic(M.build_features(state))
        strategy.policy.logits(M.build_features(state, [c.position for c in candidates[:32]]))
    planner = planner_for(variant, strategy, 1 + snapshot["decision_index"])
    started, cpu = time.perf_counter(), time.process_time()
    action, root = planner.search(state)
    seconds, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
    if action is None:
        raise AssertionError("unexpected replay fallback")
    if variant == "release":
        expected = reference["traces"][snapshot["decision_index"]]
        if action.canonical_action_id() != expected["selected_canonical_action_id"] or root.V != expected["root_V"]:
            raise AssertionError("fresh release does not reproduce archived release")
    diagnostic = tree_diagnostics(root, planner.sims_run)
    if variant == "node8":
        profile = planner.last_root_record["node_local"]
    elif variant == "root32":
        profile = planner.last_root_record["root_pool"]
    else:
        profile = {}
    row = {"family": family, "seed": seed, "variant": variant, "phase": "early",
        "implementation_sha256": manifest["implementation_sha256"],
        "snapshot_sha256": E.sha256_of(snapshot_path), "secs": seconds, "cpu_seconds": cpu_seconds,
        "selected_action": action.canonical_action_id(), "root_value": root.V,
        "edge_tokens": planner.edge_tokens, "simulations": planner.sims_run,
        "step_calls": planner.step_calls, "policy_calls": planner.policy_calls, "critic_calls": planner.critic_calls,
        "diagnostic": diagnostic, "profile": profile}
    atomic_json(destination, row)
    return {"tag": destination.stem, "secs": seconds, "depth": diagnostic["simulation_depth_mean"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("episodes", "replay"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = seal(out, a.workers)
    ctx = multiprocessing.get_context("spawn")
    if a.phase == "episodes":
        for family, seeds in FAMILIES.items():
            for seed in seeds:
                source = reference_path(family, seed)
                reference = json.loads(source.read_text())
                reference.update({"variant": "release", "baseline_reused": True,
                    "completed": True, "status": "completed", "stop_reason": None,
                    "baseline_source": str(source.relative_to(ROOT)), "baseline_source_sha256": E.sha256_of(source),
                    "baseline_implementation_sha256": reference["implementation_sha256"],
                    "implementation_sha256": manifest["implementation_sha256"],
                    "initial_state_sha256": reference["scenario"]["initial_state_sha256"]})
                atomic_json(out / "episodes" / f"{family}_{seed}_release.json", reference)
        # Start expensive node8 jobs first so root32 jobs fill spare workers.
        jobs = [(family, seed, variant, str(out), manifest) for variant in ("node8", "root32")
                for family, seeds in FAMILIES.items() for seed in seeds]
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, max_tasks_per_child=1) as pool:
            for f in as_completed([pool.submit(episode, job) for job in jobs]):
                print(json.dumps(f.result()), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
            cases = [(family, seed) for family, seeds in FAMILIES.items() for seed in seeds]
            variants = ["release", "root32", "node8"]
            for index, (family, seed) in enumerate(cases):
                order = variants[index % 3:] + variants[:index % 3]
                for variant in order:
                    print(json.dumps(pool.submit(replay, (family, seed, variant, str(out), manifest)).result()), flush=True)


if __name__ == "__main__":
    main()
