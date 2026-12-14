#!/usr/bin/env python3
"""Reproducible, resumable A/B/C/D single-charger development experiment.

Run episodes in isolated single-threaded processes, then replay A's saved
early/middle/late states serially for uncontended, matched-state measurements.
All generated artifacts belong under the ignored results/ directory.
"""
from __future__ import annotations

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

import networkx
import numpy as np
import torch

from lpbts import episodes as E, scenario as S, worlds as W
from lpbts.candidate_experiment import EXPERIMENT_CONFIG, VARIANTS, ExperimentalStrategy
from lpbts.strategy import DEFAULT_CONFIG
from alive_auc import alive_auc_from_logger
import config as simulator_config


FAMILIES = {"uniform": {"seeds": [700, 701, 702], "horizon": 30000.0},
            "clustered": {"seeds": [900, 901, 902], "horizon": 20000.0}}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def source_hashes():
    paths = [p for folder in ("lpbts", "simulator", "tests") for p in (ROOT / folder).rglob("*.py")]
    paths += [ROOT / "scripts/run_candidate_experiment.py", ROOT / "requirements.txt",
              ROOT / "docs/experiments/candidate_round1_protocol.md"]
    hashes = {str(p.relative_to(ROOT)): E.sha256_of(p) for p in sorted(paths)}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, digest


def manifest(out, workers, budget):
    hashes, digest = source_hashes()
    payload = {
        "schema": "candidate_compression_round1_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "implementation_sha256": digest, "source_files": hashes,
        "policy_sha256": E.sha256_of(E.DEFAULT_POLICY), "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC),
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "torch": torch.__version__, "numpy": np.__version__, "networkx": networkx.__version__,
        "threads_per_worker": 1, "workers": workers, "families": FAMILIES,
        "variants": VARIANTS, "experiment_config": EXPERIMENT_CONFIG,
        "planner_config": {**DEFAULT_CONFIG, "edge_budget": budget},
    }
    target = out / "manifest.json"
    if target.exists():
        old = json.loads(target.read_text())
        for key in ("implementation_sha256", "policy_sha256", "critic_sha256", "families",
                    "variants", "experiment_config", "planner_config", "torch", "numpy", "networkx"):
            if old[key] != payload[key]:
                raise RuntimeError(f"refuse incompatible resume: {key}")
        return old
    atomic_json(target, payload)
    (out / "requirements.freeze.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in hashes:
            archive.write(ROOT / relative, relative)
    return payload


def make_simulator(family, seed, variant, budget, progress_callback=None, snapshot_callback=None):
    policy, critic = E.load_policy(), E.load_critic()
    kwargs = {"policy": policy, "critic": critic, "variant": variant, "edge_budget": budget,
              "policy_sha": E.sha256_of(E.DEFAULT_POLICY), "critic_sha": E.sha256_of(E.DEFAULT_CRITIC),
              "progress_callback": progress_callback, "snapshot_callback": snapshot_callback}
    horizon = FAMILIES[family]["horizon"]
    if family == "uniform":
        world = W.generate_world(seed, f"candidate-round1-uniform-{seed}")
        sim = W.build_world_simulator(world, ExperimentalStrategy, kwargs, horizon=horizon)
        scenario = {"world": world, "scenario_sha256": world["scenario_sha256"],
                    "physics_sha256": W.physical_fingerprint(sim, world, horizon=horizon)}
    else:
        resolved = S.resolved_exp_for(S.SCALE, S.RATE, seed, horizon)
        sim = S.build_simulator(resolved, ExperimentalStrategy, kwargs)
        scenario = {"resolved_config": resolved}
    # Seal actual initialization, including effective rates and event schedule.
    initial = sim.route_strategy.state_adapter.extract_state(sim.charger, sim.sensors)
    initialized = {
        "positions": initial.sensor_positions.tolist(), "energies": initial.sensor_energies.tolist(),
        "max_energies": initial.sensor_max_energies.tolist(), "alive": initial.sensor_alive.tolist(),
        "metadata": initial.metadata, "charger_position": initial.charger_position,
        "charger_energy": initial.charger_energy, "horizon": horizon,
        "events": sorted((e.__class__.__name__, float(e.time_end)) for e in sim.event_queue),
    }
    scenario["initial_state_sha256"] = hashlib.sha256(json.dumps(initialized, sort_keys=True).encode()).hexdigest()
    return sim, scenario


def worker(job):
    family, seed, variant, budget, out_string, pilot, implementation_sha = job
    out = Path(out_string)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tag = f"{family}_s{seed}_{variant}"
    directory = out / ("pilot" if pilot else "episodes")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{tag}.json"
    if destination.exists():
        row = json.loads(destination.read_text())
        if row["implementation_sha256"] != implementation_sha or row["edge_budget"] != budget:
            raise RuntimeError(f"incompatible cached row: {tag}")
        return {"tag": tag, "cached": True, "secs": row["secs"]}
    progress_file = directory / f"{tag}.progress.jsonl"
    progress_file.write_text("")
    def progress(trace):
        diagnostic = trace["experiment"]
        with progress_file.open("a") as stream:
            stream.write(json.dumps({"decision": trace["decision_index"], "sim_time": trace["sim_time"],
                "alive": trace["alive"], "seconds": trace["decision_secs"],
                "depth": diagnostic["simulation_depth_mean"],
                "new_node_depth": diagnostic["new_node_depth_mean"],
                "root_candidates": diagnostic["root_candidates"]}) + "\n")
    snapshots_saved = set()
    def snapshot(index, state):
        if variant != "A" or pilot:
            return
        thresholds = {"early": 0.0, "middle": state.end_time / 3, "late": 2 * state.end_time / 3}
        for phase, threshold in thresholds.items():
            if phase in snapshots_saved or state.current_time < threshold:
                continue
            runtime = {k: getattr(simulator_config, k) for k in S._CONFIG_OVERRIDE_KEYS
                       if hasattr(simulator_config, k)}
            payload = {"family": family, "seed": seed, "phase": phase, "state": state,
                       "decision_index": index, "runtime_config": runtime}
            path = out / "snapshots" / f"{family}_s{seed}_{phase}.pkl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            snapshots_saved.add(phase)
    sim, scenario = make_simulator(family, seed, variant, budget, progress, snapshot)
    started = time.perf_counter()
    cpu_started = time.process_time()
    if pilot:
        sim.route_strategy.select_next_sensor_to_charge(sim.charger, sim.sensors)
    else:
        sim.run()
    seconds = time.perf_counter() - started
    cpu_seconds = time.process_time() - cpu_started
    strategy = sim.route_strategy
    summary = sim.data_logger.get_summary(sim)
    horizon = FAMILIES[family]["horizon"]
    row = {"family": family, "seed": seed, "variant": variant, "pilot": pilot,
           "implementation_sha256": implementation_sha, "edge_budget": budget,
           "horizon": horizon, "secs": seconds, "cpu_seconds": cpu_seconds,
           "config": strategy.cfg, "experiment_config": strategy.experiment_config,
           "scenario": scenario, "decisions": len(strategy.traces), "fallback": strategy.fallback_count,
           "traces": strategy.traces, "summary": E.summary_row(summary),
           "policy_sha256": E.sha256_of(E.DEFAULT_POLICY), "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC)}
    if not pilot:
        row["survival"] = float(summary["sensor_survival_rate"])
        row["alive_auc"] = alive_auc_from_logger(sim.data_logger, sensor_count=len(sim.sensors), horizon=horizon)
        row["final_sensor_energy"] = [float(s.get_energy()) for s in sim.sensors]
        row["final_charger_energy"] = float(sim.charger.energy)
    atomic_json(destination, row)
    return {"tag": tag, "secs": seconds, "decisions": len(strategy.traces),
            "survival": row.get("survival"), "cpu_seconds": cpu_seconds}


def replay(out, budget, implementation_sha):
    """Only load locally generated pickle files from this experiment's output."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from nn.region_charging_candidates import RegionCandidateGenerator
    from mcts.az_region_search_env import RegionChargingSearchEnv
    from lpbts.candidate_experiment import CoverageGenerator, ExperimentalPlanner
    policy, critic = E.load_policy(), E.load_critic()
    paths = sorted((out / "snapshots").glob("*.pkl"))
    if len(paths) != 18:
        raise RuntimeError(f"expected 18 saved A states, found {len(paths)}")
    for number, path in enumerate(paths):
        snapshot = pickle.loads(path.read_bytes())
        state = snapshot["state"]
        for key, value in snapshot["runtime_config"].items():
            setattr(simulator_config, key, value)
        # Rotate order over snapshots to reduce systematic warm-up/thermal bias.
        order = list(VARIANTS)
        order = order[number % 4:] + order[:number % 4]
        for variant in order:
            target = out / "replay" / f"{path.stem}_{variant}.json"
            if target.exists():
                continue
            generator = CoverageGenerator(RegionCandidateGenerator(charging_range=float(state.charging_range),
                hard_cap=10**9, full_candidate_mode=True), VARIANTS[variant]["compress"])
            env = RegionChargingSearchEnv(candidate_generator=generator,
                charging_range=float(state.charging_range), use_urgency_prior=True,
                root_action_universe_reuse=False, include_base_action=False,
                base_station_charging_power=50.0, mirror_live_base_recharge=True)
            # Warm geometry and model once; exclude one-time cache construction from replay timing.
            candidates = generator.generate(state)
            from lpbts import model as M
            with torch.no_grad():
                policy.logits(M.build_features(state, np.asarray([c.position for c in candidates[:32]])))
                critic(M.build_features(state, None))
            planner = ExperimentalPlanner(env, generator, policy, critic, edge_budget=budget,
                seed=301 + snapshot["decision_index"], unprune=VARIANTS[variant]["unprune"])
            started = time.perf_counter(); cpu_started = time.process_time()
            action, root = planner.search(state)
            seconds = time.perf_counter() - started
            cpu_seconds = time.process_time() - cpu_started
            diagnostic = planner.last_root_record["experiment"]
            row = {"family": snapshot["family"], "seed": snapshot["seed"], "phase": snapshot["phase"],
                "decision_index": snapshot["decision_index"], "variant": variant,
                "implementation_sha256": implementation_sha, "edge_budget": budget,
                "snapshot_sha256": E.sha256_of(path), "secs": seconds, "cpu_seconds": cpu_seconds,
                "state_time": float(state.current_time), "edge_tokens": planner.edge_tokens,
                "selected_action": action.canonical_action_id(), "root_value": root.V,
                "simulations": planner.sims_run, "experiment": diagnostic}
            atomic_json(target, row)
            print(json.dumps({"replay": path.stem, "variant": variant, "secs": seconds,
                              "depth": diagnostic["simulation_depth_mean"]}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/candidate_round1")
    ap.add_argument("--phase", choices=("pilot", "episodes", "replay"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--edge-budget", type=int, default=2048)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = manifest(args.out, args.workers, args.edge_budget)
    if args.phase == "replay":
        replay(args.out, args.edge_budget, meta["implementation_sha256"])
        return
    jobs = []
    for family, spec in FAMILIES.items():
        seeds = spec["seeds"][:1] if args.phase == "pilot" else spec["seeds"]
        for number, seed in enumerate(seeds):
            variants = list(VARIANTS)
            variants = variants[number % 4:] + variants[:number % 4]
            for variant in variants:
                jobs.append((family, seed, variant, args.edge_budget, str(args.out),
                             args.phase == "pilot", meta["implementation_sha256"]))
    context = multiprocessing.get_context("spawn")
    # A fresh process for every episode prevents module-level physics/config leakage.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, max_tasks_per_child=1) as pool:
        futures = {pool.submit(worker, job): job for job in jobs}
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
