#!/usr/bin/env python3
"""Collect independent live-state labels, then evaluate a frozen selector.

One process per scenario prevents simulator module-config leakage. Raw data,
source archive, checkpoints and snapshots belong in ignored directories.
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
from lpbts.root_pool import (FEATURE_SCHEMA, selector_features, RootPoolPlanner,
                            LearnedSelector, PolicyTopSelector)
from lpbts.search import LPBTSPlanner
from lpbts.strategy import LPBTSStrategy, state_hash
from lpbts.candidate_experiment import tree_diagnostics
from lpbts.selector_teacher import BeamTeacher, TEACHER_CONFIG
import config as simulator_config


BANK = {"uniform": {"train": list(range(1800, 1806)), "validation": [1810, 1811], "test": [1900, 1901]},
        "clustered": {"train": list(range(1820, 1826)), "validation": [1830, 1831], "test": [1920, 1921]}}
PROTOCOL = {"bank": BANK, "sensors": 250, "collection_edge_budget": 32,
    "teacher": TEACHER_CONFIG, "snapshots": {"early": 0, "middle": 1/3, "late": 2/3},
    "evaluation_phases": ["early", "late"], "evaluation_edge_budget": 2048,
    "pool_size": 32, "max_depth": 16, "no_repeat": True, "node_prior": "policy"}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def seal(out, workers):
    paths = [p for folder in ("lpbts", "simulator", "tests") for p in (ROOT / folder).rglob("*.py")]
    paths += [ROOT / "scripts/run_selector_pilot.py", ROOT / "scripts/train_candidate_selector.py",
              ROOT / "docs/experiments/selector_pilot_protocol.md"]
    hashes = {str(p.relative_to(ROOT)): E.sha256_of(p) for p in sorted(paths)}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    value = {"created_utc": datetime.now(timezone.utc).isoformat(), "source_files": hashes,
        "implementation_sha256": digest, "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "protocol": PROTOCOL,
        "policy_sha256": E.sha256_of(E.DEFAULT_POLICY), "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC),
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "numpy": np.__version__, "networkx": networkx.__version__, "threads": 1},
        "collection_workers": workers}
    path = out / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        for key in ("implementation_sha256", "protocol", "policy_sha256", "critic_sha256", "runtime"):
            if old[key] != value[key]:
                raise RuntimeError(f"incompatible resume: {key}")
        return old
    atomic_json(path, value)
    (out / "requirements.freeze.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in hashes:
            archive.write(ROOT / relative, relative)
    return value


class CollectorStrategy(LPBTSStrategy):
    def __init__(self, sim, kwargs):
        super().__init__(sim, kwargs)
        self.snapshots = {}
        self.progress = kwargs["progress"]

    def select_next_sensor_to_charge(self, charger, sensors):
        state = self.state_adapter.extract_state(charger, sensors)
        for phase, fraction in PROTOCOL["snapshots"].items():
            if phase not in self.snapshots and state.current_time >= state.end_time * fraction:
                self.snapshots[phase] = state
        target = super().select_next_sensor_to_charge(charger, sensors)
        self.progress({"stage": "live_collection", "decision": self.decision_count,
                       "time": state.current_time})
        return target


def make_sim(family, seed, strategy_cls, kwargs):
    if family == "uniform":
        world = W.generate_world(seed, f"selector-pilot-uniform-{seed}")
        sim = W.build_world_simulator(world, strategy_cls, kwargs, horizon=30000)
        provenance = {"world": world, "physics_sha256": W.physical_fingerprint(sim, world, horizon=30000)}
    else:
        resolved = S.resolved_exp_for(250, S.RATE, seed, 20000)
        sim = S.build_simulator(resolved, strategy_cls, kwargs)
        provenance = {"resolved_config": resolved}
    return sim, provenance


def collect(job):
    family, split, seed, out_string, manifest = job
    torch.set_num_threads(1)
    out = Path(out_string)
    tag = f"{family}_{seed}"
    destination = out / "episodes" / f"{tag}.json"
    if destination.exists():
        row = json.loads(destination.read_text())
        if row["implementation_sha256"] != manifest["implementation_sha256"]:
            raise RuntimeError("incompatible cached episode")
        return {"tag": tag, "cached": True}
    status_path = out / "progress" / f"{tag}.json"
    progress = lambda value: atomic_json(status_path, value)
    policy, critic = E.load_policy(), E.load_critic()
    sim, provenance = make_sim(family, seed, CollectorStrategy,
        {"policy": policy, "critic": critic, "edge_budget": 32, "progress": progress})
    initial = sim.route_strategy.state_adapter.extract_state(sim.charger, sim.sensors)
    provenance["initial_state_hash"] = state_hash(initial)
    started = time.perf_counter()
    sim.run()
    collection_seconds = time.perf_counter() - started
    strategy = sim.route_strategy
    runtime = {k: getattr(simulator_config, k) for k in S._CONFIG_OVERRIDE_KEYS
               if hasattr(simulator_config, k)}
    records = []
    for phase, state in strategy.snapshots.items():
        progress({"stage": "teacher", "phase": phase})
        candidates = strategy.generator.generate(state)
        if len(candidates) < 2:
            continue
        t0 = time.perf_counter()
        teacher = BeamTeacher(strategy.search_env, critic)
        result = teacher.search(state, candidates)
        if not (result["targets"] < 1).any():
            continue
        snapshot = {"state": state, "runtime_config": runtime, "family": family,
                    "seed": seed, "phase": phase, "provenance": provenance}
        snapshot_path = out / "snapshots" / f"{tag}_{phase}.pkl"
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_bytes(pickle.dumps(snapshot, protocol=pickle.HIGHEST_PROTOCOL))
        record = {"feature_schema": FEATURE_SCHEMA, "episode_id": tag, "split": split,
            "family": family, "seed": seed, "phase": phase, "state_hash": state_hash(state),
            "candidate_ids": [c.canonical_action_id for c in candidates],
            "features": selector_features(state, candidates).tolist(),
            "targets": result["targets"].tolist(), "observed": result["observed"].tolist(),
            "teacher_provenance": {"source_commit": manifest["source_commit"],
                "implementation_sha256": manifest["implementation_sha256"],
                "config": result["config"], "critic_sha256": manifest["critic_sha256"],
                "label_definition": "empirical frequency in approximate teacher elite routes; zero is not proof of inferiority"},
            "teacher": {k: v for k, v in result.items() if k not in ("targets", "observed", "root_values")},
            "teacher_seconds": time.perf_counter() - t0, "snapshot": str(snapshot_path.relative_to(out))}
        records.append(record)
        progress({"stage": "teacher_done", "phase": phase, "seconds": record["teacher_seconds"],
                  "candidates": len(candidates), "positives": int(np.count_nonzero(result["targets"]))})
    row = {"family": family, "seed": seed, "split": split,
        "implementation_sha256": manifest["implementation_sha256"], "provenance": provenance,
        "collection_seconds": collection_seconds, "collection_decisions": strategy.decision_count,
        "collection_fallbacks": strategy.fallback_count,
        "collection_summary": E.summary_row(sim.data_logger.get_summary(sim)), "records": records}
    atomic_json(destination, row)
    progress({"stage": "complete", "records": len(records)})
    return {"tag": tag, "records": len(records), "seconds": collection_seconds + sum(r["teacher_seconds"] for r in records)}


class OracleSelector:
    name = "teacher_membership_oracle_not_deployable"
    def __init__(self, record):
        self.by_id = dict(zip(record["candidate_ids"], record["targets"]))
    def scores(self, state, candidates):
        return np.asarray([self.by_id[c.canonical_action_id] for c in candidates])


def replay(job):
    out_string, record, variant, checkpoint = job
    out = Path(out_string)
    destination = out / "replays" / f'{record["episode_id"]}_{record["phase"]}_{variant}.json'
    if destination.exists():
        cached = json.loads(destination.read_text())
        if cached["selector_sha256"] != E.sha256_of(checkpoint):
            raise RuntimeError("incompatible cached selector")
        return {"tag": destination.stem, "cached": True}
    torch.set_num_threads(1)
    snapshot = pickle.loads((out / record["snapshot"]).read_bytes())
    for k, v in snapshot["runtime_config"].items():
        setattr(simulator_config, k, v)
    policy, critic = E.load_policy(), E.load_critic()
    sim, _ = make_sim(record["family"], record["seed"], LPBTSStrategy,
                      {"policy": policy, "critic": critic})
    # Reapply snapshot runtime after builder; recorded state is authoritative.
    for k, v in snapshot["runtime_config"].items():
        setattr(simulator_config, k, v)
    st, state = sim.route_strategy, snapshot["state"]
    candidates = st.generator.generate(state)
    if [c.canonical_action_id for c in candidates] != record["candidate_ids"]:
        raise AssertionError("replayed candidate identity mismatch")
    # Warm full scoring, selector and critic equally before uncontended timing.
    learned = LearnedSelector(checkpoint)
    learned_scores = learned.scores(state, candidates)
    with torch.no_grad():
        critic(M.build_features(state))
        policy.logits(M.build_features(state, [c.position for c in candidates]))
    options = {"edge_budget": 2048, "max_depth": 16, "seed": 301}
    if variant == "release":
        planner = LPBTSPlanner(st.search_env, st.generator, policy, critic, **options)
    else:
        selector = {"control": PolicyTopSelector(policy), "learned": learned,
                    "oracle": OracleSelector(record)}[variant]
        planner = RootPoolPlanner(st.search_env, st.generator, policy, critic,
            selector=selector, pool_size=32, no_repeat=True, node_prior="policy", **options)
    started = time.perf_counter()
    cpu = time.process_time()
    action, root = planner.search(state)
    seconds, cpu_seconds = time.perf_counter() - started, time.process_time() - cpu
    if action is None:
        raise AssertionError("unexpected planner fallback")
    if variant == "release":
        ids = [e["action"].canonical_action_id for e in root.edges]
    else:
        ids = [c.canonical_action_id for c in planner.pool]
    target = dict(zip(record["candidate_ids"], record["targets"]))
    recall = sum(target[i] for i in ids) / sum(target.values())
    learned_order = sorted(range(len(candidates)), key=lambda i: (-learned_scores[i], record["candidate_ids"][i]))[:32]
    nxt = st.search_env.step(state, action)
    diagnostic = tree_diagnostics(root, planner.sims_run)
    value = {"episode_id": record["episode_id"], "family": record["family"],
        "seed": record["seed"], "phase": record["phase"], "variant": variant,
        "state_hash": state_hash(state), "selector_sha256": E.sha256_of(checkpoint),
        "seconds": seconds, "cpu_seconds": cpu_seconds, "selected_action": action.canonical_action_id(),
        "teacher_positive_mass_recall": recall,
        "learned_recall32": sum(record["targets"][i] for i in learned_order) / sum(record["targets"]),
        "root_value": root.V, "chosen_child_critic": root.children[next(
            e["i"] for e in root.edges if e["planning_action"] == action)].V,
        "step_calls": planner.step_calls, "policy_calls": planner.policy_calls,
        "critic_calls": planner.critic_calls, "edge_tokens": planner.edge_tokens,
        "simulations": planner.sims_run, "diagnostic": diagnostic,
        "first_transition": {"seconds": nxt.current_time - state.current_time,
            "alive": int(np.count_nonzero(nxt.sensor_alive)), "charger_energy": nxt.charger_energy,
            "audit": nxt.metadata.get("last_transition", {})}}
    atomic_json(destination, value)
    return {"tag": destination.stem, "seconds": seconds, "recall": recall,
            "depth": diagnostic["simulation_depth_mean"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("collect", "replay"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--checkpoint")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = seal(out, a.workers)
    ctx = multiprocessing.get_context("spawn")
    if a.phase == "collect":
        jobs = [(family, split, seed, str(out), manifest) for family, splits in BANK.items()
                for split, seeds in splits.items() for seed in seeds]
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, max_tasks_per_child=1) as pool:
            for future in as_completed([pool.submit(collect, j) for j in jobs]):
                print(json.dumps(future.result()), flush=True)
        all_records = [r for p in sorted((out / "episodes").glob("*.json"))
                       for r in json.loads(p.read_text())["records"]]
        for name, splits in (("labels_train_validation.jsonl", {"train", "validation"}),
                             ("labels_test.jsonl", {"test"})):
            (out / name).write_text("".join(json.dumps(r) + "\n" for r in all_records if r["split"] in splits))
    else:
        if not a.checkpoint:
            ap.error("--checkpoint required for replay")
        records = [json.loads(line) for line in (out / "labels_test.jsonl").read_text().splitlines()]
        records = [r for r in records if r["phase"] in PROTOCOL["evaluation_phases"]]
        # One fresh process at a time: uncontended paired timing, rotated order.
        variants = ["release", "control", "learned", "oracle"]
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx, max_tasks_per_child=1) as pool:
            for index, record in enumerate(records):
                order = variants[index % 4:] + variants[:index % 4]
                for variant in order:
                    result = pool.submit(replay, (str(out), record, variant, a.checkpoint)).result()
                    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
