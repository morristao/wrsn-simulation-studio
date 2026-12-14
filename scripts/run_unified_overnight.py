#!/usr/bin/env python3
"""Bounded end-to-end Gen0/Gen1 unified policy-value development run.

The run creates a new output namespace, gathers teacher-state data, distils a
shared model, gathers unified all-open self-play, performs one joint update,
and compares frozen arms on unseen sealed worlds.  It is development evidence,
not a confirmatory paper benchmark or checkpoint promotion.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT / "simulator"
for path in (str(ROOT), str(SIMULATOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from alive_auc import alive_auc_from_logger  # noqa: E402
from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.s1_simulation_experiment import S1FixedSimulationStrategy  # noqa: E402
from lpbts.unified_model import UnifiedPolicyValueNetwork  # noqa: E402
from lpbts import unified_training as U  # noqa: E402


TEACHER_SEEDS = tuple(range(9400, 9408))
SELFPLAY_SEEDS = tuple(range(9500, 9506))
EVALUATION_SEEDS = tuple(range(9600, 9603))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_unified(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UnifiedPolicyValueNetwork()
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def teacher_worker(args):
    seed, output, horizon, edge_budget = args
    E.pin_threads(1)
    policy, critic = E.load_policy(), E.load_critic()
    row = E.run_training_episode(
        seed, policy, critic, config={"edge_budget": edge_budget},
        sim_time=horizon, policy_sha=E.sha256_of(E.DEFAULT_POLICY),
        critic_sha=E.sha256_of(E.DEFAULT_CRITIC),
    )
    atomic_json(output, row)
    return {"seed": seed, "decisions": row["decisions"], "secs": row["secs"]}


def selfplay_worker(args):
    seed, checkpoint, output, horizon, simulations = args
    E.pin_threads(1)
    model = load_unified(checkpoint); model_sha = sha256(checkpoint)
    row = U.run_training_episode(
        seed, model, model_sha=model_sha,
        config={"simulation_budget": simulations}, sim_time=horizon,
    )
    atomic_json(output, row)
    return {"seed": seed, "decisions": row["decisions"], "secs": row["secs"]}


def baseline_world(world, support_mode, simulations, horizon):
    policy, critic = E.load_policy(), E.load_critic()
    simulator = W.build_world_simulator(
        world, S1FixedSimulationStrategy,
        {"policy": policy, "critic": critic, "simulation_budget": simulations,
         "support_mode": support_mode},
        horizon=horizon,
    )
    physics_sha = W.physical_fingerprint(simulator, world, horizon=horizon)
    started = time.perf_counter(); simulator.run(); elapsed = time.perf_counter() - started
    summary = simulator.data_logger.get_summary(simulator)
    strategy = simulator.route_strategy
    auc = alive_auc_from_logger(
        simulator.data_logger, sensor_count=len(simulator.sensors), horizon=horizon
    )
    searches = [trace["search"] for trace in strategy.traces]
    return {
        "scenario_sha256": world["scenario_sha256"], "physics_sha256": physics_sha,
        "survival": float(summary["sensor_survival_rate"]),
        "alive_auc": float(auc["alive_auc"]), "movement": float(summary["movement"]),
        "decisions": len(strategy.traces), "fallback": strategy.fallback_count,
        "secs": elapsed,
        "search": {
            "mean_depth": float(np.mean([s["effective_depth_mean"] for s in searches])),
            "mean_root_actions_touched": float(np.mean([t["unique_k"] for t in strategy.traces])),
            "mean_decision_secs": float(np.mean([t["decision_secs"] for t in strategy.traces])),
            "mean_policy_calls": float(np.mean([s["policy_calls"] for s in searches])),
            "mean_critic_calls": float(np.mean([s["critic_calls"] for s in searches])),
        },
    }


def evaluation_worker(args):
    seed, arm, checkpoint, output, horizon, simulations = args
    E.pin_threads(1)
    world = W.generate_world(seed, f"unified-development-seed-{seed}")
    if arm == "old_sampled32":
        row = baseline_world(world, "sampled32", simulations, horizon)
    elif arm == "old_all_open":
        row = baseline_world(world, "all_open", simulations, horizon)
    else:
        model = load_unified(checkpoint)
        row = U.run_world_episode(
            world, model, model_sha=sha256(checkpoint),
            config={"simulation_budget": simulations}, horizon=horizon,
        )
    row.update({"seed": seed, "arm": arm, "simulation_budget": simulations})
    atomic_json(output, row)
    return {"seed": seed, "arm": arm, "secs": row["secs"]}


def parallel(stage, jobs, worker, workers):
    print(json.dumps({"stage": stage, "jobs": len(jobs), "workers": workers}), flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result(); results.append(result)
            print(json.dumps({"stage": stage, **result}), flush=True)
    return results


def aggregate(paths):
    rows = [json.loads(path.read_text()) for path in paths]
    metrics = ("survival", "alive_auc", "movement", "secs")
    search_metrics = ("mean_depth", "mean_root_actions_touched", "mean_decision_secs",
                      "mean_policy_calls")
    arms = sorted({row["arm"] for row in rows})
    output = {"runs": len(rows), "arms": {}}
    for arm in arms:
        subset = [row for row in rows if row["arm"] == arm]
        output["arms"][arm] = {
            "n": len(subset),
            **{key: float(np.mean([row[key] for row in subset])) for key in metrics},
            **{key: float(np.mean([row["search"][key] for row in subset]))
               for key in search_metrics},
            "fallback_total": int(sum(row["fallback"] for row in subset)),
        }
    baseline = output["arms"]["old_sampled32"]
    output["delta_vs_old_sampled32"] = {
        arm: {key: values[key] - baseline[key] for key in (
            "survival", "alive_auc", "movement", "secs", "mean_depth",
            "mean_root_actions_touched", "mean_decision_secs"
        )}
        for arm, values in output["arms"].items() if arm != "old_sampled32"
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--teacher-horizon", type=float, default=6000.0)
    parser.add_argument("--selfplay-horizon", type=float, default=6000.0)
    parser.add_argument("--evaluation-horizon", type=float, default=12000.0)
    parser.add_argument("--simulations", type=int, default=256)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output namespace must be new")
    args.out.mkdir(parents=True)
    started = time.time()
    contract = {
        "schema": "lpbts_unified_overnight_contract_v1",
        "purpose": "bounded_development_evidence_not_checkpoint_promotion",
        "source_head": os.environ.get("SOURCE_HEAD") or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_snapshot_sha256": os.environ.get("SOURCE_SNAPSHOT_SHA256", ""),
        "teacher_seeds": TEACHER_SEEDS, "selfplay_seeds": SELFPLAY_SEEDS,
        "evaluation_seeds": EVALUATION_SEEDS,
        "teacher_horizon": args.teacher_horizon,
        "selfplay_horizon": args.selfplay_horizon,
        "evaluation_horizon": args.evaluation_horizon,
        "simulation_budget": args.simulations,
        "support": "S1_full_coverage_all_open",
        "policy_value": "one_shared_encoder_two_heads",
        "policy_teacher_sha256": sha256(E.DEFAULT_POLICY),
        "critic_teacher_sha256": sha256(E.DEFAULT_CRITIC),
    }
    atomic_json(args.out / "contract.json", contract)

    teacher_dir = args.out / "teacher_episodes"; teacher_dir.mkdir()
    parallel("teacher_data", [
        (seed, teacher_dir / f"teacher_s{seed}.json", args.teacher_horizon, 256)
        for seed in TEACHER_SEEDS
    ], teacher_worker, args.workers)

    gen0 = args.out / "gen0"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/distill_unified_policy_value.py"),
        "--data", str(teacher_dir), "--out", str(gen0), "--epochs", "8",
        "--max-decisions", "40", "--threads", "1",
    ], check=True)
    gen0_checkpoint = gen0 / "unified_policy_value.pt"

    selfplay_dir = args.out / "selfplay_gen0"; selfplay_dir.mkdir()
    parallel("unified_selfplay", [
        (seed, gen0_checkpoint, selfplay_dir / f"selfplay_s{seed}.json",
         args.selfplay_horizon, args.simulations)
        for seed in SELFPLAY_SEEDS
    ], selfplay_worker, args.workers)

    gen1 = args.out / "gen1"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/train_unified_joint_update.py"),
        "--checkpoint", str(gen0_checkpoint), "--data", str(selfplay_dir),
        "--out", str(gen1), "--epochs", "6", "--max-decisions", "40",
    ], check=True)
    gen1_checkpoint = gen1 / "unified_policy_value_joint.pt"

    eval_dir = args.out / "evaluation"; eval_dir.mkdir()
    checkpoints = {
        "old_sampled32": "", "old_all_open": "",
        "gen0_all_open": gen0_checkpoint, "gen1_all_open": gen1_checkpoint,
    }
    paths, jobs = [], []
    for seed in EVALUATION_SEEDS:
        for arm, checkpoint in checkpoints.items():
            path = eval_dir / f"{arm}_s{seed}.json"; paths.append(path)
            jobs.append((seed, arm, checkpoint, path, args.evaluation_horizon,
                         args.simulations))
    parallel("unseen_evaluation", jobs, evaluation_worker, args.workers)
    summary = {
        "contract": contract,
        "gen0_checkpoint_sha256": sha256(gen0_checkpoint),
        "gen1_checkpoint_sha256": sha256(gen1_checkpoint),
        "evaluation": aggregate(paths),
        "wall_seconds": time.time() - started,
        "interpretation_boundary": [
            "development evidence on three unseen seeds",
            "not a confirmatory benchmark",
            "not checkpoint promotion",
            "not final architecture acceptance",
            "not multi-charger qualification",
        ],
    }
    atomic_json(args.out / "summary.json", summary)
    manifest = []
    for path in sorted(args.out.rglob("*")):
        if path.is_file() and not path.name.endswith(".partial"):
            manifest.append({
                "path": str(path.relative_to(args.out)), "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    atomic_json(args.out / "manifest.json", {"files": manifest})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
