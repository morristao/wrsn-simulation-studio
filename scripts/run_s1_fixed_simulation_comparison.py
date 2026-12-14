#!/usr/bin/env python3
"""Run S1 sampled-32 versus all-open PUCT with a fixed simulation budget."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT / "simulator"
for path in (str(ROOT), str(SIMULATOR)):
    if path not in sys.path:
        sys.path.insert(0, path)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import networkx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from alive_auc import alive_auc_from_logger  # noqa: E402
from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.s1_simulation_experiment import S1FixedSimulationStrategy  # noqa: E402
from lpbts.simulation_search import SUPPORT_MODES  # noqa: E402


SCHEMA = "lpbts_s1_fixed_simulation_comparison_v1"
DEFAULT_OUT = ROOT / "results" / "s1_fixed_simulation_comparison_v1"


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_csv(value: str, converter=str) -> list:
    values = [converter(part.strip()) for part in value.split(",") if part.strip()]
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("value must be a non-empty unique CSV list")
    return values


def source_identity() -> tuple[dict[str, str], str]:
    paths = [
        ROOT / "lpbts" / "simulation_search.py",
        ROOT / "lpbts" / "s1_simulation_experiment.py",
        ROOT / "lpbts" / "coverage_selectors.py",
        ROOT / "lpbts" / "coverage_selector_experiment.py",
        ROOT / "lpbts" / "search.py",
        ROOT / "lpbts" / "strategy.py",
        ROOT / "lpbts" / "model.py",
        ROOT / "lpbts" / "worlds.py",
        ROOT / "simulator" / "mcts" / "az_region_search_env.py",
        ROOT / "docs" / "experiments" / "s1_fixed_simulation_search_protocol.md",
        Path(__file__).resolve(),
    ]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    combined = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, combined


def build_manifest(args) -> dict:
    hashes, implementation_sha = source_identity()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "source_files": hashes,
        "implementation_sha256": implementation_sha,
        "policy_sha256": E.sha256_of(E.DEFAULT_POLICY),
        "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC),
        "mode": args.mode,
        "seeds": args.seeds,
        "support_modes": args.support_modes,
        "simulation_budget": args.simulation_budget,
        "horizon": args.horizon,
        "frozen": {
            "selector": "S1",
            "budget_mode": "completed_simulations",
            "c_puct": 1.5,
            "max_depth": 16,
            "root_selection": "most_visit",
            "sampled_draws": 32,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "networkx": networkx.__version__,
            "workers": args.workers,
            "threads_per_worker": 1,
        },
        "interpretation": (
            "single-seed development evidence unless expanded prospectively; no training, "
            "checkpoint promotion, release replacement, or multi-charger claim"
        ),
    }


def ensure_manifest(output: Path, manifest: dict) -> dict:
    target = output / "manifest.json"
    identity = (
        "schema", "implementation_sha256", "policy_sha256", "critic_sha256",
        "mode", "seeds", "support_modes", "simulation_budget", "horizon", "frozen",
    )
    if target.exists():
        existing = json.loads(target.read_text())
        differences = [key for key in identity if existing.get(key) != manifest.get(key)]
        if differences:
            raise RuntimeError(f"refuse incompatible output reuse; mismatched {differences}")
        return existing
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(target, manifest)
    return manifest


def run_job(job: dict) -> dict:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    destination = Path(job["destination"])
    if destination.exists():
        row = json.loads(destination.read_text())
        if row.get("implementation_sha256") != job["implementation_sha256"]:
            raise RuntimeError(f"incompatible cached result {destination}")
        return {"seed": job["seed"], "support_mode": job["support_mode"], "cached": True}
    policy, critic = E.load_policy(), E.load_critic()
    seed = int(job["seed"])
    world = W.generate_world(seed, f"s1-fixed-simulation-development-{seed}")
    simulator = W.build_world_simulator(
        world,
        S1FixedSimulationStrategy,
        {
            "policy": policy,
            "critic": critic,
            "policy_sha": job["policy_sha256"],
            "critic_sha": job["critic_sha256"],
            "simulation_budget": job["simulation_budget"],
            "support_mode": job["support_mode"],
        },
        horizon=job["horizon"],
    )
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    if job["mode"] == "decision":
        simulator.route_strategy.select_next_sensor_to_charge(simulator.charger, simulator.sensors)
    else:
        simulator.run()
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    strategy = simulator.route_strategy
    summary = simulator.data_logger.get_summary(simulator)
    row = {
        "schema": SCHEMA,
        "seed": seed,
        "support_mode": job["support_mode"],
        "mode": job["mode"],
        "implementation_sha256": job["implementation_sha256"],
        "scenario_sha256": world["scenario_sha256"],
        "policy_sha256": job["policy_sha256"],
        "critic_sha256": job["critic_sha256"],
        "simulation_budget": job["simulation_budget"],
        "horizon": job["horizon"],
        "wall_seconds": wall_seconds,
        "cpu_seconds": cpu_seconds,
        "decisions": len(strategy.traces),
        "fallback_count": strategy.fallback_count,
        "summary": E.summary_row(summary),
        "traces": strategy.traces,
    }
    if job["mode"] == "episode":
        row["survival"] = float(summary["sensor_survival_rate"])
        row["alive_auc"] = alive_auc_from_logger(
            simulator.data_logger, sensor_count=len(simulator.sensors), horizon=job["horizon"]
        )
    atomic_json(destination, row)
    return {
        "seed": seed,
        "support_mode": job["support_mode"],
        "cached": False,
        "wall_seconds": wall_seconds,
        "decisions": len(strategy.traces),
        "survival": row.get("survival"),
    }


def mean(values) -> float | None:
    values = [float(value) for value in values if value is not None]
    return float(np.mean(values)) if values else None


def auc_value(value) -> float | None:
    if value is None:
        return None
    return float(value["alive_auc"] if isinstance(value, dict) else value)


def summarize(output: Path, manifest: dict) -> dict:
    rows = [json.loads(path.read_text()) for path in sorted((output / "runs").glob("*.json"))]
    expected = len(manifest["seeds"]) * len(manifest["support_modes"])
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} rows, found {len(rows)}")
    arms = {}
    for support_mode in manifest["support_modes"]:
        subset = [row for row in rows if row["support_mode"] == support_mode]
        traces = [trace for row in subset for trace in row["traces"]]
        arms[support_mode] = {
            "runs": len(subset),
            "decisions": sum(row["decisions"] for row in subset),
            "fallback_count": sum(row["fallback_count"] for row in subset),
            "mean_survival": mean(row.get("survival") for row in subset),
            "mean_alive_auc": mean(auc_value(row.get("alive_auc")) for row in subset),
            "mean_run_wall_seconds": mean(row["wall_seconds"] for row in subset),
            "mean_decision_seconds": mean(trace["decision_secs"] for trace in traces),
            "mean_s1_candidates": mean(trace["M"] for trace in traces),
            "mean_search_edges": mean(trace["unique_k"] for trace in traces),
            "mean_simulations": mean(trace["search"]["simulations"] for trace in traces),
            "mean_edge_traversals": mean(trace["search"]["edge_tokens"] for trace in traces),
            "mean_transition_calls": mean(trace["search"]["step_calls"] for trace in traces),
            "mean_critic_calls": mean(trace["search"]["critic_calls"] for trace in traces),
            "mean_leaf_depth": mean(trace["search"]["effective_depth_mean"] for trace in traces),
            "mean_max_depth": mean(trace["search"]["max_depth"] for trace in traces),
            "mean_root_touched": mean(
                sum(edge["N"] > 0 for edge in trace["sampled"]) for trace in traces
            ),
        }
    summary = {
        "schema": "lpbts_s1_fixed_simulation_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": sha256(output / "manifest.json"),
        "complete_runs": len(rows),
        "expected_runs": expected,
        "arms": arms,
        "per_run": [
            {
                "seed": row["seed"],
                "support_mode": row["support_mode"],
                "survival": row.get("survival"),
                "alive_auc": auc_value(row.get("alive_auc")),
                "decisions": row["decisions"],
                "wall_seconds": row["wall_seconds"],
                "result_sha256": sha256(
                    output / "runs" / f"seed{row['seed']}_{row['support_mode']}.json"
                ),
            }
            for row in sorted(rows, key=lambda item: (item["seed"], item["support_mode"]))
        ],
        "interpretation": manifest["interpretation"],
    }
    atomic_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("decision", "episode"), required=True)
    parser.add_argument("--seeds", type=lambda value: parse_csv(value, int), default=[700])
    parser.add_argument(
        "--support-modes",
        type=lambda value: parse_csv(value, str),
        default=list(SUPPORT_MODES),
    )
    parser.add_argument("--simulation-budget", type=int, default=800)
    parser.add_argument("--horizon", type=float, default=30000.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if any(mode not in SUPPORT_MODES for mode in args.support_modes):
        parser.error(f"support modes must come from {SUPPORT_MODES}")
    if args.simulation_budget < 1 or args.horizon <= 0 or args.workers < 1:
        parser.error("simulation budget, horizon, and workers must be positive")
    manifest = ensure_manifest(args.out, build_manifest(args))
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "seed": seed,
            "support_mode": support_mode,
            "mode": args.mode,
            "destination": str(args.out / "runs" / f"seed{seed}_{support_mode}.json"),
            "implementation_sha256": manifest["implementation_sha256"],
            "policy_sha256": manifest["policy_sha256"],
            "critic_sha256": manifest["critic_sha256"],
            "simulation_budget": args.simulation_budget,
            "horizon": args.horizon,
        }
        for seed in args.seeds
        for support_mode in args.support_modes
    ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=context, max_tasks_per_child=1
    ) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            print(json.dumps(future.result(), ensure_ascii=False), flush=True)
    print(json.dumps(summarize(args.out, manifest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
