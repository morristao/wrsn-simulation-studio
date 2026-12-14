#!/usr/bin/env python3
"""Run the bounded, opt-in LP-BTS S1/S2/S3 candidate-selector comparison."""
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
from lpbts.coverage_selector_experiment import CoverageSelectorStrategy  # noqa: E402
from lpbts.coverage_selectors import (  # noqa: E402
    DEFAULT_SATURATION_ETA,
    DEFAULT_SELECTOR_CAP,
    DEFAULT_TTD_FLOOR_SECONDS,
    SELECTOR_NAMES,
)
from lpbts.strategy import DEFAULT_CONFIG  # noqa: E402


SCHEMA = "lpbts_coverage_selector_s123_experiment_v1"
DEFAULT_OUT = ROOT / "results" / "coverage_selector_s123_v1"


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


def implementation_hashes() -> tuple[dict[str, str], str]:
    paths = [
        ROOT / "lpbts" / "coverage_selectors.py",
        ROOT / "lpbts" / "coverage_selector_experiment.py",
        ROOT / "lpbts" / "search.py",
        ROOT / "lpbts" / "strategy.py",
        ROOT / "lpbts" / "model.py",
        ROOT / "lpbts" / "worlds.py",
        ROOT / "simulator" / "nn" / "region_charging_candidates.py",
        ROOT / "simulator" / "mcts" / "az_region_search_env.py",
        ROOT / "docs" / "experiments" / "coverage_selector_s123_protocol.md",
        Path(__file__).resolve(),
    ]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    combined = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, combined


def parse_csv_ints(value: str) -> list[int]:
    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("seeds must be a non-empty unique comma-separated list")
    return values


def parse_methods(value: str) -> list[str]:
    methods = [part.strip().upper() for part in value.split(",") if part.strip()]
    if not methods or len(methods) != len(set(methods)) or any(m not in SELECTOR_NAMES for m in methods):
        raise argparse.ArgumentTypeError("methods must be unique values from S1,S2,S3")
    return methods


def build_manifest(args) -> dict:
    hashes, implementation_sha = implementation_hashes()
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except subprocess.CalledProcessError:
        source_commit = None
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "implementation_sha256": implementation_sha,
        "source_files": hashes,
        "policy_sha256": E.sha256_of(E.DEFAULT_POLICY),
        "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC),
        "mode": args.mode,
        "seeds": args.seeds,
        "methods": args.methods,
        "horizon": args.horizon,
        "selector": {
            "cap": args.selector_cap,
            "ttd_floor_seconds": args.ttd_floor_seconds,
            "saturation_eta": args.saturation_eta,
            "equal_coverage_representatives": 1,
        },
        "lpbts_config": {**DEFAULT_CONFIG, "edge_budget": args.edge_budget},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "networkx": networkx.__version__,
            "threads_per_worker": 1,
            "workers": args.workers,
        },
        "interpretation": (
            "development evidence only; no confirmatory bank, checkpoint promotion, "
            "training, allocator change or multi-charger claim"
        ),
    }


def ensure_manifest(out: Path, manifest: dict) -> dict:
    target = out / "manifest.json"
    identity_keys = (
        "schema", "implementation_sha256", "policy_sha256", "critic_sha256", "mode",
        "seeds", "methods", "horizon", "selector", "lpbts_config",
    )
    if target.exists():
        existing = json.loads(target.read_text())
        differences = [key for key in identity_keys if existing.get(key) != manifest.get(key)]
        if differences:
            raise RuntimeError(f"refuse incompatible output reuse; mismatched {differences}")
        return existing
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(target, manifest)
    return manifest


def run_job(job: dict) -> dict:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = int(job["seed"])
    method = str(job["method"])
    destination = Path(job["destination"])
    if destination.exists():
        row = json.loads(destination.read_text())
        if row.get("implementation_sha256") != job["implementation_sha256"]:
            raise RuntimeError(f"incompatible cached result {destination}")
        return {"seed": seed, "method": method, "cached": True}

    policy = E.load_policy()
    critic = E.load_critic()
    world = W.generate_world(seed, f"coverage-selector-s123-development-{seed}")
    kwargs = {
        "policy": policy,
        "critic": critic,
        "policy_sha": job["policy_sha256"],
        "critic_sha": job["critic_sha256"],
        "selector_method": method,
        "selector_cap": job["selector_cap"],
        "ttd_floor_seconds": job["ttd_floor_seconds"],
        "saturation_eta": job["saturation_eta"],
        "edge_budget": job["edge_budget"],
    }
    simulator = W.build_world_simulator(
        world,
        CoverageSelectorStrategy,
        kwargs,
        horizon=job["horizon"],
    )
    started = time.perf_counter()
    cpu_started = time.process_time()
    if job["mode"] == "decision":
        simulator.route_strategy.select_next_sensor_to_charge(simulator.charger, simulator.sensors)
    else:
        simulator.run()
    wall_seconds = time.perf_counter() - started
    cpu_seconds = time.process_time() - cpu_started
    strategy = simulator.route_strategy
    summary = simulator.data_logger.get_summary(simulator)
    row = {
        "schema": SCHEMA,
        "seed": seed,
        "method": method,
        "mode": job["mode"],
        "implementation_sha256": job["implementation_sha256"],
        "scenario_sha256": world["scenario_sha256"],
        "policy_sha256": job["policy_sha256"],
        "critic_sha256": job["critic_sha256"],
        "edge_budget": job["edge_budget"],
        "selector_cap": job["selector_cap"],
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
            simulator.data_logger,
            sensor_count=len(simulator.sensors),
            horizon=job["horizon"],
        )
    atomic_json(destination, row)
    return {
        "seed": seed,
        "method": method,
        "cached": False,
        "wall_seconds": wall_seconds,
        "decisions": len(strategy.traces),
        "survival": row.get("survival"),
    }


def _mean(values) -> float | None:
    values = [float(value) for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _alive_auc_value(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, dict):
        if value.get("schema_version") != "alive_auc_v1" or "alive_auc" not in value:
            raise ValueError("unrecognized structured alive-AUC payload")
        return float(value["alive_auc"])
    return float(value)


def summarize(out: Path, manifest: dict) -> dict:
    rows = [json.loads(path.read_text()) for path in sorted((out / "runs").glob("*.json"))]
    expected = len(manifest["seeds"]) * len(manifest["methods"])
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} run rows, found {len(rows)}")
    method_rows = {}
    for method in manifest["methods"]:
        subset = [row for row in rows if row["method"] == method]
        traces = [trace for row in subset for trace in row["traces"]]
        roots = [trace["coverage_selector"]["root"] for trace in traces]
        method_rows[method] = {
            "runs": len(subset),
            "decisions": sum(row["decisions"] for row in subset),
            "fallback_count": sum(row["fallback_count"] for row in subset),
            "mean_survival": _mean(row.get("survival") for row in subset),
            "mean_alive_auc": _mean(_alive_auc_value(row.get("alive_auc")) for row in subset),
            "mean_run_wall_seconds": _mean(row["wall_seconds"] for row in subset),
            "mean_decision_seconds": _mean(trace["decision_secs"] for trace in traces),
            "mean_root_full_candidates": _mean(root["input_candidates"] for root in roots),
            "mean_root_unique_signatures": _mean(
                root["unique_coverage_signatures"] for root in roots
            ),
            "mean_root_retained_candidates": _mean(root["retained_candidates"] for root in roots),
            "mean_root_compression_ratio": _mean(
                root["compression_ratio_from_full"] for root in roots
            ),
            "mean_root_coverage_fraction": _mean(root["coverage_fraction"] for root in roots),
            "mean_root_weighted_coverage_fraction": _mean(
                root["weighted_coverage_fraction"] for root in roots
            ),
            "mean_root_membership": _mean(root["mean_membership"] for root in roots),
            "mean_root_selector_seconds": _mean(
                root["collapse_seconds"] + root["selection_seconds"] for root in roots
            ),
            "mean_effective_search_depth": _mean(
                trace["search"]["effective_depth_mean"] for trace in traces
            ),
            "mean_max_search_depth": _mean(trace["search"]["max_depth"] for trace in traces),
            "mean_simulations": _mean(trace["search"]["simulations"] for trace in traces),
            "mean_edge_tokens": _mean(trace["search"]["edge_tokens"] for trace in traces),
        }
    summary = {
        "schema": "lpbts_coverage_selector_s123_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": sha256(out / "manifest.json"),
        "complete_runs": len(rows),
        "expected_runs": expected,
        "methods": method_rows,
        "per_run": [
            {
                "seed": row["seed"],
                "method": row["method"],
                "survival": row.get("survival"),
                "alive_auc": _alive_auc_value(row.get("alive_auc")),
                "decisions": row["decisions"],
                "wall_seconds": row["wall_seconds"],
                "result_sha256": sha256(out / "runs" / f"seed{row['seed']}_{row['method']}.json"),
            }
            for row in sorted(rows, key=lambda item: (item["seed"], item["method"]))
        ],
        "interpretation": manifest["interpretation"],
    }
    atomic_json(out / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", choices=("decision", "episode"), required=True)
    parser.add_argument("--seeds", type=parse_csv_ints, default=parse_csv_ints("700"))
    parser.add_argument("--methods", type=parse_methods, default=parse_methods("S1,S2,S3"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--horizon", type=float, default=30000.0)
    parser.add_argument("--edge-budget", type=int, default=2048)
    parser.add_argument("--selector-cap", type=int, default=DEFAULT_SELECTOR_CAP)
    parser.add_argument("--ttd-floor-seconds", type=float, default=DEFAULT_TTD_FLOOR_SECONDS)
    parser.add_argument("--saturation-eta", type=float, default=DEFAULT_SATURATION_ETA)
    args = parser.parse_args()
    if args.workers < 1 or args.edge_budget < 1 or args.horizon <= 0:
        parser.error("workers, edge budget and horizon must be positive")
    manifest = ensure_manifest(args.out, build_manifest(args))
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in args.seeds:
        for method in args.methods:
            jobs.append({
                "seed": seed,
                "method": method,
                "mode": args.mode,
                "destination": str(args.out / "runs" / f"seed{seed}_{method}.json"),
                "implementation_sha256": manifest["implementation_sha256"],
                "policy_sha256": manifest["policy_sha256"],
                "critic_sha256": manifest["critic_sha256"],
                "edge_budget": args.edge_budget,
                "selector_cap": args.selector_cap,
                "ttd_floor_seconds": args.ttd_floor_seconds,
                "saturation_eta": args.saturation_eta,
                "horizon": args.horizon,
            })
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        max_tasks_per_child=1,
    ) as pool:
        futures = {pool.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            print(json.dumps(future.result(), ensure_ascii=False), flush=True)
    print(json.dumps(summarize(args.out, manifest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
