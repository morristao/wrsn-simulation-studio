#!/usr/bin/env python3
"""Collect reproducible AlphaZero-style unified S1 self-play episodes.

Only self-play gets root Dirichlet noise and visit-count action sampling.
Evaluation must leave both controls at zero so it remains deterministic.
Every written trace includes an exact post-episode future Alive-AUC return for
the value head, plus full policy/search provenance for later replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT / "simulator"
for path in (str(ROOT), str(SIMULATOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch  # noqa: E402

from lpbts import episodes as E  # noqa: E402
from lpbts import unified_training as U  # noqa: E402
from lpbts.training import parse_seeds  # noqa: E402
from lpbts.unified_model import UnifiedPolicyValueNetwork  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(path: Path) -> UnifiedPolicyValueNetwork:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UnifiedPolicyValueNetwork()
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--sim-time", type=float, default=6000.0)
    parser.add_argument("--root-dirichlet-epsilon", type=float, default=0.25)
    parser.add_argument("--root-dirichlet-total-concentration", type=float, default=10.0)
    parser.add_argument("--selfplay-temperature", type=float, default=1.0)
    parser.add_argument("--selfplay-temperature-decisions", type=int, default=12)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output path must be new")
    if args.simulations < 1 or args.sim_time <= 0.0:
        parser.error("simulations and sim-time must be positive")
    if not 0.0 <= args.root_dirichlet_epsilon <= 1.0:
        parser.error("root-dirichlet-epsilon must be in [0, 1]")
    if args.root_dirichlet_total_concentration <= 0.0:
        parser.error("root-dirichlet-total-concentration must be positive")
    if args.selfplay_temperature < 0.0 or args.selfplay_temperature_decisions < 0:
        parser.error("invalid self-play temperature schedule")
    args.out.mkdir(parents=True)
    E.pin_threads(1)
    model = load_model(args.checkpoint)
    checkpoint_sha = sha256(args.checkpoint)
    config = {
        "simulation_budget": args.simulations,
        "root_dirichlet_epsilon": args.root_dirichlet_epsilon,
        "root_dirichlet_total_concentration": args.root_dirichlet_total_concentration,
        "selfplay_temperature": args.selfplay_temperature,
        "selfplay_temperature_decisions": args.selfplay_temperature_decisions,
    }
    manifest = {
        "schema": "lpbts_unified_selfplay_collection_v2",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "seeds": parse_seeds(args.seeds), "config": config,
        "sim_time": args.sim_time,
    }
    (args.out / "collection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for seed in manifest["seeds"]:
        path = args.out / f"selfplay_s{seed}.json"
        row = U.run_training_episode(
            seed, model, model_sha=checkpoint_sha, config=config,
            sim_time=args.sim_time,
        )
        path.write_text(json.dumps(row))
        targets = [trace["training_targets"]["value"] for trace in row["traces"]]
        print(json.dumps({
            "seed": seed, "decisions": row["decisions"], "secs": row["secs"],
            "terminal_survival": row["terminal_survival"],
            "value_target_min": min(targets), "value_target_max": max(targets),
        }), flush=True)


if __name__ == "__main__":
    main()
