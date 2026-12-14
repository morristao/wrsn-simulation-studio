#!/usr/bin/env python3
"""Opt-in root-shortlist evaluation. Learned checkpoint OR explicit control required."""
import os
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from pathlib import Path
import subprocess
import platform
import time
import numpy as np
import torch

from lpbts import episodes as E, worlds as W
from alive_auc import alive_auc_from_logger
from lpbts.root_pool import RootPoolStrategy, LearnedSelector, PolicyTopSelector
from lpbts.training import parse_seeds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--selector-checkpoint")
    source.add_argument("--policy-top-control", action="store_true")
    ap.add_argument("--seeds", default="1700")
    ap.add_argument("--sensors", type=int, default=250)
    ap.add_argument("--horizon", type=float, default=30000)
    ap.add_argument("--pool-size", type=int, default=32)
    ap.add_argument("--edge-budget", type=int, default=2048)
    ap.add_argument("--max-depth", type=int, default=16)
    ap.add_argument("--allow-repeat", action="store_true")
    ap.add_argument("--node-prior", choices=("policy", "uniform"), default="policy")
    ap.add_argument("--single-decision", action="store_true", help="integration/timing only; no episode outcome")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    policy, critic = E.load_policy(), E.load_critic()
    selector = LearnedSelector(a.selector_checkpoint) if a.selector_checkpoint else PolicyTopSelector(policy)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"pool_size": a.pool_size, "edge_budget": a.edge_budget, "max_depth": a.max_depth,
           "no_repeat": not a.allow_repeat, "node_prior": a.node_prior}
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    sources = {str(p.relative_to(E.REPO)): E.sha256_of(p) for p in
               sorted((E.REPO / "lpbts").glob("*.py"))}
    sources["scripts/run_root_pool.py"] = E.sha256_of(__file__)
    for seed in parse_seeds(a.seeds):
        path = out / f"world_{seed}.json"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}; use a fresh output directory")
        world = W.generate_world(seed, f"root-pool-development-{seed}", {"sensor_count": a.sensors})
        sim = W.build_world_simulator(world, RootPoolStrategy, {
            "policy": policy, "critic": critic, "selector": selector,
            "policy_sha": E.sha256_of(E.DEFAULT_POLICY), "critic_sha": E.sha256_of(E.DEFAULT_CRITIC),
            **cfg}, horizon=a.horizon)
        physics = W.physical_fingerprint(sim, world, horizon=a.horizon)
        started = time.perf_counter()
        if a.single_decision:
            sim.route_strategy.select_next_sensor_to_charge(sim.charger, sim.sensors)
        else:
            sim.run()
        seconds = time.perf_counter() - started
        st = sim.route_strategy
        summary = E.summary_row(sim.data_logger.get_summary(sim))
        row = {"kind": "development_root_pool", "seed": seed, "selector": selector.name,
            "trained_selector": bool(a.selector_checkpoint), "config": cfg,
            "source_commit": source_commit, "source_sha256": sources,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": torch.__version__, "threads": torch.get_num_threads()},
            "policy_sha256": E.sha256_of(E.DEFAULT_POLICY),
            "critic_sha256": E.sha256_of(E.DEFAULT_CRITIC),
            "selector_sha256": E.sha256_of(a.selector_checkpoint) if a.selector_checkpoint else None,
            "physics_sha256": physics, "world": world, "horizon": a.horizon,
            "single_decision_only": a.single_decision,
            "summary": None if a.single_decision else summary, "seconds": seconds,
            "alive_auc": None if a.single_decision else alive_auc_from_logger(
                sim.data_logger, sensor_count=len(sim.sensors), horizon=a.horizon),
            "fallback_count": st.fallback_count, "traces": st.traces}
        path.write_text(json.dumps(row, indent=2))
        print(json.dumps({"seed": seed, "selector": selector.name, "decisions": len(st.traces),
                          "seconds": seconds, "single_decision_only": a.single_decision,
                          "summary": row["summary"]}), flush=True)


if __name__ == "__main__":
    main()
