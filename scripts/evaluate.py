#!/usr/bin/env python3
"""Evaluate LP-BTS with the frozen checkpoints.

Paper protocol (sealed world, 30,000 s horizon), one world per seed:
    python scripts/evaluate.py --world-seeds 603 --out results/eval
    python scripts/evaluate.py --bank banks/confirmatory.json --worlds 0-4 --out results/eval

Training scenario (seed-generated, 20,000 s horizon):
    python scripts/evaluate.py --training-seeds 900 --out results/eval

Each episode writes one JSON row; a summary line is printed per episode.
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.strategy import DEFAULT_CONFIG  # noqa: E402
from lpbts.training import parse_seeds  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--world-seeds", help="generate central-setting worlds from these seeds, e.g. 600-629")
    src.add_argument("--bank", help="world bank JSON written by make_world_bank.py")
    src.add_argument("--training-seeds", help="seed-generated training scenario(s), e.g. 900")
    ap.add_argument("--worlds", help="with --bank: world indices to run, e.g. 0-4 (default: all)")
    ap.add_argument("--policy", default=str(E.DEFAULT_POLICY))
    ap.add_argument("--critic", default=str(E.DEFAULT_CRITIC))
    ap.add_argument("--edge-budget", type=int, default=DEFAULT_CONFIG["edge_budget"])
    ap.add_argument("--horizon", type=float, default=None,
                    help="seconds (default: 30000 for worlds, 20000 for the training scenario)")
    ap.add_argument("--out", required=True, help="output directory for per-episode JSON rows")
    ap.add_argument("--keep-traces", action="store_true", help="store per-decision search traces")
    a = ap.parse_args()

    torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    policy, critic = E.load_policy(a.policy), E.load_critic(a.critic)
    psha, csha = E.sha256_of(a.policy), E.sha256_of(a.critic)
    cfg = {"edge_budget": a.edge_budget}

    if a.training_seeds:
        for seed in parse_seeds(a.training_seeds):
            row = E.run_training_episode(seed, policy, critic, config=cfg,
                                         sim_time=a.horizon or 20000.0,
                                         policy_sha=psha, critic_sha=csha)
            if not a.keep_traces:
                row.pop("traces", None)
            (out / f"training_s{seed}.json").write_text(json.dumps(row))
            print(json.dumps({"seed": seed, "survival": row["terminal_survival"],
                              "movement": round(row["summary"]["movement"]),
                              "decisions": row["decisions"], "secs": row["secs"]}), flush=True)
        return

    if a.bank:
        bank = json.loads(Path(a.bank).read_text())
        worlds = bank["worlds"]
        idx = parse_seeds(a.worlds) if a.worlds else range(len(worlds))
        jobs = [(i, worlds[i]) for i in idx]
    else:
        jobs = [(s, W.generate_world(s, f"lpbts-central-{s}")) for s in parse_seeds(a.world_seeds)]

    for tag, world in jobs:
        row = E.run_world_episode(world, policy, critic, config=cfg, horizon=a.horizon or W.HORIZON,
                                  policy_sha=psha, critic_sha=csha, keep_traces=a.keep_traces)
        (out / f"world_{tag}.json").write_text(json.dumps(row))
        print(json.dumps({"world": tag, "scenario_sha256": row["scenario_sha256"][:12],
                          "survival": row["survival"], "alive_auc": round(row["alive_auc"], 4),
                          "movement": round(row["movement"]), "decisions": row["decisions"],
                          "secs": row["secs"]}), flush=True)


if __name__ == "__main__":
    main()
