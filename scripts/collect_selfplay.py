#!/usr/bin/env python3
"""Stage 2a - teacher-free self-play: run LP-BTS search with a given policy
and the frozen critic, recording the root visit distribution over the sampled
arms at every decision. No teacher is queried.

Paper: checkpoint A, seeds 800-839, B_edge = 2048.
    python scripts/collect_selfplay.py --policy checkpoints/trained/A/policy_A.pt \
        --seeds 800-839 --out data/selfplay

Episodes are independent; run several processes on disjoint seed ranges to
parallelise.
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

from lpbts import episodes as E  # noqa: E402
from lpbts.strategy import DEFAULT_CONFIG  # noqa: E402
from lpbts.training import parse_seeds  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--critic", default=str(E.DEFAULT_CRITIC))
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--edge-budget", type=int, default=DEFAULT_CONFIG["edge_budget"])
    ap.add_argument("--sim-time", type=float, default=20000.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    policy, critic = E.load_policy(a.policy), E.load_critic(a.critic)
    psha, csha = E.sha256_of(a.policy), E.sha256_of(a.critic)
    for seed in parse_seeds(a.seeds):
        path = out / f"selfplay_s{seed}.json"
        if path.exists():
            continue
        row = E.run_training_episode(seed, policy, critic, config={"edge_budget": a.edge_budget},
                                     sim_time=a.sim_time, policy_sha=psha, critic_sha=csha)
        path.write_text(json.dumps(row))
        print(json.dumps({"seed": seed, "survival": row["terminal_survival"],
                          "decisions": row["decisions"], "secs": row["secs"]}), flush=True)


if __name__ == "__main__":
    main()
