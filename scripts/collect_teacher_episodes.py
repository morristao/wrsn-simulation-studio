#!/usr/bin/env python3
"""Stage 1a - teacher corpus: run the handcrafted stop-point MCTS teacher and
record the planning state and chosen stop at every decision.

Paper: seeds 1000-1119 (120 episodes) on the training scenario.
    python scripts/collect_teacher_episodes.py --seeds 1000-1119 --out data/teacher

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

from lpbts.teacher import run_teacher_episode  # noqa: E402
from lpbts.training import parse_seeds  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim-time", type=float, default=20000.0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for seed in parse_seeds(a.seeds):
        path = out / f"teacher_s{seed}.json"
        if path.exists():
            continue
        row = run_teacher_episode(seed, sim_time=a.sim_time)
        path.write_text(json.dumps(row))
        labeled = sum(1 for s in row["snapshots"] if s.get("chosen"))
        print(json.dumps({"seed": seed, "survival": row["terminal_survival"],
                          "decisions": row["decisions"], "labeled": labeled,
                          "secs": row["secs"]}), flush=True)


if __name__ == "__main__":
    main()
