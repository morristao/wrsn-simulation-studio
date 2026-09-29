#!/usr/bin/env python3
"""Stage 1b - imitation labels from the teacher corpus.

For every recorded teacher decision the state is rebuilt through the live
adapter, and
  * the full LP-BTS candidate universe is generated (features at train time),
  * ``label``     = index of the teacher's executed stop in that universe,
  * ``teacher32`` = indices of the teacher's own 32-candidate set.

    python scripts/build_bootstrap_dataset.py --teacher data/teacher --out data/bootstrap
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lpbts.training import StateInjector  # noqa: E402
from mcts.az_region_search_env import RegionChargingSearchEnv  # noqa: E402
from nn.region_charging_candidates import RegionCandidateGenerator  # noqa: E402

MATCH_TOL = 1.0   # metres; teacher stops map at distance 0.0, this is a tripwire


def build_episode(ep: dict) -> dict:
    seed, rate = int(ep["seed"]), float(ep["rate"])
    inj = StateInjector(seed, rate)
    # the teacher's own 32-candidate set, constructed exactly as the teacher does
    cap_gen = RegionCandidateGenerator(charging_range=float(ep["charging_range"]),
                                       hard_cap=32, allowed_kinds=None)
    cap_env = RegionChargingSearchEnv(candidate_generator=cap_gen,
                                      charging_range=float(ep["charging_range"]),
                                      use_urgency_prior=True,
                                      root_action_universe_reuse=False,
                                      include_base_action=False)
    decisions, dropped = [], 0
    for s in ep["snapshots"]:
        ch = s.get("chosen")
        if not ch:
            dropped += 1
            continue
        state = inj.from_teacher_snapshot(s)
        cands = inj.gen.generate(state)
        xy = np.asarray([c.position for c in cands], dtype=np.float32)
        d = np.hypot(xy[:, 0] - ch["x"], xy[:, 1] - ch["y"])
        j = int(d.argmin())
        if float(d[j]) > MATCH_TOL:
            dropped += 1
            continue
        teacher32 = []
        for a in cap_env.legal_actions(state):
            dd = np.hypot(xy[:, 0] - a.target_position[0], xy[:, 1] - a.target_position[1])
            k = int(dd.argmin())
            if float(dd[k]) <= 1.0:
                teacher32.append(k)
        decisions.append({
            "decision_index": int(s["decision_index"]),
            "current_time": float(s["current_time"]),
            "charger_position": s["charger_position"],
            "charger_energy": float(s["charger_energy"]),
            "sensor_energies": s["sensor_energies"],
            "sensor_alive": s["sensor_alive"],
            "cand_xy": xy.tolist(),
            "label": j,
            "teacher32": sorted(set(teacher32)),
            "M": int(len(cands)),
        })
    return {"seed": seed, "rate": rate, "terminal_survival": float(ep["terminal_survival"]),
            "n_decisions": len(decisions), "n_dropped": dropped, "decisions": decisions}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="directory of teacher_s*.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.teacher).glob("teacher_s*.json")):
        ep = json.loads(f.read_text())
        path = out / f"lab_s{int(ep['seed'])}.json"
        if path.exists():
            continue
        lab = build_episode(ep)
        path.write_text(json.dumps(lab))
        print(json.dumps({"seed": lab["seed"], "kept": lab["n_decisions"], "dropped": lab["n_dropped"]}),
              flush=True)


if __name__ == "__main__":
    main()
