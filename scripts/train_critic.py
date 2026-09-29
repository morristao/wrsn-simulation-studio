#!/usr/bin/env python3
"""Train the value critic V_phi on self-play episodes.

Target: the terminal survival of the episode each state came from (MSE).
Adam 1e-3, batch 32, gradient clipping 5, 8 epochs, at most 60 states per
episode (evenly spaced), best-validation checkpoint. Episodes are split
70/15/15 by seed, so no state leaks across train/validation/test.

The paper's frozen critic (checkpoints/lpbts_critic.pt) was trained with this
procedure in an earlier development generation, on 79 self-play episodes
(about 3,300 states) produced by a different search operator; it was then
held fixed for checkpoint A, the teacher-free update and all evaluation.
Any directory of episode rows with search traces works as input, e.g. the
output of collect_selfplay.py.

    python scripts/train_critic.py --data data/selfplay --out checkpoints/trained/critic
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lpbts import model as M  # noqa: E402
from lpbts.training import state_from_trace  # noqa: E402


def split_by_seed(seeds):
    u = sorted(set(int(x) for x in seeds))
    n = len(u); ntr = int(round(0.70 * n)); nva = int(round(0.15 * n))
    return set(u[:ntr]), set(u[ntr:ntr + nva]), set(u[ntr + nva:])


def load(data_dir, pattern, max_decisions):
    eps = [json.loads(f.read_text()) for f in sorted(Path(data_dir).glob(pattern))]
    tr_s, va_s, te_s = split_by_seed(ep["seed"] for ep in eps)
    rows = {"train": [], "val": [], "test": []}
    for ep in eps:
        seed = int(ep["seed"])
        split = "train" if seed in tr_s else "val" if seed in va_s else "test"
        trs = ep["traces"]
        if max_decisions and len(trs) > max_decisions:
            idx = np.linspace(0, len(trs) - 1, max_decisions).astype(int)
            trs = [trs[i] for i in idx]
        for tr in trs:
            rows[split].append((ep, tr, float(ep["terminal_survival"]), seed))
    return rows, len(eps)


def evaluate(model, feats, ys):
    model.eval()
    with torch.no_grad():
        p = torch.stack([model(f) for f in feats])
    err = p - ys
    ss_res = float((err ** 2).sum()); ss_tot = float(((ys - ys.mean()) ** 2).sum())
    return {"n": len(ys), "mae": float(err.abs().mean()), "rmse": float((err ** 2).mean().sqrt()),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "pred_mean": float(p.mean()), "pred_std": float(p.std()),
            "target_mean": float(ys.mean()), "target_std": float(ys.std())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pattern", default="*.json", help="episode file glob inside --data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-decisions", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20260820)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    rows, n_eps = load(a.data, a.pattern, a.max_decisions)
    assert rows["train"] and rows["val"] and rows["test"], "need episodes for all three splits"
    print(json.dumps({"episodes": n_eps, **{k: len(v) for k, v in rows.items()}}), flush=True)

    t0 = time.perf_counter()
    feats = {k: [M.build_features(state_from_trace(ep, tr), None) for ep, tr, _y, _s in v]
             for k, v in rows.items()}
    ys = {k: torch.tensor([y for _e, _t, y, _s in v], dtype=torch.float32) for k, v in rows.items()}
    critic = M.ValueCritic()
    opt = torch.optim.Adam(critic.parameters(), lr=a.lr)
    hist, best, best_state = [], float("inf"), None
    order = np.arange(len(feats["train"]))
    for e in range(a.epochs):
        critic.train(); np.random.shuffle(order); tot = 0.0
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            pred = torch.stack([critic(feats["train"][j]) for j in idx])
            loss = torch.nn.functional.mse_loss(pred, ys["train"][idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
            opt.step(); tot += loss.item() * len(idx)
        va = evaluate(critic, feats["val"], ys["val"])
        hist.append({"epoch": e, "train_mse": tot / len(order), **{f"val_{k}": v for k, v in va.items()}})
        print(json.dumps(hist[-1]), flush=True)
        if va["rmse"] < best:
            best = va["rmse"]; best_state = {k: v.clone() for k, v in critic.state_dict().items()}
    critic.load_state_dict(best_state)
    test = evaluate(critic, feats["test"], ys["test"])
    torch.save({"state_dict": critic.state_dict(), "meta": {"stage": "critic", "test": test}},
               out / "critic.pt")
    (out / "report.json").write_text(json.dumps({"history": hist, "test": test,
                                                 "secs": round(time.perf_counter() - t0, 1)}, indent=1))
    print(json.dumps({"checkpoint": str(out / "critic.pt"), "test": test}), flush=True)


if __name__ == "__main__":
    main()
