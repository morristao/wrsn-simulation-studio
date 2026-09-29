#!/usr/bin/env python3
"""Stage 2b - one teacher-free policy update (checkpoint A -> LP-BTS).

The policy is warm-started from A and fitted to the search's own root visit
distribution over the (<= K) sampled arms, plus 224 uniform negatives from the
rest of the universe (target 0), under the sampled-softmax cross-entropy.
Adam 1e-3, 8 epochs, one decision per step, every fifth decision held out and
a fixed 200-decision validation subset; final-epoch weights kept. The critic
is not touched.

    python scripts/train_policy_update.py --data data/selfplay \
        --warm-start checkpoints/trained/A/policy_A.pt --out checkpoints/trained/B
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lpbts import model as M  # noqa: E402
from lpbts.training import InjectorCache  # noqa: E402

NEG, EPOCHS, LR, SEED, VAL_N = 224, 8, 1e-3, 20260829, 200
MATCH_TOL = 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of selfplay_s*.json")
    ap.add_argument("--warm-start", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
    eps = [json.loads(f.read_text()) for f in sorted(Path(a.data).glob("selfplay_s*.json"))]
    inj = InjectorCache()

    def universe_xy(sd, t):
        i = inj.get_for(sd)
        st = i.from_search_trace(t)
        return st, np.asarray([c.position for c in i.gen.generate(st)], dtype=np.float32)

    items, dropped = [], 0
    for ep in eps:
        sd = int(ep["seed"])
        for t in ep["traces"]:
            _, xy = universe_xy(sd, t)
            idx, ok = [], True
            for ax, ay in (s["xy"] for s in t["sampled"]):
                d = np.hypot(xy[:, 0] - ax, xy[:, 1] - ay)
                j = int(d.argmin())
                if float(d[j]) > MATCH_TOL:
                    ok = False; break
                idx.append(j)
            if not ok or len(set(idx)) != len(idx):
                dropped += 1; continue
            items.append((sd, t, np.asarray(idx), np.asarray(t["pi_search"], np.float64), len(xy)))
    val = [x for i, x in enumerate(items) if i % 5 == 0]
    train = [x for i, x in enumerate(items) if i % 5 != 0]
    vfix = [val[i] for i in rng.choice(len(val), size=min(VAL_N, len(val)), replace=False)]
    print(json.dumps({"episodes": len(eps), "usable_decisions": len(items), "dropped": dropped,
                      "train": len(train), "val_fixed": len(vfix)}), flush=True)

    def load_warm():
        pol = M.ProposalPolicy(zero_init=False)
        pol.load_state_dict(torch.load(a.warm_start, map_location="cpu", weights_only=True)["state_dict"])
        return pol

    pol, base = load_warm(), load_warm()
    opt = torch.optim.Adam(pol.parameters(), lr=LR)

    def ce_to_search(model, decs):
        model.eval(); tot = 0.0
        with torch.no_grad():
            for sd, t, idx, pi, _ in decs:
                st, xy = universe_xy(sd, t)
                z = model.logits(M.build_features(st, xy[idx])).view(-1)
                tot += float(-(torch.as_tensor(pi, dtype=torch.float32) * torch.log_softmax(z, 0)).sum())
        return tot / max(1, len(decs))

    b0 = ce_to_search(base, vfix)
    print(json.dumps({"warm_start_val_CE_to_search": round(b0, 4)}), flush=True)

    hist = []
    for e in range(1, a.epochs + 1):
        pol.train(); order = rng.permutation(len(train)); tot, nb, t0 = 0.0, 0, time.time()
        for i in order:
            sd, t, idx, pi, n_cand = train[i]
            st, xy = universe_xy(sd, t)
            pool = np.setdiff1d(np.arange(n_cand), idx, assume_unique=False)
            neg = rng.choice(len(pool), size=min(NEG, len(pool)), replace=False)
            sub = np.concatenate((idx, pool[neg]))
            tgt = np.zeros(len(sub)); tgt[:len(idx)] = pi
            z = pol.logits(M.build_features(st, xy[sub])).view(-1)
            loss = -(torch.as_tensor(tgt, dtype=torch.float32) * torch.log_softmax(z, 0)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        row = {"epoch": e, "train_loss": tot / max(1, nb), "secs": round(time.time() - t0, 1)}
        if e % 2 == 0 or e == a.epochs:
            row["val_CE_to_search"] = round(ce_to_search(pol, vfix), 4)
        hist.append(row); print(json.dumps(row), flush=True)

    final = hist[-1]["val_CE_to_search"]
    torch.save({"state_dict": pol.state_dict(),
                "meta": {"stage": "teacher_free_update", "warm_start": str(a.warm_start),
                         "episodes": len(eps), "decisions": len(items),
                         "val_CE_to_search": final, "warm_start_val_CE": b0}},
               out / "policy_B.pt")
    (out / "report.json").write_text(json.dumps({"history": hist, "warm_start_val_CE": b0}, indent=1))
    print(json.dumps({"checkpoint": str(out / "policy_B.pt"), "final_val_CE": final,
                      "warm_start_val_CE": b0}), flush=True)


if __name__ == "__main__":
    main()
