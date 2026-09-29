#!/usr/bin/env python3
"""Stage 1c - bootstrap checkpoint A by listwise imitation of the teacher.

Per decision the target is: teacher's executed stop 0.5, the other members of
the teacher's 32-candidate set share 0.5, and 224 negatives drawn uniformly
from the rest of the full universe get 0. Loss = sampled-softmax cross-entropy
over {teacher set U negatives}. Adam 1e-3, 8 epochs, one decision per step,
episode-level split holding out every fifth seed; final-epoch weights kept.

    python scripts/train_bootstrap.py --data data/bootstrap --out checkpoints/trained/A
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

NEG, EPOCHS, LR, VAL_N, SEED = 224, 8, 1e-3, 200, 20260827


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of lab_s*.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    train_eps, val_eps = [], []
    for f in sorted(Path(a.data).glob("lab_s*.json")):
        ep = json.loads(f.read_text())
        (val_eps if int(ep["seed"]) % 5 == 0 else train_eps).append(ep)
    inj = InjectorCache()

    train = [(ep, d) for ep in train_eps for d in ep["decisions"] if d.get("teacher32")]
    val = [(ep, d) for ep in val_eps for d in ep["decisions"] if d.get("teacher32")]
    vidx = rng.choice(len(val), size=min(VAL_N, len(val)), replace=False)
    val_fixed = [val[i] for i in vidx]
    print(json.dumps({"train_dec": len(train), "val_dec": len(val), "val_fixed": len(val_fixed)}), flush=True)

    def rank_eval(pol, decs):
        pol.eval()
        ranks, r16, r32, r64 = [], [], [], []
        with torch.no_grad():
            for ep, d in decs:
                st = inj.get_for(int(ep["seed"]), float(ep["rate"])).from_teacher_snapshot(d)
                xy = np.asarray(d["cand_xy"], dtype=np.float32)
                z = pol.logits(M.build_features(st, xy)).detach().cpu().numpy()
                order = np.argsort(-z)
                pos = np.zeros(len(xy), bool); pos[d["teacher32"]] = True
                ranks.append(int((z > z[d["label"]]).sum()))
                for k, acc in ((16, r16), (32, r32), (64, r64)):
                    acc.append(pos[order[:k]].sum() / min(len(d["teacher32"]), k))
        return {"median_exec_rank": int(np.median(ranks)), "recall16": float(np.mean(r16)),
                "recall32": float(np.mean(r32)), "recall64": float(np.mean(r64))}

    # The paper's run initialised a reference network before the trained one;
    # replaying that draw keeps the torch RNG stream, hence the initial
    # weights of checkpoint A, identical for a rerun with the same data.
    M.ProposalPolicy(zero_init=False)
    policy = M.ProposalPolicy(zero_init=False)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    hist = []
    order = np.arange(len(train))
    for epoch in range(1, a.epochs + 1):
        policy.train(); rng.shuffle(order)
        tot, nb, t0 = 0.0, 0, time.time()
        for i in order:
            ep, d = train[i]
            st = inj.get_for(int(ep["seed"]), float(ep["rate"])).from_teacher_snapshot(d)
            xy = np.asarray(d["cand_xy"], dtype=np.float32)
            n_cand = len(xy)
            pos = list(d["teacher32"])
            posset = set(pos)
            negpool = np.array([j for j in range(n_cand) if j not in posset])
            neg = rng.choice(len(negpool), size=min(NEG, len(negpool)), replace=False)
            sub = np.concatenate((pos, negpool[neg]))
            tgt = np.zeros(len(sub))
            others = [k for k, j in enumerate(pos) if j != d["label"]]
            exec_k = [k for k, j in enumerate(pos) if j == d["label"]]
            if exec_k and others:
                tgt[exec_k[0]] = 0.5
                tgt[others] = 0.5 / len(others)
            else:
                tgt[:len(pos)] = 1.0 / len(pos)
            z = policy.logits(M.build_features(st, xy[sub]))
            loss = -(torch.as_tensor(tgt, dtype=torch.float32) * torch.log_softmax(z.view(-1), 0)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        row = {"epoch": epoch, "train_loss": tot / max(1, nb), "secs": round(time.time() - t0, 1)}
        if epoch % 2 == 0 or epoch == a.epochs:
            row["val"] = rank_eval(policy, val_fixed)
        hist.append(row); print(json.dumps(row), flush=True)

    torch.save({"state_dict": policy.state_dict(),
                "meta": {"stage": "bootstrap_A", "objective": "executed 0.5 + teacher set 0.5",
                         "final_val": hist[-1].get("val")}},
               out / "policy_A.pt")
    (out / "report.json").write_text(json.dumps({"history": hist}, indent=1))
    print(json.dumps({"checkpoint": str(out / "policy_A.pt"), "final_val": hist[-1].get("val")}), flush=True)


if __name__ == "__main__":
    main()
