#!/usr/bin/env python3
"""Train a multi-label shortlist model from explicit, audited offline labels.

JSONL contract and teacher-label limitations: docs/experiments/root_pool_design.md.
No labels are inferred from unvisited actions or from a frozen policy ranking.
"""
import os
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from lpbts.root_pool import CandidateSelector, FEATURE_SCHEMA, FEATURE_NAMES


def labelled_loss(logits, targets, observed):
    """Balanced soft-label BCE. Unknown actions have exactly zero direct loss."""
    if not observed.any():
        raise ValueError("sample has no observed labels")
    z, y = logits[observed], targets[observed]
    if not torch.isfinite(y).all() or (y < 0).any() or (y > 1).any():
        raise ValueError("observed targets must be finite in [0,1]")
    # Per-state class balance; no assumption that every omitted action is bad.
    pos = y.sum().clamp_min(1)
    neg = (1 - y).sum().clamp_min(1)
    return (-y * F.logsigmoid(z) / pos - (1 - y) * F.logsigmoid(-z) / neg).sum() / 2


def load_records(path):
    records = []
    groups = {}
    for line in Path(path).read_text().splitlines():
        d = json.loads(line)
        if d["feature_schema"] != FEATURE_SCHEMA or d["split"] not in ("train", "validation"):
            raise ValueError("invalid schema or split")
        provenance = d.get("teacher_provenance", {})
        if not all(provenance.get(k) for k in ("source_commit", "config", "label_definition")):
            raise ValueError("teacher provenance requires source_commit/config/label_definition")
        group = str(d["episode_id"])
        if group in groups and groups[group] != d["split"]:
            raise ValueError("episode leakage between train and validation")
        groups[group] = d["split"]
        x = np.asarray(d["features"], dtype=np.float32)
        y = np.asarray(d["targets"], dtype=np.float32)
        mask = np.asarray(d["observed"], dtype=bool)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or len(x) == 0:
            raise ValueError("invalid feature matrix")
        if y.shape != (len(x),) or mask.shape != y.shape or not np.isfinite(x).all():
            raise ValueError("invalid target/mask/features")
        if len(d["candidate_ids"]) != len(x) or len(set(d["candidate_ids"])) != len(x):
            raise ValueError("candidate ids must uniquely align with feature rows")
        observed = y[mask]
        if not np.isfinite(observed).all() or (observed < 0).any() or (observed > 1).any():
            raise ValueError("invalid observed targets")
        if not (observed > 0).any() or not (observed < 1).any():
            raise ValueError("each training state needs positive and negative evidence")
        # Unknown targets can be NaN in raw records; use finite padding only.
        y = np.where(mask, y, 0)
        records.append((d, torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)))
    for split in ("train", "validation"):
        if not any(d["split"] == split for d, *_ in records):
            raise ValueError(f"missing {split} episodes")
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1710)
    ap.add_argument("--width", type=int, default=32)
    a = ap.parse_args()
    if a.epochs < 1 or a.width < 1:
        raise ValueError("epochs and width must be positive")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("training output directory must be empty")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    records = load_records(a.data)
    train = [r for r in records if r[0]["split"] == "train"]
    val = [r for r in records if r[0]["split"] == "validation"]
    model = CandidateSelector(a.width)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = float("inf")
    history = []
    provenance = {"data_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),
        "seed": a.seed, "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).resolve(), Path(__file__).resolve().parents[1] / "lpbts/root_pool.py")},
        "train_episodes": sorted({r[0]["episode_id"] for r in train}),
        "validation_episodes": sorted({r[0]["episode_id"] for r in val}),
        "teacher_provenance": [r[0]["teacher_provenance"] for r in records]}
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        for index in rng.permutation(len(train)):
            _, x, y, mask = train[index]
            loss = labelled_loss(model(x), y, mask)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        validation, recall = [], []
        with torch.no_grad():
            for d, x, y, mask in val:
                z = model(x)
                validation.append(float(labelled_loss(z, y, mask)))
                order = sorted(range(len(z)), key=lambda i: (-float(z[i]), d["candidate_ids"][i]))[:32]
                recall.append(float(y[order].sum() / y.sum()))
        score = float(np.mean(validation))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": score,
               "observed_teacher_positive_mass_recall32": float(np.mean(recall))}
        history.append(row)
        if score < best:
            best = score
            torch.save({"state_dict": model.state_dict(), "width": a.width,
                "feature_schema": FEATURE_SCHEMA, "training_provenance": provenance,
                "selected_epoch": epoch, "validation": row}, out / "selector.pt")
        print(json.dumps(row), flush=True)
    (out / "training.json").write_text(json.dumps({"provenance": provenance, "history": history}, indent=2))


if __name__ == "__main__":
    main()
