#!/usr/bin/env python3
"""Jointly update unified policy and value heads from unified MCTS episodes.

Policy targets are root visit distributions on the deterministic S1 support;
value targets are terminal survival.  Both losses backpropagate through the
same encoder in every optimizer step.  The input checkpoint is never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT / "simulator"
for path in (str(ROOT), str(SIMULATOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lpbts import model as M  # noqa: E402
from lpbts.training import state_from_trace  # noqa: E402
from lpbts.unified_model import UnifiedPolicyValueNetwork  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = UnifiedPolicyValueNetwork()
    model.load_state_dict(payload["state_dict"])
    return model


def load_items(data, max_decisions, *, require_value_target):
    paths = sorted(Path(data).glob("selfplay_s*.json"))
    episodes = [json.loads(path.read_text()) for path in paths]
    items = []
    for episode in episodes:
        traces = episode["traces"]
        if max_decisions and len(traces) > max_decisions:
            indices = np.linspace(0, len(traces) - 1, max_decisions).astype(int)
            traces = [traces[index] for index in indices]
        for trace in traces:
            if trace["search"].get("support_mode") != "all_open":
                raise ValueError("joint update requires all-open S1 episodes")
            if len(trace["sampled"]) != trace["M"]:
                raise ValueError("trace is not a complete all-open support")
            if require_value_target:
                target = trace.get("training_targets", {})
                if target.get("name") != "future_alive_auc_return":
                    raise ValueError(
                        "current-generation data requires future_alive_auc_return targets"
                    )
            items.append((episode, trace))
    if len({int(episode["seed"]) for episode, _ in items}) < 3:
        raise ValueError("joint update requires at least three seeds")
    return items, [
        {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in paths
    ]


def split(items):
    seeds = sorted({int(episode["seed"]) for episode, _ in items})
    assignment = {seed: "train" for seed in seeds}
    assignment[seeds[-2]] = "validation"
    assignment[seeds[-1]] = "test"
    output = {key: [] for key in ("train", "validation", "test")}
    for item in items:
        output[assignment[int(item[0]["seed"])]].append(item)
    return output


def prepare(item):
    episode, trace = item
    state = state_from_trace(episode, trace)
    xy = np.asarray([edge["xy"] for edge in trace["sampled"]], dtype=np.float64)
    state_features = M.build_features(state, None)
    candidate_features = M.build_candidate_features(state, xy)
    visits = torch.tensor(trace["pi_search"], dtype=torch.float32)
    visits = visits / visits.sum().clamp_min(1e-12)
    target = trace.get("training_targets", {})
    value = None
    if target.get("name") == "future_alive_auc_return":
        value = torch.tensor(float(target["value"]), dtype=torch.float32)
    return state_features, candidate_features, visits, value


def losses(model, item):
    state_features, candidate_features, policy_target, value_target = prepare(item)
    output = model(state_features, candidate_features)
    policy = -(policy_target * torch.log_softmax(output["policy_logits"], 0)).sum()
    value = None if value_target is None else torch.square(output["value"] - value_target)
    return policy, value, output, policy_target, value_target


def evaluate(model, items):
    model.eval()
    rows = []
    with torch.no_grad():
        for item in items:
            policy, value, output, target, value_target = losses(model, item)
            if value is None:
                raise ValueError("evaluation requires a future Alive-AUC value target")
            rows.append({
                "policy_cross_entropy": float(policy),
                "policy_top1_agreement": float(
                    output["policy_logits"].argmax() == target.argmax()
                ),
                "value_mae": float((output["value"] - value_target).abs()),
                "value_mse": float(value),
            })
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--replay-data", type=Path, action="append", default=[],
                        help="prior self-play directories; policy replay only when legacy targets lack future AUC")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--replay-policy-weight", type=float, default=0.25)
    parser.add_argument("--max-decisions", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output path must be new")
    if (args.epochs < 1 or args.lr <= 0 or args.value_weight <= 0
            or args.replay_policy_weight < 0):
        parser.error("invalid training hyperparameters")
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    items, input_files = load_items(
        args.data, args.max_decisions, require_value_target=True
    )
    replay_items, replay_files = [], []
    for directory in args.replay_data:
        loaded, identities = load_items(
            directory, args.max_decisions, require_value_target=False
        )
        replay_items.extend(loaded)
        replay_files.append({"directory": str(directory), "files": identities})
    partitions = split(items)
    # Replay never enters validation/test: those remain seed-isolated current
    # generation data. Legacy records still preserve their MCTS policy target,
    # but cannot supply the new future-AUC value target.
    train_items = [(item, 1.0) for item in partitions["train"]]
    train_items.extend((item, args.replay_policy_weight) for item in replay_items)
    model = load_model(args.checkpoint)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(train_items); random.shuffle(order)
        totals = np.zeros(2, dtype=np.float64)
        policy_count = value_count = 0
        for item, policy_weight in order:
            policy_loss, value_loss, *_ = losses(model, item)
            total = policy_weight * policy_loss
            if value_loss is not None:
                total = total + args.value_weight * value_loss
            optimizer.zero_grad(); total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            totals[0] += float(policy_loss.detach()); policy_count += 1
            if value_loss is not None:
                totals[1] += float(value_loss.detach()); value_count += 1
        row = {
            "epoch": epoch,
            "train_policy_cross_entropy": totals[0] / policy_count,
            "train_value_mse": totals[1] / value_count,
            **{f"validation_{key}": value for key, value in evaluate(
                model, partitions["validation"]
            ).items()},
        }
        history.append(row); print(json.dumps(row), flush=True)
    metadata = {
        "schema": "lpbts_unified_policy_value_joint_checkpoint_v1",
        "parent_checkpoint_sha256": sha256(args.checkpoint),
        "input_files": input_files,
        "replay_files": replay_files,
        "items": {**{key: len(value) for key, value in partitions.items()},
                  "replay_train": len(replay_items)},
        "training": {
            "epochs": args.epochs, "lr": args.lr,
            "value_weight": args.value_weight,
            "replay_policy_weight": args.replay_policy_weight,
            "seed": args.seed,
            "max_decisions": args.max_decisions,
        },
        "test": evaluate(model, partitions["test"]),
    }
    checkpoint = args.out / "unified_policy_value_joint.pt"
    torch.save({"state_dict": model.state_dict(), "meta": metadata}, checkpoint)
    report = {
        "metadata": metadata, "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoint_sha256": sha256(checkpoint),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checkpoint": str(checkpoint), **report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
