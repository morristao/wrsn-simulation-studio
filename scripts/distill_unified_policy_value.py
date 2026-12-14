#!/usr/bin/env python3
"""Distill frozen LP-BTS policy/value teachers into one shared-trunk model.

Input episodes use the standard ``run_training_episode`` schema: static sensor
arrays plus per-decision traces.  Candidate targets are rebuilt on the S1
full-coverage support.  This script creates a new checkpoint only; it never
mutates either teacher checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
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

from nn.region_charging_candidates import RegionCandidateGenerator  # noqa: E402
from lpbts import episodes as E, model as M  # noqa: E402
from lpbts.coverage_selectors import select_candidates  # noqa: E402
from lpbts.training import state_from_trace  # noqa: E402
from lpbts.unified_model import (  # noqa: E402
    UnifiedPolicyValueNetwork,
    teacher_distillation_losses,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_items(data: Path, pattern: str, max_decisions: int) -> tuple[list[dict], list[dict]]:
    paths = sorted(data.glob(pattern))
    episodes = [json.loads(path.read_text()) for path in paths]
    items = []
    required = {
        "seed", "terminal_survival", "sensor_positions", "sensor_max_energies",
        "sensor_consumption_rates", "charging_range", "traces",
    }
    for episode in episodes:
        missing = sorted(required - set(episode))
        if missing:
            raise ValueError(f"episode seed={episode.get('seed')} missing {missing}")
        traces = episode["traces"]
        if max_decisions and len(traces) > max_decisions:
            indices = np.linspace(0, len(traces) - 1, max_decisions).astype(int)
            traces = [traces[index] for index in indices]
        items.extend({"episode": episode, "trace": trace} for trace in traces)
    identities = [
        {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in paths
    ]
    return items, identities


def split_by_seed(items: list[dict]) -> dict[str, list[dict]]:
    seeds = sorted({int(item["episode"]["seed"]) for item in items})
    if len(seeds) < 3:
        raise ValueError("distillation requires at least three episode seeds")
    validation_count = max(1, int(round(0.15 * len(seeds))))
    test_count = max(1, int(round(0.15 * len(seeds))))
    while validation_count + test_count >= len(seeds):
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            break
    train_end = len(seeds) - validation_count - test_count
    validation_end = len(seeds) - test_count
    assignment = {
        seed: "train" if index < train_end else "validation" if index < validation_end else "test"
        for index, seed in enumerate(seeds)
    }
    split = {"train": [], "validation": [], "test": []}
    for item in items:
        split[assignment[int(item["episode"]["seed"])]].append(item)
    if any(not values for values in split.values()):
        raise ValueError("seed split produced an empty partition")
    return split


def prepare(item: dict, policy, critic, device):
    state = state_from_trace(item["episode"], item["trace"])
    generator = RegionCandidateGenerator(
        charging_range=float(state.charging_range), hard_cap=10 ** 9, full_candidate_mode=True
    )
    full = generator.generate(state)
    candidates, report = select_candidates(state, full, "S1")
    xy = np.asarray([candidate.position for candidate in candidates], dtype=np.float64)
    state_features = M.build_features(state, None, device=device)
    candidate_features = M.build_candidate_features(state, xy, device=device)
    with torch.no_grad():
        teacher_policy = policy.logits(M.build_features(state, xy, device=device))
        teacher_value = critic(state_features)
    outcome = torch.tensor(
        float(item["episode"]["terminal_survival"]), dtype=torch.float32, device=device
    )
    return state_features, candidate_features, teacher_policy, teacher_value, outcome, report


def evaluate(model, items, policy, critic, device, outcome_weight, temperature):
    model.eval()
    rows = []
    with torch.no_grad():
        for item in items:
            sf, cf, teacher_policy, teacher_value, outcome, report = prepare(
                item, policy, critic, device
            )
            output = model(sf, cf)
            value_target = (1.0 - outcome_weight) * teacher_value + outcome_weight * outcome
            losses = teacher_distillation_losses(
                output["policy_logits"], output["value"], teacher_policy, value_target,
                temperature=temperature,
            )
            teacher_distribution = torch.softmax(teacher_policy, 0)
            student_order = torch.argsort(output["policy_logits"], descending=True)
            top = student_order[:min(10, len(student_order))]
            rows.append({
                "policy_kl": float(losses["policy_kl"]),
                "value_abs_teacher": float((output["value"] - teacher_value).abs()),
                "value_abs_outcome": float((output["value"] - outcome).abs()),
                "top1_agreement": float(
                    torch.argmax(output["policy_logits"]) == torch.argmax(teacher_policy)
                ),
                "teacher_mass_in_student_top10": float(teacher_distribution[top].sum()),
                "s1_candidates": report["retained_candidates"],
            })
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pattern", default="*.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-decisions", type=int, default=60)
    parser.add_argument("--policy-weight", type=float, default=1.0)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--outcome-weight", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.max_decisions < 1:
        parser.error("epochs, lr, and max-decisions must be positive")
    if args.policy_weight <= 0 or args.value_weight <= 0:
        parser.error("policy and value weights must be positive")
    if not 0.0 <= args.outcome_weight <= 1.0 or args.temperature <= 0:
        parser.error("outcome weight must be in [0,1] and temperature positive")
    if args.out.exists():
        parser.error("output path must be new")
    args.out.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    items, input_files = load_items(args.data, args.pattern, args.max_decisions)
    split = split_by_seed(items)
    policy, critic = E.load_policy(), E.load_critic()
    model = UnifiedPolicyValueNetwork()
    model.initialize_policy_branch(policy)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(split["train"])
        random.shuffle(order)
        totals = {"policy_kl": 0.0, "value_mse": 0.0}
        for item in order:
            sf, cf, teacher_policy, teacher_value, outcome, _report = prepare(
                item, policy, critic, device
            )
            output = model(sf, cf)
            value_target = (
                (1.0 - args.outcome_weight) * teacher_value
                + args.outcome_weight * outcome
            )
            losses = teacher_distillation_losses(
                output["policy_logits"], output["value"], teacher_policy, value_target,
                temperature=args.temperature,
            )
            total = (
                args.policy_weight * losses["policy_kl"]
                + args.value_weight * losses["value_mse"]
            )
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            for key in totals:
                totals[key] += float(losses[key].detach())
        row = {
            "epoch": epoch,
            **{f"train_{key}": value / len(order) for key, value in totals.items()},
            **{f"validation_{key}": value for key, value in evaluate(
                model, split["validation"], policy, critic, device,
                args.outcome_weight, args.temperature,
            ).items()},
        }
        history.append(row)
        print(json.dumps(row), flush=True)

    test = evaluate(
        model, split["test"], policy, critic, device,
        args.outcome_weight, args.temperature,
    )
    metadata = {
        "schema": "lpbts_unified_policy_value_checkpoint_v1",
        "initialization": "policy_branch_exact_copy_then_joint_functional_distillation",
        "source_commit": os.environ.get("SOURCE_HEAD") or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_files": {
            "lpbts/model.py": sha256(ROOT / "lpbts" / "model.py"),
            "lpbts/unified_model.py": sha256(ROOT / "lpbts" / "unified_model.py"),
            "lpbts/coverage_selectors.py": sha256(ROOT / "lpbts" / "coverage_selectors.py"),
            "scripts/distill_unified_policy_value.py": sha256(Path(__file__).resolve()),
        },
        "policy_teacher_sha256": E.sha256_of(E.DEFAULT_POLICY),
        "value_teacher_sha256": E.sha256_of(E.DEFAULT_CRITIC),
        "input_files": input_files,
        "items": {key: len(value) for key, value in split.items()},
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training": {
            "epochs": args.epochs,
            "lr": args.lr,
            "policy_weight": args.policy_weight,
            "value_weight": args.value_weight,
            "outcome_weight": args.outcome_weight,
            "temperature": args.temperature,
            "seed": args.seed,
        },
        "test": test,
    }
    checkpoint = args.out / "unified_policy_value.pt"
    torch.save({"state_dict": model.state_dict(), "meta": metadata}, checkpoint)
    report = {
        "metadata": metadata,
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoint_sha256": sha256(checkpoint),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checkpoint": str(checkpoint), **report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
