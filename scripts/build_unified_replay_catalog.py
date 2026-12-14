#!/usr/bin/env python3
"""Create an immutable, hash-verified catalog of unified self-play episodes.

The catalog contains paths and identities only; it never copies, alters, or
deletes episode artifacts.  Pass its listed directories to
``train_unified_joint_update.py --replay-data`` in later generations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("catalog output must be new")
    records = []
    seen = set()
    for directory in args.episode_dir:
        directory = directory.resolve()
        for path in sorted(directory.glob("selfplay_s*.json")):
            digest = sha256(path)
            if digest in seen:
                continue
            payload = json.loads(path.read_text())
            traces = payload.get("traces", [])
            if not traces:
                raise ValueError(f"{path}: no traces")
            all_open = all(
                trace.get("search", {}).get("support_mode") == "all_open"
                and len(trace.get("sampled", [])) == trace.get("M")
                for trace in traces
            )
            if not all_open:
                raise ValueError(f"{path}: not an all-open unified replay episode")
            target_count = sum(
                trace.get("training_targets", {}).get("name") == "future_alive_auc_return"
                for trace in traces
            )
            records.append({
                "path": str(path), "bytes": path.stat().st_size, "sha256": digest,
                "seed": int(payload["seed"]), "schema": payload.get("schema", "legacy"),
                "decisions": int(payload.get("decisions", len(traces))),
                "future_alive_auc_target_count": target_count,
                "legacy_policy_only": target_count != len(traces),
            })
            seen.add(digest)
    if not records:
        parser.error("no selfplay_s*.json episodes found")
    catalog = {
        "schema": "lpbts_unified_replay_catalog_v1",
        "episode_count": len(records),
        "future_target_episode_count": sum(
            not record["legacy_policy_only"] for record in records
        ),
        "legacy_policy_only_episode_count": sum(
            record["legacy_policy_only"] for record in records
        ),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: catalog[key] for key in catalog if key != "records"}))


if __name__ == "__main__":
    main()
