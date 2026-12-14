"""Deterministic coverage selectors for the opt-in LP-BTS S1/S2/S3 study.

This module changes only the candidate universe returned to the frozen LP-BTS
planner.  Policy, critic, K=32 node-local sampling, sampling correction, PUCT,
edge accounting, transition physics and root commitment remain unchanged.
"""
from __future__ import annotations

from collections import defaultdict
import math
import time
from typing import Any, Iterable, Sequence

import numpy as np


SELECTOR_NAMES = ("S1", "S2", "S3")
DEFAULT_SELECTOR_CAP = 32
DEFAULT_TTD_FLOOR_SECONDS = 60.0
DEFAULT_SATURATION_ETA = 0.15


def _finite(value: float, fallback: float = float("inf")) -> float:
    value = float(value)
    return value if math.isfinite(value) else fallback


def _sensor_urgency_weights(state: Any, ttd_floor_seconds: float) -> dict[int, float]:
    """Inverse-TTD weights, normalized to mean one over live sensors."""
    ids = np.asarray(state.sensor_ids)
    alive = np.asarray(state.sensor_alive, dtype=bool)
    energy = np.asarray(state.sensor_energies, dtype=np.float64)
    rates = np.asarray((state.metadata or {}).get("sensor_consumption_rates", ()), dtype=float)
    if rates.shape != energy.shape:
        scalar = float(getattr(state, "sensor_consumption_rate", 0.0) or 0.0)
        rates = np.full_like(energy, scalar)
    raw: dict[int, float] = {}
    for i in np.flatnonzero(alive):
        ttd = energy[i] / rates[i] if rates[i] > 0 else float("inf")
        raw[int(ids[i])] = 1.0 / max(float(ttd_floor_seconds), _finite(ttd))
    total = sum(raw.values())
    if total <= 0:
        return {sensor_id: 1.0 for sensor_id in raw}
    scale = len(raw) / total
    return {sensor_id: value * scale for sensor_id, value in raw.items()}


def _representative_key(candidate: Any, ttd_by_id: dict[int, float]) -> tuple[Any, ...]:
    alive_on_arrival = sum(
        ttd_by_id.get(int(sensor_id), float("inf")) > float(candidate.travel_time)
        for sensor_id in candidate.member_sensor_ids
    )
    return (
        -alive_on_arrival,
        _finite(candidate.travel_time) + _finite(candidate.estimated_charging_duration),
        -_finite(candidate.min_recipient_rate, fallback=0.0),
        _finite(candidate.travel_distance),
        candidate.canonical_action_id,
    )


def collapse_equal_coverage(state: Any, candidates: Sequence[Any]) -> tuple[list[Any], dict[str, Any]]:
    """Keep one deterministic representative per exact live-recipient set."""
    ids = np.asarray(state.sensor_ids)
    alive = np.asarray(state.sensor_alive, dtype=bool)
    energy = np.asarray(state.sensor_energies, dtype=np.float64)
    rates = np.asarray((state.metadata or {}).get("sensor_consumption_rates", ()), dtype=float)
    if rates.shape != energy.shape:
        scalar = float(getattr(state, "sensor_consumption_rate", 0.0) or 0.0)
        rates = np.full_like(energy, scalar)
    ttd_by_id = {
        int(ids[i]): (float(energy[i] / rates[i]) if rates[i] > 0 else float("inf"))
        for i in np.flatnonzero(alive)
    }
    groups: dict[tuple[int, ...], list[Any]] = defaultdict(list)
    for candidate in candidates:
        signature = tuple(sorted(int(x) for x in candidate.member_sensor_ids))
        if not signature:
            raise ValueError("coverage selector received a zero-recipient candidate")
        groups[signature].append(candidate)
    kept = [min(groups[signature], key=lambda c: _representative_key(c, ttd_by_id))
            for signature in sorted(groups)]
    kept.sort(key=lambda c: c.canonical_action_id)
    return kept, {
        "input_candidates": len(candidates),
        "unique_coverage_signatures": len(groups),
        "duplicate_signature_candidates_removed": len(candidates) - len(kept),
        "largest_signature_group": max((len(group) for group in groups.values()), default=0),
        "representative_rule": (
            "arrival_survivors_desc,travel_plus_dwell_asc,min_rate_desc,"
            "travel_asc,canonical_id_asc"
        ),
    }


def _coverage_summary(selected: Sequence[Any], weights: dict[int, float]) -> dict[str, Any]:
    membership = {sensor_id: 0 for sensor_id in weights}
    for candidate in selected:
        for sensor_id in candidate.member_sensor_ids:
            if int(sensor_id) in membership:
                membership[int(sensor_id)] += 1
    covered = [sensor_id for sensor_id, count in membership.items() if count > 0]
    total_weight = sum(weights.values())
    covered_weight = sum(weights[sensor_id] for sensor_id in covered)
    counts = list(membership.values())
    return {
        "live_sensor_count": len(weights),
        "covered_sensor_count": len(covered),
        "coverage_fraction": len(covered) / max(1, len(weights)),
        "weighted_coverage_fraction": covered_weight / max(total_weight, 1e-300),
        "mean_membership": float(np.mean(counts)) if counts else 0.0,
        "max_membership": max(counts, default=0),
        "uncovered_sensor_ids": sorted(set(weights) - set(covered)),
    }


def select_s1(candidates: Sequence[Any], weights: dict[int, float]) -> list[Any]:
    """Greedy discrete fixed-radius disk/set cover over every live sensor."""
    uncovered = set(weights)
    members = [frozenset(int(x) for x in candidate.member_sensor_ids) for candidate in candidates]
    remaining = list(range(len(candidates)))
    selected: list[Any] = []
    while uncovered:
        useful = [index for index in remaining if uncovered.intersection(members[index])]
        if not useful:
            raise ValueError(f"S1 cannot cover live sensors {sorted(uncovered)}")
        best = min(useful, key=lambda index: (
            -len(uncovered.intersection(members[index])),
            -sum(weights.get(sensor_id, 0.0) for sensor_id in members[index]
                 if sensor_id in uncovered),
            candidates[index].canonical_action_id,
        ))
        selected.append(candidates[best])
        uncovered.difference_update(members[best])
        remaining.remove(best)
    return selected


def select_s2(candidates: Sequence[Any], weights: dict[int, float], cap: int) -> list[Any]:
    """Greedy urgency-weighted maximum coverage under a cardinality cap."""
    covered: set[int] = set()
    members = [frozenset(int(x) for x in candidate.member_sensor_ids) for candidate in candidates]
    remaining = list(range(len(candidates)))
    selected: list[Any] = []
    while remaining and len(selected) < cap:
        best = min(remaining, key=lambda index: (
            -sum(weights.get(sensor_id, 0.0) for sensor_id in members[index]
                 if sensor_id not in covered),
            -sum(sensor_id not in covered for sensor_id in members[index]),
            candidates[index].canonical_action_id,
        ))
        gain = sum(weights.get(sensor_id, 0.0) for sensor_id in members[best]
                   if sensor_id not in covered)
        if gain <= 0:
            break
        selected.append(candidates[best])
        covered.update(members[best])
        remaining.remove(best)
    return selected


def select_s3(candidates: Sequence[Any], weights: dict[int, float], cap: int,
              eta: float) -> list[Any]:
    """Greedy saturated-coverage monotone submodular subset selection."""
    if not 0.0 < eta < 1.0:
        raise ValueError("S3 saturation eta must be strictly between zero and one")
    memberships = {sensor_id: 0 for sensor_id in weights}
    members = [frozenset(int(x) for x in candidate.member_sensor_ids) for candidate in candidates]
    remaining = list(range(len(candidates)))
    selected: list[Any] = []
    while remaining and len(selected) < cap:
        best = min(remaining, key=lambda index: (
            -sum(weights.get(sensor_id, 0.0) * (eta ** memberships.get(sensor_id, 0))
                 for sensor_id in members[index]),
            -sum(memberships.get(sensor_id, 0) == 0 for sensor_id in members[index]),
            candidates[index].canonical_action_id,
        ))
        selected.append(candidates[best])
        for sensor_id in members[best]:
            if sensor_id in memberships:
                memberships[sensor_id] += 1
        remaining.remove(best)
    return selected


def select_candidates(state: Any, candidates: Sequence[Any], method: str, *,
                      cap: int = DEFAULT_SELECTOR_CAP,
                      ttd_floor_seconds: float = DEFAULT_TTD_FLOOR_SECONDS,
                      saturation_eta: float = DEFAULT_SATURATION_ETA) -> tuple[list[Any], dict[str, Any]]:
    if method not in SELECTOR_NAMES:
        raise ValueError(f"unknown coverage selector {method!r}")
    if cap < 1:
        raise ValueError("selector cap must be positive")
    started = time.perf_counter()
    collapsed, collapse_report = collapse_equal_coverage(state, candidates)
    collapse_seconds = time.perf_counter() - started
    weights = _sensor_urgency_weights(state, ttd_floor_seconds)
    selection_started = time.perf_counter()
    if method == "S1":
        selected = select_s1(collapsed, weights)
    elif method == "S2":
        selected = select_s2(collapsed, weights, cap)
    else:
        selected = select_s3(collapsed, weights, cap, saturation_eta)
    selection_seconds = time.perf_counter() - selection_started
    selected = sorted(selected, key=lambda candidate: candidate.canonical_action_id)
    report = {
        "schema": "lpbts_coverage_selector_report_v1",
        "method": method,
        "selector_cap": None if method == "S1" else int(cap),
        "ttd_floor_seconds": float(ttd_floor_seconds),
        "saturation_eta": float(saturation_eta) if method == "S3" else None,
        **collapse_report,
        "retained_candidates": len(selected),
        "compression_ratio_from_full": len(selected) / max(1, len(candidates)),
        "collapse_seconds": collapse_seconds,
        "selection_seconds": selection_seconds,
        **_coverage_summary(selected, weights),
    }
    return selected, report


class CoverageSelectorGenerator:
    """Apply S1/S2/S3 to every full universe requested by frozen LP-BTS."""

    def __init__(self, original: Any, method: str, *, cap: int = DEFAULT_SELECTOR_CAP,
                 ttd_floor_seconds: float = DEFAULT_TTD_FLOOR_SECONDS,
                 saturation_eta: float = DEFAULT_SATURATION_ETA):
        if method not in SELECTOR_NAMES:
            raise ValueError(f"unknown coverage selector {method!r}")
        self.original = original
        self.method = method
        self.cap = int(cap)
        self.ttd_floor_seconds = float(ttd_floor_seconds)
        self.saturation_eta = float(saturation_eta)
        self.decision_reports: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def begin_decision(self) -> None:
        self.decision_reports = []

    def generate(self, state: Any) -> list[Any]:
        started = time.perf_counter()
        full = self.original.generate(state)
        full_generation_seconds = time.perf_counter() - started
        selected, report = select_candidates(
            state,
            full,
            self.method,
            cap=self.cap,
            ttd_floor_seconds=self.ttd_floor_seconds,
            saturation_eta=self.saturation_eta,
        )
        report["full_generation_seconds"] = full_generation_seconds
        report["total_generation_and_selection_seconds"] = (
            full_generation_seconds + report["collapse_seconds"] + report["selection_seconds"]
        )
        self.decision_reports.append(report)
        return selected

    def decision_summary(self) -> dict[str, Any]:
        if not self.decision_reports:
            return {"method": self.method, "generate_calls": 0, "root": None}
        return {
            "method": self.method,
            "generate_calls": len(self.decision_reports),
            "root": self.decision_reports[0],
            "all_nodes": {
                "full_candidates_total": sum(r["input_candidates"] for r in self.decision_reports),
                "retained_candidates_total": sum(r["retained_candidates"] for r in self.decision_reports),
                "full_generation_seconds": sum(r["full_generation_seconds"] for r in self.decision_reports),
                "collapse_seconds": sum(r["collapse_seconds"] for r in self.decision_reports),
                "selection_seconds": sum(r["selection_seconds"] for r in self.decision_reports),
            },
        }


__all__ = [
    "CoverageSelectorGenerator",
    "DEFAULT_SATURATION_ETA",
    "DEFAULT_SELECTOR_CAP",
    "DEFAULT_TTD_FLOOR_SECONDS",
    "SELECTOR_NAMES",
    "collapse_equal_coverage",
    "select_candidates",
    "select_s1",
    "select_s2",
    "select_s3",
]
