"""Deterministic, geometry-constrained stop-point candidate generator.

A candidate is a stop point ``p`` the charger can fly to. Its recipients are
whatever the physics says when the action is taken:

    S(p) = { alive sensor i | distance(sensor_i.position, p) <= charging_range }

The recipient list stored on a candidate is identity/diagnostic material only;
the search environment recomputes it from the live state.

Generators (all deterministic, all geometry-constrained)
--------------------------------------------------------
1. single-sensor points - every alive sensor's own position, so every sensor
   can always be served alone;
2. pair midpoints - spatial-kNN neighbours at distance <= 2R;
3. equal-radius circle intersections - the two points at distance R from both
   sensors of a kNN pair at distance <= 2R (one point for a tangent pair);
4. local triple coverage centres - the minimum-enclosing-circle centre of a
   local neighbour triple whose enclosing radius <= R.

Candidates may overlap. Physically identical stop points (equal after
canonical coordinate quantisation) are merged. With
``full_candidate_mode=True`` (LP-BTS) the complete deduplicated universe is
returned in canonical order, with no ranking and no cap; the bootstrap teacher
instead keeps a 32-candidate subset ranked by a handcrafted urgency rule.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CANDIDATE_SCHEMA_NAME = "region_charging_candidates_v1"
CANDIDATE_SCHEMA_VERSION = 1

# Geometry / dedup constants, frozen in the R0 contract.
COORD_EPSILON = 1e-6          # coordinates merged within this distance
COORD_QUANTUM = 1e-6          # canonicalization quantum for the stable id
TANGENT_TOLERANCE = 1e-9      # |d - 2R| below this counts as tangent
SPATIAL_K = 8                 # neighbour degree used for pair/triple generation
HARD_CANDIDATE_CAP = 64

CRITICAL_ENERGY_RATIO = 0.25
LOW_ENERGY_RATIO = 0.50

# Lower number = higher priority when everything else ties.
KIND_PRIORITY = {"atomic": 0, "triple_center": 1, "intersection": 2, "midpoint": 3}

# The compression funnel produced by `_canonical_dedup`. Named explicitly so
# `_apply_cap` can carry it forward instead of replacing the report wholesale.
_DEDUP_REPORT_KEYS = frozenset({
    "raw_proposal_count", "unique_proposal_path_count",
    "unique_canonical_stop_point_count", "unique_coverage_set_count",
    "proposal_path_duplicate_rate", "canonical_stop_point_duplicate_rate",
    "coverage_set_duplicate_rate", "mean_events_per_proposal_path",
    "mean_proposal_paths_per_stop_point", "mean_proposals_per_stop_point",
    "mean_stop_points_per_coverage_set",
})


def _kind_counts(ranked, retained) -> Dict[str, Any]:
    """Per-generator-family proposal and retention counts, reporting only.

    Raw counts come from `contributing_candidate_kinds`, which records every
    proposal that collapsed into a canonical stop point, so they sum to
    `raw_proposal_count` rather than to the deduplicated total.
    """
    raw: Dict[str, int] = {}
    for c in ranked:
        kinds = getattr(c, "contributing_candidate_kinds", ()) or (c.kind,)
        for k in kinds:
            raw[k] = raw.get(k, 0) + 1
    kept: Dict[str, int] = {}
    for c in retained:
        kept[c.kind] = kept.get(c.kind, 0) + 1
    return {"raw_proposal_count_by_kind": raw, "retained_count_by_kind": kept}


class RegionCandidateError(ValueError):
    """Raised when a state cannot produce a usable charging-point candidate set."""


@dataclass(frozen=True)
class ChargingPointCandidate:
    candidate_id: str
    kind: str
    position: Tuple[float, float]
    member_sensor_ids: Tuple[int, ...]
    member_indices: Tuple[int, ...]
    recipient_count: int
    recipient_distances: Tuple[float, ...]
    travel_distance: float
    travel_time: float
    estimated_charging_duration: float
    target_charging_rate: float
    min_recipient_rate: float
    mean_recipient_rate: float
    min_recipient_ttd: float
    mean_recipient_ttd: float
    total_energy_deficit: float
    mean_energy_deficit: float
    max_energy_deficit: float
    critical_recipient_count: int
    low_energy_recipient_count: int
    source_indices: Tuple[int, ...] = field(default=())
    is_critical_singleton: bool = False
    recipient_bitset: int = 0
    canonical_stop_point_key: str = ""
    canonical_action_id: str = ""
    contributing_candidate_kinds: Tuple[str, ...] = field(default=())
    contributing_proposal_ids: Tuple[str, ...] = field(default=())
    contributing_support_ids: Tuple[Tuple[int, ...], ...] = field(default=())
    raw_proposal_count: int = 1



_STOP_POINT_PHYSICS_SHA = "54ead85f7312694ee650ec556c9f29e901056dd486428787f33c0d05e93dad91"


def _canonical_stop_point_key(position: Sequence[float]) -> str:
    x, y = (float(v) for v in position)
    if not math.isfinite(x) or not math.isfinite(y):
        raise RegionCandidateError("non-finite stop point")
    return f"sp1:{int(round(x / COORD_QUANTUM))}:{int(round(y / COORD_QUANTUM))}"


def _canonical_dedup(candidates: Sequence[ChargingPointCandidate]) -> tuple[List[ChargingPointCandidate], Dict[str, Any]]:
    """Collapse physical stop points before cap; coverage equality stays diagnostic."""
    groups: Dict[str, List[ChargingPointCandidate]] = {}
    for c in candidates:
        groups.setdefault(_canonical_stop_point_key(c.position), []).append(c)
    kept=[]
    for key in sorted(groups):
        group=groups[key]
        rep=min(group, key=lambda c:(float(c.position[0]),float(c.position[1]),c.candidate_id))
        kinds=tuple(sorted({c.kind for c in group})); ids=tuple(sorted(c.candidate_id for c in group)); supports=tuple(sorted({tuple(c.member_sensor_ids) for c in group}))
        kept.append(replace(rep, canonical_stop_point_key=key, canonical_action_id=f"stop_point_action_v1|{key}|{_STOP_POINT_PHYSICS_SHA}", contributing_candidate_kinds=kinds, contributing_proposal_ids=ids, contributing_support_ids=supports, raw_proposal_count=len(group)))
    coverage={tuple(c.member_sensor_ids) for c in kept}; raw=len(candidates); unique=len(kept)
    # A proposal path is diagnostic provenance, never a causal action key.
    paths={(c.kind, tuple(c.source_indices), tuple(c.member_sensor_ids)) for c in candidates}
    path_count=len(paths)
    return kept, {"raw_proposal_count":raw,"unique_proposal_path_count":path_count,"unique_canonical_stop_point_count":unique,"unique_coverage_set_count":len(coverage),"proposal_path_duplicate_rate":(raw-path_count)/raw if raw else 0.0,"canonical_stop_point_duplicate_rate":(path_count-unique)/path_count if path_count else 0.0,"coverage_set_duplicate_rate":(unique-len(coverage))/unique if unique else 0.0,"mean_events_per_proposal_path":raw/path_count if path_count else 0.0,"mean_proposal_paths_per_stop_point":path_count/unique if unique else 0.0,"mean_proposals_per_stop_point":raw/unique if unique else 0.0,"mean_stop_points_per_coverage_set":unique/len(coverage) if coverage else 0.0}


@dataclass
class _StaticGeometryPool:
    """Energy/alive-independent geometry pool for one fixed sensor layout."""

    key: str
    coordinate_options: Tuple[Tuple[Tuple[float, float], Tuple[Tuple[str, Tuple[int, ...]], ...]], ...]
    coordinate_array: np.ndarray
    distance_matrix: np.ndarray
    recipient_mask: np.ndarray
    recipient_bitsets: Tuple[int, ...]
    recipient_counts: np.ndarray
    valid_rows_all_alive: Tuple[int, ...]
    all_alive_signature_groups: Tuple[Tuple[int, Tuple[int, ...]], ...]
    raw_point_count: int
    coordinate_count: int
    build_time_ms: float


# ── geometry helpers ────────────────────────────────────────────────────────
def _canonical_xy(x: float, y: float) -> Tuple[float, float]:
    """Quantize to the coordinate grid so the same point always gets the same id."""
    return (round(round(x / COORD_QUANTUM) * COORD_QUANTUM, 9),
            round(round(y / COORD_QUANTUM) * COORD_QUANTUM, 9))


def _candidate_id(kind: str, xy: Tuple[float, float]) -> str:
    return f"cp:{kind}:{xy[0]:.6f}:{xy[1]:.6f}"


def equal_radius_intersections(p: Sequence[float], q: Sequence[float],
                               radius: float) -> List[Tuple[float, float]]:
    """Points at exactly `radius` from both p and q.

    Returns two points when the circles properly overlap, one when they are
    tangent (|pq| == 2R within TANGENT_TOLERANCE), and none when they are too
    far apart or coincident.
    """
    px, py = float(p[0]), float(p[1])
    qx, qy = float(q[0]), float(q[1])
    dx, dy = qx - px, qy - py
    d = math.hypot(dx, dy)
    if d <= TANGENT_TOLERANCE:            # coincident centers: infinitely many
        return []
    if d > 2.0 * radius + TANGENT_TOLERANCE:
        return []
    mx, my = (px + qx) / 2.0, (py + qy) / 2.0
    if abs(d - 2.0 * radius) <= TANGENT_TOLERANCE:
        return [(mx, my)]                 # tangent -> the midpoint only
    h_sq = radius * radius - (d / 2.0) ** 2
    h = math.sqrt(max(h_sq, 0.0))
    ux, uy = -dy / d, dx / d              # unit normal
    return [(mx + h * ux, my + h * uy), (mx - h * ux, my - h * uy)]


def minimum_enclosing_circle(points: Sequence[Sequence[float]]) -> Tuple[Tuple[float, float], float]:
    """Exact minimum enclosing circle for 2 or 3 points.

    Two points: the diametral circle. Three: the diametral circle of the longest
    pair when it already covers the third, else the circumcircle.
    """
    pts = [(float(a), float(b)) for a, b in points]
    if len(pts) == 1:
        return pts[0], 0.0
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        c = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return c, math.hypot(x2 - x1, y2 - y1) / 2.0
    best = None
    for i in range(3):
        a, b = pts[i], pts[(i + 1) % 3]
        other = pts[(i + 2) % 3]
        c = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        r = math.hypot(b[0] - a[0], b[1] - a[1]) / 2.0
        if math.hypot(other[0] - c[0], other[1] - c[1]) <= r + 1e-12:
            if best is None or r < best[1]:
                best = (c, r)
    if best is not None:
        return best
    (ax, ay), (bx, by), (cx, cy) = pts
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:                     # collinear: diametral circle of the extremes
        far = max(((i, j) for i in range(3) for j in range(i + 1, 3)),
                  key=lambda ij: math.hypot(pts[ij[1]][0] - pts[ij[0]][0],
                                            pts[ij[1]][1] - pts[ij[0]][1]))
        return minimum_enclosing_circle([pts[far[0]], pts[far[1]]])
    ux = ((ax ** 2 + ay ** 2) * (by - cy) + (bx ** 2 + by ** 2) * (cy - ay)
          + (cx ** 2 + cy ** 2) * (ay - by)) / d
    uy = ((ax ** 2 + ay ** 2) * (cx - bx) + (bx ** 2 + by ** 2) * (ax - cx)
          + (cx ** 2 + cy ** 2) * (bx - ax)) / d
    return (ux, uy), math.hypot(ax - ux, ay - uy)


# ── state helpers ───────────────────────────────────────────────────────────
def _consumption_rates(state: Any, n: int) -> np.ndarray:
    rates = (state.metadata or {}).get("sensor_consumption_rates", ())
    if len(rates) == n:
        return np.asarray(rates, dtype=np.float64)
    scalar = getattr(state, "sensor_consumption_rate", None)
    try:
        scalar = float(scalar)
    except (TypeError, ValueError):
        scalar = 0.0
    return np.full(n, scalar, dtype=np.float64)


def _rate_factor(state: Any, distance: float) -> float:
    """lambda / (d + beta)^2, exactly as SearchEnv._charging_rate_factor does."""
    md = state.metadata or {}
    lam = md.get("charging_lambda", None)
    beta = md.get("charging_beta", None)
    if lam is None:
        lam = 36.0
    if beta is None:
        beta = 30.0
    return float(lam) / ((float(distance) + float(beta)) ** 2)


def _indices_to_bitset(indices: Sequence[int]) -> int:
    bits = 0
    for i in indices:
        bits |= 1 << int(i)
    return bits


def _popcount(bits: int) -> int:
    return bin(int(bits)).count("1")


def _bitset_to_indices(bits: int) -> Tuple[int, ...]:
    out: List[int] = []
    value = int(bits)
    while value:
        low = value & -value
        out.append(low.bit_length() - 1)
        value ^= low
    return tuple(out)


def _knn_neighbours(positions: np.ndarray, alive_idx: List[int], k: int) -> Dict[int, List[int]]:
    """Deterministic kNN over ALIVE sensors, ordered by (distance, x, y, index)."""
    if not alive_idx:
        return {}
    alive_arr = np.asarray(alive_idx, dtype=np.int64)
    if len(alive_arr) == 1:
        return {int(alive_arr[0]): []}

    pts = positions[alive_arr]
    delta = pts[:, None, :] - pts[None, :, :]
    dmat = np.hypot(delta[:, :, 0], delta[:, :, 1])
    np.fill_diagonal(dmat, np.inf)

    xs = positions[alive_arr, 0]
    ys = positions[alive_arr, 1]
    out: Dict[int, List[int]] = {}
    for row, i in enumerate(alive_arr):
        order = np.lexsort((alive_arr, ys, xs, dmat[row]))
        order = order[np.isfinite(dmat[row, order])][:k]
        out[int(i)] = [int(alive_arr[o]) for o in order]
    return out


# ── generator ───────────────────────────────────────────────────────────────
class RegionCandidateGenerator:
    """Builds `region_charging_candidates_v1` candidates for a `PlanningState`."""

    def __init__(self, charging_range: float = 5.0, spatial_k: int = SPATIAL_K,
                 hard_cap: int = HARD_CANDIDATE_CAP,
                 full_candidate_mode: bool = False,
                 use_bitset_recipient_cache: bool = False,
                 allowed_kinds: Optional[Sequence[str]] = None):
        self.R = float(charging_range)
        self.k = int(spatial_k)
        self.cap = int(hard_cap)
        # LP-BTS mode (default OFF, which is the teacher's capped generator).
        # When ON: no same-recipient-set representative collapse, no
        # critical-singleton priority, no _rank_key ordering and no cap. Only true
        # canonical coordinate equivalence is deduplicated, and the surviving
        # order is by canonical stop-point key -- a physical identity, not a score.
        self.full_candidate_mode = bool(full_candidate_mode)
        # Optional restriction of the proposal families. None (the default,
        # used everywhere in this repository) means every generator.
        if allowed_kinds is not None:
            unknown = sorted(set(allowed_kinds) - set(KIND_PRIORITY))
            if unknown:
                raise ValueError(f"unknown candidate kinds: {unknown}")
            if "atomic" not in allowed_kinds:
                raise ValueError(
                    "'atomic' cannot be excluded: it is what guarantees the stop-point "
                    "action space is a superset of the atomic one and that a critical "
                    "sensor can always be served alone")
        self.allowed_kinds = None if allowed_kinds is None else frozenset(allowed_kinds)
        self.use_bitset_recipient_cache = bool(use_bitset_recipient_cache)
        self._static_geometry_cache: Dict[str, _StaticGeometryPool] = {}
        self._last_static_geometry_key: Optional[str] = None
        self.reset_cache_stats()

    def reset_cache_stats(self) -> None:
        self.static_geometry_cache_hits = 0
        self.static_geometry_cache_misses = 0
        self.static_geometry_builds = 0
        self.static_geometry_build_time_ms = 0.0
        self.state_dependent_evaluations = 0
        self.state_dependent_time_ms = 0.0
        self.static_bitset_builds = 0
        self.state_bitset_evaluations = 0
        self.duplicate_signature_collapses = 0
        self.greedy_coverage_iterations = 0
        self.generate_calls = 0
        self.generate_time_ms = 0.0
        self.last_static_geometry_report: Dict[str, Any] = {}



    def _static_geometry_key(self, positions: np.ndarray) -> str:
        arr = np.ascontiguousarray(np.asarray(positions, dtype=np.float64))
        h = hashlib.sha256()
        h.update(repr((
            CANDIDATE_SCHEMA_NAME,
            CANDIDATE_SCHEMA_VERSION,
            float(self.R),
            int(self.k),
            int(self.cap),
            float(COORD_EPSILON),
            float(COORD_QUANTUM),
            float(TANGENT_TOLERANCE),
            tuple(sorted(KIND_PRIORITY.items())),
            tuple(arr.shape),
        )).encode("utf-8"))
        h.update(arr.tobytes())
        return h.hexdigest()

    def _build_static_geometry_pool(self, positions: np.ndarray) -> _StaticGeometryPool:
        started = time.perf_counter()
        all_idx = list(range(len(positions)))
        grouped: Dict[Tuple[float, float], List[Tuple[str, Tuple[int, ...]]]] = {}
        raw_count = 0
        for kind, xy, src in self._raw_points(positions, all_idx):
            raw_count += 1
            cxy = _canonical_xy(*xy)
            grouped.setdefault(cxy, []).append((kind, tuple(src)))

        coordinate_options = []
        for xy in sorted(grouped):
            options = tuple(sorted(
                set(grouped[xy]),
                key=lambda item: (KIND_PRIORITY[item[0]], item[1], item[0]),
            ))
            coordinate_options.append((xy, options))

        sorted_xy = [xy for xy, _options in coordinate_options]
        if sorted_xy:
            coord_arr = np.asarray(sorted_xy, dtype=np.float64).reshape(len(sorted_xy), 2)
            delta = coord_arr[:, None, :] - positions[None, :, :]
            distance_matrix = np.hypot(delta[:, :, 0], delta[:, :, 1])
        else:
            distance_matrix = np.zeros((0, len(positions)), dtype=np.float64)
        recipient_mask = distance_matrix <= self.R
        recipient_bitsets = tuple(
            _indices_to_bitset(np.flatnonzero(recipient_mask[row]))
            for row in range(recipient_mask.shape[0])
        )
        recipient_counts = recipient_mask.sum(axis=1).astype(np.int64)
        valid_rows_all_alive = tuple(int(i) for i in np.flatnonzero(recipient_counts > 0))
        grouped_signatures: Dict[int, List[int]] = {}
        for row in valid_rows_all_alive:
            grouped_signatures.setdefault(int(recipient_bitsets[row]), []).append(int(row))
        all_alive_signature_groups = tuple(
            (signature, tuple(rows))
            for signature, rows in sorted(grouped_signatures.items(), key=lambda item: item[0])
        )
        pool = _StaticGeometryPool(
            key=self._static_geometry_key(positions),
            coordinate_options=tuple(coordinate_options),
            coordinate_array=np.asarray(sorted_xy, dtype=np.float64).reshape(len(sorted_xy), 2),
            distance_matrix=distance_matrix,
            recipient_mask=recipient_mask,
            recipient_bitsets=recipient_bitsets,
            recipient_counts=recipient_counts,
            valid_rows_all_alive=valid_rows_all_alive,
            all_alive_signature_groups=all_alive_signature_groups,
            raw_point_count=raw_count,
            coordinate_count=len(coordinate_options),
            build_time_ms=(time.perf_counter() - started) * 1000.0,
        )
        return pool

    def _static_geometry_pool(self, positions: np.ndarray) -> _StaticGeometryPool:
        key = self._static_geometry_key(positions)
        self._last_static_geometry_key = key
        cached = self._static_geometry_cache.get(key)
        if cached is not None:
            self.static_geometry_cache_hits += 1
            self.last_static_geometry_report = {
                "key": key,
                "cache_hit": True,
                "raw_point_count": cached.raw_point_count,
                "coordinate_count": cached.coordinate_count,
                "build_time_ms": round(cached.build_time_ms, 3),
            }
            return cached
        self.static_geometry_cache_misses += 1
        pool = self._build_static_geometry_pool(positions)
        self._static_geometry_cache[key] = pool
        self.static_geometry_builds += 1
        self.static_bitset_builds += 1
        self.static_geometry_build_time_ms += pool.build_time_ms
        self.last_static_geometry_report = {
            "key": key,
            "cache_hit": False,
            "raw_point_count": pool.raw_point_count,
            "coordinate_count": pool.coordinate_count,
            "build_time_ms": round(pool.build_time_ms, 3),
        }
        return pool

    @staticmethod
    def _choose_static_option(options: Tuple[Tuple[str, Tuple[int, ...]], ...], alive: np.ndarray) -> Tuple[str, Tuple[int, ...]]:
        for kind, src in options:
            if all(bool(alive[i]) for i in src):
                return kind, src
        return options[0]

    def _describe_static_signature(self, state, kind, xy, source, member_indices,
                                   positions, energies, max_energies, rates,
                                   charger_xy, velocity, power, distances) -> ChargingPointCandidate:
        dists = [float(distances[i]) for i in member_indices]
        n_rec = len(member_indices)
        shared = power / n_rec
        rec_rates, fill_times, deficits, ttds = [], [], [], []
        for i, d in zip(member_indices, dists):
            rate = _rate_factor(state, d) * shared
            deficit = max(0.0, float(max_energies[i]) - float(energies[i]))
            rec_rates.append(rate)
            deficits.append(deficit)
            fill_times.append(deficit / rate if rate > 0 else float("inf"))
            r = float(rates[i])
            ttds.append(float(energies[i]) / r if r > 0 else float("inf"))
        duration = max([t for t in fill_times if math.isfinite(t)] or [0.0])
        travel = float(math.hypot(xy[0] - charger_xy[0], xy[1] - charger_xy[1]))
        ratios = [float(energies[i]) / max(float(max_energies[i]), 1e-9) for i in member_indices]
        finite_ttd = [t for t in ttds if math.isfinite(t)]
        cxy = _canonical_xy(*xy)
        return ChargingPointCandidate(
            candidate_id=_candidate_id(kind, cxy), kind=kind, position=cxy,
            member_sensor_ids=tuple(int(state.sensor_ids[i]) for i in member_indices),
            member_indices=tuple(member_indices), recipient_count=n_rec,
            recipient_distances=tuple(round(d, 9) for d in dists),
            travel_distance=travel, travel_time=travel / max(velocity, 1e-9),
            estimated_charging_duration=duration,
            target_charging_rate=max(rec_rates), min_recipient_rate=min(rec_rates),
            mean_recipient_rate=float(np.mean(rec_rates)),
            min_recipient_ttd=min(finite_ttd) if finite_ttd else float("inf"),
            mean_recipient_ttd=float(np.mean(finite_ttd)) if finite_ttd else float("inf"),
            total_energy_deficit=float(np.sum(deficits)),
            mean_energy_deficit=float(np.mean(deficits)),
            max_energy_deficit=float(np.max(deficits)),
            critical_recipient_count=sum(1 for r in ratios if 0.0 < r < CRITICAL_ENERGY_RATIO),
            low_energy_recipient_count=sum(1 for r in ratios if 0.0 < r < LOW_ENERGY_RATIO),
            source_indices=tuple(source),
            recipient_bitset=_indices_to_bitset(member_indices))

    def _candidate_from_static_row(self, state, static_pool: _StaticGeometryPool, row: int,
                                   positions, energies, max_energies, alive, rates,
                                   charger_xy, velocity, power) -> Optional[ChargingPointCandidate]:
        xy, options = static_pool.coordinate_options[row]
        kind, src = self._choose_static_option(options, alive)
        return self._describe(state, kind, xy, src, positions, energies, max_energies,
                              alive, rates, charger_xy, velocity, power,
                              distances=static_pool.distance_matrix[row])

    # -- raw geometric points ------------------------------------------------
    def _raw_points(self, positions: np.ndarray, alive_idx: List[int]):
        pts: List[Tuple[str, Tuple[float, float], Tuple[int, ...]]] = []
        for i in alive_idx:
            pts.append(("atomic", (float(positions[i][0]), float(positions[i][1])), (i,)))
        nbr = _knn_neighbours(positions, alive_idx, self.k)
        seen_pairs = set()
        triples = set()
        for i in alive_idx:
            for j in nbr[i]:
                pair = (min(i, j), max(i, j))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                a, b = positions[pair[0]], positions[pair[1]]
                d = float(math.hypot(b[0] - a[0], b[1] - a[1]))
                if d > 2.0 * self.R + TANGENT_TOLERANCE:
                    continue
                pts.append(("midpoint", ((float(a[0]) + float(b[0])) / 2.0,
                                         (float(a[1]) + float(b[1])) / 2.0), pair))
                for q in equal_radius_intersections(a, b, self.R):
                    pts.append(("intersection", (float(q[0]), float(q[1])), pair))
                for m in nbr[i]:
                    if m in (i, pair[0], pair[1]):
                        continue
                    triples.add(tuple(sorted((pair[0], pair[1], m))))
        for tri in sorted(triples):
            c, r = minimum_enclosing_circle([positions[t] for t in tri])
            if r <= self.R + TANGENT_TOLERANCE:
                pts.append(("triple_center", (float(c[0]), float(c[1])), tri))
        # Filtered here, at the end, so the enumeration order of the retained
        # kinds is byte-for-byte what the unrestricted generator produces.
        if self.allowed_kinds is not None:
            pts = [p for p in pts if p[0] in self.allowed_kinds]
        return pts

    # -- physics-derived candidate record -----------------------------------
    def _describe(self, state, kind, xy, source, positions, energies, max_energies,
                  alive, rates, charger_xy, velocity, power,
                  distances: Optional[np.ndarray] = None) -> Optional[ChargingPointCandidate]:
        px, py = xy
        # This is deliberately vectorized: candidate signatures remain only
        # diagnostics/pruning metadata, while SearchEnv still recomputes S(p).
        if distances is None:
            delta = positions - np.asarray((px, py), dtype=np.float64)
            distances = np.hypot(delta[:, 0], delta[:, 1])
        members = np.flatnonzero(alive & (distances <= self.R)).tolist()
        dists = [float(distances[i]) for i in members]  # boundary INCLUSIVE
        if not members:
            return None                            # zero-recipient candidates dropped
        n_rec = len(members)
        shared = power / n_rec
        rec_rates, fill_times, deficits, ttds = [], [], [], []
        for i, d in zip(members, dists):
            rate = _rate_factor(state, d) * shared
            deficit = max(0.0, float(max_energies[i]) - float(energies[i]))
            rec_rates.append(rate)
            deficits.append(deficit)
            fill_times.append(deficit / rate if rate > 0 else float("inf"))
            r = float(rates[i])
            ttds.append(float(energies[i]) / r if r > 0 else float("inf"))
        duration = max([t for t in fill_times if math.isfinite(t)] or [0.0])
        travel = float(math.hypot(px - charger_xy[0], py - charger_xy[1]))
        ratios = [float(energies[i]) / max(float(max_energies[i]), 1e-9) for i in members]
        finite_ttd = [t for t in ttds if math.isfinite(t)]
        cxy = _canonical_xy(px, py)
        return ChargingPointCandidate(
            candidate_id=_candidate_id(kind, cxy), kind=kind, position=cxy,
            member_sensor_ids=tuple(int(state.sensor_ids[i]) for i in members),
            member_indices=tuple(members), recipient_count=n_rec,
            recipient_distances=tuple(round(d, 9) for d in dists),
            travel_distance=travel, travel_time=travel / max(velocity, 1e-9),
            estimated_charging_duration=duration,
            target_charging_rate=max(rec_rates), min_recipient_rate=min(rec_rates),
            mean_recipient_rate=float(np.mean(rec_rates)),
            min_recipient_ttd=min(finite_ttd) if finite_ttd else float("inf"),
            mean_recipient_ttd=float(np.mean(finite_ttd)) if finite_ttd else float("inf"),
            total_energy_deficit=float(np.sum(deficits)),
            mean_energy_deficit=float(np.mean(deficits)),
            max_energy_deficit=float(np.max(deficits)),
            critical_recipient_count=sum(1 for r in ratios if 0.0 < r < CRITICAL_ENERGY_RATIO),
            low_energy_recipient_count=sum(1 for r in ratios if 0.0 < r < LOW_ENERGY_RATIO),
            source_indices=tuple(source))

    # -- public API ----------------------------------------------------------
    def generate(self, state: Any) -> List[ChargingPointCandidate]:
        generate_started = time.perf_counter()
        self.generate_calls += 1
        n = len(state.sensor_ids)
        if n == 0:
            raise RegionCandidateError("state has no sensors")
        positions = np.asarray(state.sensor_positions, dtype=np.float64).reshape(n, 2)
        energies = np.asarray(state.sensor_energies, dtype=np.float64)
        max_energies = np.maximum(np.asarray(state.sensor_max_energies, dtype=np.float64), 1e-9)
        alive = np.asarray(state.sensor_alive, dtype=bool)
        rates = _consumption_rates(state, n)
        alive_idx = [i for i in range(n) if bool(alive[i])]
        if not alive_idx:
            raise RegionCandidateError(
                "no alive sensor: region_charging_candidates_v1 has no empty-action fallback")

        charger_xy = (float(state.charger_position[0]), float(state.charger_position[1]))
        velocity = float(state.charger_velocity) if state.charger_velocity else 1.0
        power = float(state.charging_power) if state.charging_power else 0.0

        static_pool = self._static_geometry_pool(positions)

        state_started = time.perf_counter()
        # 1. Static geometry has already been deterministically coordinate-deduped.
        # 2. Current-state recipient recomputation; 3. drop zero-recipient.
        #
        # R0.4 keeps this stage state-dependent but avoids constructing thousands
        # of dataclass records before duplicate-signature pruning. Recipient
        # masks and scalar tie-break terms are computed in batches from the
        # cached coordinate-to-sensor distance matrix; full objects are only
        # materialized for duplicate representatives and protected singleton
        # candidates.
        if not self.use_bitset_recipient_cache:
            in_range = (static_pool.distance_matrix <= self.R) & alive[None, :]
            recipient_counts = in_range.sum(axis=1)
            valid_rows = np.flatnonzero(recipient_counts > 0)
            if len(valid_rows) == 0:
                raise RegionCandidateError("no charging-point candidate covers any alive sensor")

            coords = static_pool.coordinate_array
            travel_times = (
                np.hypot(coords[:, 0] - charger_xy[0], coords[:, 1] - charger_xy[1])
                / max(velocity, 1e-9)
            )
            md = state.metadata or {}
            lam = float(md.get("charging_lambda", 36.0) if md.get("charging_lambda", None) is not None else 36.0)
            beta = float(md.get("charging_beta", 30.0) if md.get("charging_beta", None) is not None else 30.0)
            shared = np.zeros_like(recipient_counts, dtype=np.float64)
            np.divide(power, recipient_counts, out=shared, where=recipient_counts > 0)
            charge_rates = (lam / ((static_pool.distance_matrix + beta) ** 2)) * shared[:, None]
            deficits_arr = np.maximum(0.0, max_energies - energies)
            fill_times = np.divide(
                deficits_arr[None, :],
                charge_rates,
                out=np.full_like(static_pool.distance_matrix, np.inf, dtype=np.float64),
                where=charge_rates > 0,
            )
            masked_fill = np.where(in_range, fill_times, -np.inf)
            durations = np.max(masked_fill, axis=1)
            durations[~np.isfinite(durations)] = 0.0

            if self.full_candidate_mode:
                cands: List[ChargingPointCandidate] = []
                for row in valid_rows.tolist():
                    c = self._candidate_from_static_row(
                        state, static_pool, row, positions, energies, max_energies,
                        alive, rates, charger_xy, velocity, power)
                    if c is not None:
                        cands.append(c)
                if not cands:
                    raise RegionCandidateError("no charging-point candidate covers any alive sensor")
                kept, canon_dedup = _canonical_dedup(cands)
                kept.sort(key=lambda c: c.canonical_stop_point_key)
                self.last_cap_report = {
                    **canon_dedup,
                    "full_candidate_mode": True,
                    "coordinates_covering_alive": int(len(valid_rows)),
                    "after_canonical_dedup": len(kept),
                    "ranked_before_cap": len(kept), "cap": None, "kept": len(kept),
                    "protected_dropped": 0, "guarantee_degraded": False,
                    "note": "full candidate universe: no recipient-set collapse, no cap",
                }
                self.state_dependent_evaluations += 1
                self.state_dependent_time_ms += (time.perf_counter() - state_started) * 1000.0
                self.generate_time_ms += (time.perf_counter() - generate_started) * 1000.0
                return kept

            alive_total = len(alive_idx)
            by_set: Dict[Tuple[int, ...], int] = {}
            row_kind_src: Dict[int, Tuple[str, Tuple[int, ...]]] = {}
            row_rep_key: Dict[int, Tuple[Any, ...]] = {}
            critical_atomic_rows: Dict[int, int] = {}
            critical_set = set(self._critical_indices(energies, max_energies, alive))
            sensor_ids = tuple(int(x) for x in state.sensor_ids)
            for row in valid_rows.tolist():
                row_mask = in_range[row]
                member_indices = tuple(int(i) for i in np.flatnonzero(row_mask))
                signature = tuple(sensor_ids[i] for i in member_indices)
                kind, src = self._choose_static_option(static_pool.coordinate_options[row][1], alive)
                row_kind_src[row] = (kind, src)
                xy = static_pool.coordinate_options[row][0]
                cid = _candidate_id(kind, xy)
                rep_key = (
                    0 if kind == "triple_center" and int(recipient_counts[row]) == alive_total else 1,
                    float(travel_times[row]),
                    float(durations[row]),
                    KIND_PRIORITY[kind],
                    cid,
                )
                row_rep_key[row] = rep_key
                prev = by_set.get(signature)
                if prev is None:
                    by_set[signature] = row
                elif rep_key < row_rep_key[prev]:
                    by_set[signature] = row
                if kind == "atomic" and len(src) == 1 and src[0] in critical_set:
                    critical_atomic_rows[int(src[0])] = row

            materialize_rows = set(by_set.values()) | set(critical_atomic_rows.values())
            cands: List[ChargingPointCandidate] = []
            for row in sorted(materialize_rows):
                c = self._candidate_from_static_row(
                    state, static_pool, row, positions, energies, max_energies,
                    alive, rates, charger_xy, velocity, power,
                )
                if c is not None:
                    cands.append(c)
            if not cands:
                raise RegionCandidateError("no charging-point candidate covers any alive sensor")

            # Collapse each exact current-state signature to one auditable,
            # deterministic representative. It never becomes transition truth.
            candidate_by_set: Dict[Tuple[int, ...], List[ChargingPointCandidate]] = {}
            for c in cands:
                candidate_by_set.setdefault(tuple(sorted(c.member_sensor_ids)), []).append(c)
            kept: List[ChargingPointCandidate] = []
            for _key, group in candidate_by_set.items():
                # Retain the full-set MEC center when it exists: it is a distinct
                # geometry witness used by the preserved R0 correctness suite.
                group.sort(key=lambda c: (
                    0 if c.kind == "triple_center" and c.recipient_count == len(alive_idx) else 1,
                    c.travel_time,
                    c.estimated_charging_duration,
                    KIND_PRIORITY[c.kind],
                    c.candidate_id,
                ))
                kept.append(group[0])

            kept = self._ensure_critical_singletons(state, kept, cands, energies, max_energies, alive)
            kept, canon_dedup = _canonical_dedup(kept)
            kept.sort(key=self._rank_key)
            self.last_cap_report = {**canon_dedup, "ranked_before_cap": len(kept), "cap": self.cap,
                                    "kept": len(kept), "protected_dropped": 0,
                                    "guarantee_degraded": False,
                                    "note": "under cap, no truncation"}
            if len(kept) > self.cap:
                kept = self._apply_cap(kept, alive_idx)
            self.state_dependent_evaluations += 1
            self.state_dependent_time_ms += (time.perf_counter() - state_started) * 1000.0
            self.generate_time_ms += (time.perf_counter() - generate_started) * 1000.0
            return kept

        # R0.5 bitset recipient signatures remain available only for explicit
        # diagnostics. R0.6 keeps the faster R0.4-style state-dependent path as
        # the active default because R0.5 worsened N=200/MCTS64 integration cost.
        all_alive = len(alive_idx) == n
        alive_bitset = (1 << n) - 1 if all_alive else _indices_to_bitset(alive_idx)
        self.state_bitset_evaluations += 1
        if all_alive:
            signature_by_row = static_pool.recipient_bitsets
            valid_rows = static_pool.valid_rows_all_alive
        else:
            signature_by_row = tuple(bits & alive_bitset for bits in static_pool.recipient_bitsets)
            valid_rows = tuple(row for row, bits in enumerate(signature_by_row) if bits)
        if not valid_rows:
            raise RegionCandidateError("no charging-point candidate covers any alive sensor")

        coords = static_pool.coordinate_array
        travel_times = (
            np.hypot(coords[:, 0] - charger_xy[0], coords[:, 1] - charger_xy[1])
            / max(velocity, 1e-9)
        )
        md = state.metadata or {}
        lam = float(md.get("charging_lambda", 36.0) if md.get("charging_lambda", None) is not None else 36.0)
        beta = float(md.get("charging_beta", 30.0) if md.get("charging_beta", None) is not None else 30.0)
        recipient_counts = static_pool.recipient_counts if all_alive else np.fromiter(
            (_popcount(signature_by_row[row]) for row in range(len(signature_by_row))),
            dtype=np.int64,
            count=len(signature_by_row),
        )
        shared = np.zeros(len(signature_by_row), dtype=np.float64)
        np.divide(power, recipient_counts, out=shared, where=recipient_counts > 0)
        charge_rates = (lam / ((static_pool.distance_matrix + beta) ** 2)) * shared[:, None]
        deficits_arr = np.maximum(0.0, max_energies - energies)
        fill_times = np.divide(
            deficits_arr[None, :],
            charge_rates,
            out=np.full_like(static_pool.distance_matrix, np.inf, dtype=np.float64),
            where=charge_rates > 0,
        )
        in_range_current = static_pool.recipient_mask if all_alive else static_pool.recipient_mask & alive[None, :]
        masked_fill = np.where(in_range_current, fill_times, -np.inf)
        durations = np.max(masked_fill, axis=1)
        durations[~np.isfinite(durations)] = 0.0

        alive_total = len(alive_idx)
        by_signature: Dict[int, int] = {}
        row_kind_src: Dict[int, Tuple[str, Tuple[int, ...]]] = {}
        row_rep_key: Dict[int, Tuple[Any, ...]] = {}
        critical_atomic_rows: Dict[int, int] = {}
        critical_set = set(self._critical_indices(energies, max_energies, alive))

        def row_key(row: int) -> Tuple[Any, ...]:
            kind, src = self._choose_static_option(static_pool.coordinate_options[row][1], alive)
            row_kind_src[row] = (kind, src)
            xy = static_pool.coordinate_options[row][0]
            return (
                0 if kind == "triple_center" and int(recipient_counts[row]) == alive_total else 1,
                float(travel_times[row]),
                float(durations[row]),
                KIND_PRIORITY[kind],
                _candidate_id(kind, xy),
            )

        if all_alive:
            for signature, rows in static_pool.all_alive_signature_groups:
                best_row = min(rows, key=row_key)
                by_signature[signature] = best_row
                row_rep_key[best_row] = row_key(best_row)
                self.duplicate_signature_collapses += max(0, len(rows) - 1)
            for i in critical_set:
                atomic_id = _candidate_id("atomic", _canonical_xy(
                    float(positions[i][0]), float(positions[i][1])))
                for row in valid_rows:
                    xy = static_pool.coordinate_options[row][0]
                    options = static_pool.coordinate_options[row][1]
                    if _candidate_id("atomic", xy) == atomic_id and any(kind == "atomic" and src == (i,) for kind, src in options):
                        row_kind_src[row] = ("atomic", (i,))
                        critical_atomic_rows[int(i)] = row
                        break
        else:
            for row in valid_rows:
                signature = signature_by_row[row]
                rep_key = row_key(row)
                row_rep_key[row] = rep_key
                prev = by_signature.get(signature)
                if prev is None:
                    by_signature[signature] = row
                elif rep_key < row_rep_key[prev]:
                    by_signature[signature] = row
                    self.duplicate_signature_collapses += 1
                else:
                    self.duplicate_signature_collapses += 1
                kind, src = row_kind_src[row]
                if kind == "atomic" and len(src) == 1 and src[0] in critical_set:
                    critical_atomic_rows[int(src[0])] = row

        materialize_rows = set(by_signature.values()) | set(critical_atomic_rows.values())
        cands: List[ChargingPointCandidate] = []
        for row in sorted(materialize_rows):
            kind, src = row_kind_src.get(
                row,
                self._choose_static_option(static_pool.coordinate_options[row][1], alive),
            )
            member_indices = _bitset_to_indices(signature_by_row[row])
            c = self._describe_static_signature(
                state, kind, static_pool.coordinate_options[row][0], src, member_indices,
                positions, energies, max_energies, rates, charger_xy, velocity, power,
                static_pool.distance_matrix[row],
            )
            cands.append(c)
        if not cands:
            raise RegionCandidateError("no charging-point candidate covers any alive sensor")

        # 4. Duplicate current-state signatures have already been collapsed via
        # integer bitsets before materialization. `cands` contains one frozen
        # representative per recipient bitset plus explicitly protected critical
        # atomic candidates; repeating the older tuple/list-of-ids collapse here
        # would just reintroduce the R0.4 hot-loop cost.
        kept: List[ChargingPointCandidate] = list(cands)

        # 5. guarantee a singleton fallback for every critical sensor
        kept = self._ensure_critical_singletons(state, kept, cands, energies, max_energies, alive)
        kept, canon_dedup = _canonical_dedup(kept)

        # 6. Deterministic set-cover selection before score filling. This uses
        # current signatures only to retain a legal representative; it does not
        # alter execution-time recipient recomputation.
        kept.sort(key=self._rank_key)
        self.last_cap_report = {**canon_dedup, "ranked_before_cap": len(kept), "cap": self.cap,
                                "kept": len(kept), "protected_dropped": 0,
                                "guarantee_degraded": False,
                                "note": "under cap, no truncation"}
        if len(kept) > self.cap:
            kept = self._apply_cap(kept, alive_idx)
        self.state_dependent_evaluations += 1
        self.state_dependent_time_ms += (time.perf_counter() - state_started) * 1000.0
        self.generate_time_ms += (time.perf_counter() - generate_started) * 1000.0
        return kept

    # -- ranking / cap -------------------------------------------------------
    @staticmethod
    def _rank_key(c: ChargingPointCandidate):
        """Pre-registered deterministic ranking. No future information, no teacher."""
        return (
            0 if c.critical_recipient_count > 0 else 1,
            c.min_recipient_ttd if math.isfinite(c.min_recipient_ttd) else float("inf"),
            -c.critical_recipient_count,
            -c.total_energy_deficit,
            -c.recipient_count,
            c.travel_time + c.estimated_charging_duration,
            KIND_PRIORITY[c.kind],
            c.position[0], c.position[1], c.candidate_id,
        )

    def _critical_indices(self, energies, max_energies, alive) -> List[int]:
        out = []
        for i in range(len(energies)):
            if not bool(alive[i]):
                continue
            r = float(energies[i]) / max(float(max_energies[i]), 1e-9)
            if 0.0 < r < CRITICAL_ENERGY_RATIO:
                out.append(i)
        return out

    def _ensure_critical_singletons(self, state, kept, all_cands, energies, max_energies, alive):
        """Every critical sensor keeps an atomic candidate on its own position.

        This guarantee OVERRIDES the Pareto filter: a protected candidate is
        retained even when another candidate with the same recipient set reaches
        it sooner and charges it faster. Those records are tagged
        `is_critical_singleton=True` so the exemption is visible rather than
        looking like a Pareto bug.
        """
        by_id = {c.candidate_id: c for c in all_cands}
        kept_by_id = {c.candidate_id: c for c in kept}
        for i in self._critical_indices(energies, max_energies, alive):
            atomic_id = _candidate_id("atomic", _canonical_xy(
                float(state.sensor_positions[i][0]), float(state.sensor_positions[i][1])))
            existing = kept_by_id.get(atomic_id)
            if existing is not None:
                if not existing.is_critical_singleton:
                    kept_by_id[atomic_id] = replace(existing, is_critical_singleton=True)
                continue
            c = by_id.get(atomic_id)
            if c is not None:
                kept_by_id[atomic_id] = replace(c, is_critical_singleton=True)
        return list(kept_by_id.values())

    def _apply_cap(self, ranked, alive_idx):
        """Enforce the HARD cap.

        Protected critical singletons are placed first, so they survive whenever
        they fit. When the critical count alone exceeds the cap the two frozen
        rules collide -- `hard_cap = 64` and "critical singletons are never
        dropped" cannot both hold -- and the cap wins, because its job is to
        bound MCTS branching. The guarantee then degrades to "the `cap` most
        urgent critical singletons", ordered by the same pre-registered rank key
        (min recipient TTD first). This degradation is reported by
        `cap_report()` rather than being silent.
        """
        protected = [c for c in ranked if c.is_critical_singleton]
        rest = [c for c in ranked if not c.is_critical_singleton]
        protected.sort(key=self._rank_key)
        rest.sort(key=self._rank_key)
        dropped_protected = max(len(protected) - self.cap, 0)
        out = protected[:self.cap]
        covered_bits = 0
        for c in out:
            covered_bits |= int(getattr(c, "recipient_bitset", 0) or _indices_to_bitset(c.member_indices))
        # Greedy maximum-uncovered coverage; rank key is the stable tie break.
        #
        # Tracked by index rather than by value. `rest` holds frozen dataclasses,
        # so `c not in out` and `available.remove(best)` were doing full-field
        # __eq__ against every element: at 250 sensors that was ~324k comparisons
        # and 2.65 s of the 6.5 s search. Indices also remove a latent
        # correctness trap, since two distinct candidates that happen to compare
        # equal would have made `remove` drop the wrong one.
        #
        # `rest` and `protected` partition on is_critical_singleton and __eq__
        # compares that field, so the old `c not in out` filter could never drop
        # anything and is gone rather than reimplemented.
        alive_bits = _indices_to_bitset(alive_idx)
        bits = [int(getattr(c, "recipient_bitset", 0) or _indices_to_bitset(c.member_indices))
                for c in rest]
        keys = [self._rank_key(c) for c in rest]
        taken: set[int] = set()
        # covered_bits only grows, so a candidate at zero gain stays at zero
        # gain. Dropping it from the greedy scan is exact, not a heuristic. It
        # stays eligible for the tail fill below, which ignores gain.
        live = list(range(len(rest)))
        while len(out) < self.cap and (alive_bits & ~covered_bits):
            self.greedy_coverage_iterations += 1
            uncovered = ~covered_bits
            best_gain, best_i, still_live = 0, None, []
            for i in live:
                gain = _popcount(bits[i] & uncovered)
                if gain <= 0:
                    continue
                still_live.append(i)
                if gain > best_gain or (gain == best_gain and keys[i] < keys[best_i]):
                    best_gain, best_i = gain, i
            live = still_live
            if best_i is None:
                break
            out.append(rest[best_i])
            taken.add(best_i)
            live.remove(best_i)
            covered_bits |= bits[best_i]
        room = max(0, self.cap - len(out))
        for i, c in enumerate(rest):
            if room <= 0:
                break
            if i in taken:
                continue
            out.append(c)
            room -= 1
        out = out[:self.cap]
        out.sort(key=self._rank_key)
        # Reporting only. `_canonical_dedup`'s compression funnel is already in
        # `last_cap_report` when we arrive here, and this assignment used to
        # replace the whole dictionary and drop it. Formal-scale states are
        # always cap-limited, so `_apply_cap` always runs and every sealed
        # artifact recorded zeros for the funnel. Carrying the keys forward
        # changes no candidate, no ordering and no cap decision.
        carried = {k: v for k, v in (getattr(self, "last_cap_report", None) or {}).items()
                   if k in _DEDUP_REPORT_KEYS}
        self.last_cap_report = {
            **carried,
            **_kind_counts(ranked, out),
            "ranked_before_cap": len(ranked), "protected": len(protected),
            "cap": self.cap, "kept": len(out),
            "protected_dropped": dropped_protected,
            "guarantee_degraded": dropped_protected > 0,
            "alive_total": len(alive_idx), "alive_covered": _popcount(alive_bits & covered_bits),
            "coverage_feasible": (alive_bits & ~_indices_to_bitset(
                i for c in ranked for i in c.member_indices
            )) == 0,
            "coverage_complete": (alive_bits & ~covered_bits) == 0,
            "note": ("critical count exceeded the hard cap; kept the most urgent "
                     if dropped_protected else "all critical singletons retained"),
        }
        return out

    def cap_report(self):
        return dict(getattr(self, "last_cap_report", {}) or {})
