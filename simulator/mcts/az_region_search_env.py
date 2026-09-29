"""Stop-point (charging-point) planning environment.

``RegionChargingSearchEnv`` subclasses ``SearchEnv`` and changes only which
actions are legal: an action is a stop point ``p`` (a ``RegionPlanningAction``)
instead of a single sensor. The transition model, charging physics and value
heuristics are inherited, so ``step()`` applies the same power sharing,
distance-attenuated rate, ``max(deficit / rate)`` dwell time and charger-energy
accounting as the live simulator.

Recipient authority
-------------------
A stop-point action carries ``member_sensor_ids`` for identity and diagnostics
only. ``step()`` recomputes the recipients from the state it is applied to:

    S(p) = { alive sensor i | distance(sensor_i.position, p) <= charging_range }

The stored list is a snapshot of the state the candidate was generated in;
sensors lose energy and die between generation and execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import dist
import time
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .az_search_env import PlanningAction, SearchEnv
from .az_state_adapter import PlanningState


class RegionActionError(ValueError):
    """Raised when a region action cannot be used safely."""


@dataclass(frozen=True)
class RegionPlanningAction(PlanningAction):
    """`PlanningAction` with charging-point identity metadata.

    `target_kind` is always `"charging_point"`. `target_id` is the stable
    candidate id string. `member_sensor_ids` records who the recipients were when
    the candidate was generated — identity and diagnostics only.
    """

    candidate_kind: str = "unknown"
    member_sensor_ids: Tuple[int, ...] = ()
    recipient_count_at_generation: int = 0
    action_source: str = "dynamic"

    ACTION_SCHEMA_VERSION = "stop_point_action_v1"
    STOP_POINT_QUANTUM = 1e-6
    PHYSICS_CONTRACT_SHA = "54ead85f7312694ee650ec556c9f29e901056dd486428787f33c0d05e93dad91"

    def canonical_stop_point_key(self) -> str:
        x, y = (float(v) for v in self.target_position)
        if not np.isfinite(x) or not np.isfinite(y):
            raise RegionActionError("non-finite stop point")
        # Quantization is identity-only: target_position remains full precision.
        qx, qy = (int(round(v / self.STOP_POINT_QUANTUM)) for v in (x, y))
        return f"sp1:{qx}:{qy}"

    def proposal_identity(self) -> str:
        """Legacy candidate identity; retain for provenance and old records only."""
        return str(self.target_id)

    def canonical_identity(self) -> tuple[str, str, str]:
        return (self.ACTION_SCHEMA_VERSION, self.canonical_stop_point_key(), self.PHYSICS_CONTRACT_SHA)

    def canonical_action_id(self) -> str:
        return "|".join(self.canonical_identity())




    def identity(self) -> str:
        return self.proposal_identity()


def recompute_recipients(state: PlanningState, position: Sequence[float],
                         charging_range: Optional[float] = None) -> List[int]:
    """S(p) from the live state. Alive only, boundary inclusive.

    This mirrors `SearchEnv.step`'s own in-range test, which measures from the
    charger's destination — the charging point — not from where it currently is.
    """
    r = float(state.charging_range if charging_range is None else charging_range)
    out = []
    for i in range(len(state.sensor_ids)):
        if not bool(state.sensor_alive[i]):
            continue
        d = float(dist((float(position[0]), float(position[1])),
                       (float(state.sensor_positions[i][0]), float(state.sensor_positions[i][1]))))
        if d <= r:
            out.append(i)
    return out


class RegionChargingSearchEnv(SearchEnv):
    """`SearchEnv` whose legal actions are charging points instead of sensors.

    Every constructor argument of `SearchEnv` is accepted unchanged. `step()`,
    `evaluate()` and the charging physics are inherited.
    """

    ACTION_MODE = "charging_point_v1"

    def __init__(self, *args,
                 candidate_generator: Any = None,
                 charging_range: float = 5.0,
                 strict_recipient_check: bool = False,
                 root_action_universe_reuse: bool = False,
                 root_action_universe_diagnostics: bool = False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if candidate_generator is None:
            from nn.region_charging_candidates import RegionCandidateGenerator
            candidate_generator = RegionCandidateGenerator(charging_range=charging_range)
        self.candidate_generator = candidate_generator
        self.region_charging_range = float(charging_range)
        self.strict_recipient_check = bool(strict_recipient_check)
        self.root_action_universe_reuse = bool(root_action_universe_reuse)
        self.root_action_universe_diagnostics = bool(root_action_universe_diagnostics)
        self.last_candidates: List[Any] = []
        self.recipient_drift_log: List[dict] = []
        self._legal_action_cache_enabled = False
        self._legal_action_cache: dict[str, tuple[tuple[PlanningAction, ...], tuple[Any, ...]]] = {}
        self._root_action_universe_key: str | None = None
        self._root_action_universe_actions: tuple[PlanningAction, ...] = ()
        self._last_legal_action_cache_report: dict[str, Any] = self._empty_legal_action_cache_report(
            enabled=False
        )

    @staticmethod
    def _empty_legal_action_cache_report(*, enabled: bool) -> dict[str, Any]:
        return {
            "enabled": bool(enabled),
            "hits": 0,
            "misses": 0,
            "entries": 0,
            "generation_calls": 0,
            "generation_time_ms": 0.0,
            "total_legal_actions_calls": 0,
            "root_action_universe_reuse_enabled": False,
            "root_action_universe_size": 0,
            "descendant_legal_action_reuse_count": 0,
            "descendant_reuse_empty_count": 0,
            "descendant_dynamic_fallback_count": 0,
            "descendant_reused_action_count": 0,
            "descendant_dynamic_fallback_action_count": 0,
            "fallback_reason": None,
            "last_descendant_action_source": None,
            "descendant_state_dependent_evaluations_avoided": 0,
            "fallback_dynamic_legal_action_calls": 0,
            "root_universe_filtered_zero_recipient_actions": 0,
            "root_universe_reuse_time_ms": 0.0,
            "root_universe_divergence_checks": 0,
            "root_universe_divergence_count": 0,
            "root_universe_last_divergence": None,
        }

    def begin_decision_legal_action_cache(self) -> None:
        """Enable an exact-state legal-action cache for one planner decision.

        The cache is deliberately opt-in and decision-local. It only avoids
        rebuilding legal actions for an identical `PlanningState` fingerprint
        seen earlier in the same search; transition truth remains `step()`'s
        live recipient recomputation.
        """
        self._legal_action_cache_enabled = True
        self._legal_action_cache = {}
        self._root_action_universe_key = None
        self._root_action_universe_actions = ()
        self._last_legal_action_cache_report = self._empty_legal_action_cache_report(
            enabled=True
        )
        self._last_legal_action_cache_report["root_action_universe_reuse_enabled"] = (
            bool(self.root_action_universe_reuse)
        )

    def end_decision_legal_action_cache(self) -> dict[str, Any]:
        report = dict(self._last_legal_action_cache_report)
        report["enabled"] = bool(self._legal_action_cache_enabled)
        report["entries"] = len(self._legal_action_cache)
        report["root_action_universe_size"] = len(self._root_action_universe_actions)
        self._legal_action_cache_enabled = False
        self._legal_action_cache = {}
        self._root_action_universe_key = None
        self._root_action_universe_actions = ()
        self._last_legal_action_cache_report = dict(report)
        self._last_legal_action_cache_report["enabled"] = False
        return report


    def set_decision_root_action_universe(
        self,
        root_state: PlanningState,
        root_actions: Sequence[PlanningAction],
    ) -> None:
        """Register root charging-point actions for one decision-local reuse window.

        The planner calls this immediately after root legal actions are generated.
        Descendant states may then reuse the same coordinate/action universe for
        expansion. This never caches transition recipients; `step()` still
        recomputes recipients from each child state and action geometry.
        """
        if not (self._legal_action_cache_enabled and self.root_action_universe_reuse):
            return
        self._root_action_universe_key = self._legal_action_cache_key(root_state)
        self._root_action_universe_actions = tuple(root_actions)
        self._last_legal_action_cache_report["root_action_universe_size"] = len(root_actions)

    @staticmethod
    def _fingerprint_array(value: Any, *, dtype: Any) -> bytes:
        arr = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        return arr.tobytes()

    @staticmethod
    def _fingerprint_scalar(value: Any) -> Any:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return repr(value)

    def _legal_action_cache_key(self, state: PlanningState) -> str:
        h = hashlib.sha256()
        h.update(repr((
            float(state.current_time),
            float(state.end_time),
            int(state.charger_id),
            tuple(float(x) for x in state.charger_position),
            float(state.charger_energy),
            float(state.charger_max_energy),
            tuple(float(x) for x in state.base_position),
            float(state.charger_velocity),
            float(state.charging_range),
            float(state.charging_power),
            float(state.charging_efficiency),
            float(self.region_charging_range),
            self._fingerprint_scalar(state.sensor_consumption_rate),
            tuple(float(x) for x in state.metadata.get("sensor_consumption_rates", ()) or ()),
            float(state.metadata.get("movement_power", 0.0) or 0.0),
            float(state.metadata.get("charging_lambda", 0.0) or 0.0),
            float(state.metadata.get("charging_beta", 0.0) or 0.0),
        )).encode("utf-8"))
        h.update(self._fingerprint_array(state.sensor_ids, dtype=np.int64))
        h.update(self._fingerprint_array(state.sensor_positions, dtype=np.float64))
        h.update(self._fingerprint_array(state.sensor_energies, dtype=np.float64))
        h.update(self._fingerprint_array(state.sensor_max_energies, dtype=np.float64))
        h.update(self._fingerprint_array(state.sensor_alive, dtype=np.bool_))
        return h.hexdigest()

    # ── legal actions ───────────────────────────────────────────────────────
    def legal_actions(self, state: PlanningState) -> List[PlanningAction]:
        """Charging-point actions, regenerated from the CURRENT state every call."""
        self._last_legal_action_cache_report["total_legal_actions_calls"] += 1
        cache_key = self._legal_action_cache_key(state) if self._legal_action_cache_enabled else None
        if cache_key is not None and cache_key in self._legal_action_cache:
            actions, cands = self._legal_action_cache[cache_key]
            self._last_legal_action_cache_report["hits"] += 1
            self._last_legal_action_cache_report["entries"] = len(self._legal_action_cache)
            self.last_candidates = list(cands)
            return list(actions)

        if (
            cache_key is not None
            and self.root_action_universe_reuse
            and self._root_action_universe_actions
            and cache_key != self._root_action_universe_key
        ):
            started = time.perf_counter()
            actions = self._legal_actions_from_root_universe(state)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if self.root_action_universe_diagnostics:
                self._record_root_universe_divergence(state, actions)
            self._last_legal_action_cache_report["misses"] += 1
            self._last_legal_action_cache_report["descendant_legal_action_reuse_count"] += 1
            self._last_legal_action_cache_report["root_universe_reuse_time_ms"] += elapsed_ms
            filtered = len(self._root_action_universe_actions) - len(actions)
            self._last_legal_action_cache_report["root_universe_filtered_zero_recipient_actions"] += filtered
            if not any(action.target_kind == "charging_point" for action in actions):
                self._last_legal_action_cache_report["descendant_reuse_empty_count"] += 1
                if self._is_nonterminal_live_state(state):
                    actions, cands, generation_ms = self._dynamic_legal_actions(
                        state, action_source="descendant_dynamic_fallback"
                    )
                    if not actions:
                        raise RegionActionError(
                            "no legal charging-point action: charging_point_v1 has no empty-action fallback"
                        )
                    self._last_legal_action_cache_report["generation_calls"] += 1
                    self._last_legal_action_cache_report["generation_time_ms"] += generation_ms
                    self._last_legal_action_cache_report["fallback_dynamic_legal_action_calls"] += 1
                    self._last_legal_action_cache_report["descendant_dynamic_fallback_count"] += 1
                    self._last_legal_action_cache_report["descendant_dynamic_fallback_action_count"] += len(actions)
                    self._last_legal_action_cache_report["fallback_reason"] = "empty_reused_universe"
                    self._last_legal_action_cache_report["last_descendant_action_source"] = (
                        "descendant_dynamic_fallback"
                    )
                    self.last_candidates = list(cands)
                    self._legal_action_cache[cache_key] = (tuple(actions), tuple(cands))
                    self._last_legal_action_cache_report["entries"] = len(self._legal_action_cache)
                    return actions
                self.last_candidates = []
                self._legal_action_cache[cache_key] = ((), ())
                self._last_legal_action_cache_report["entries"] = len(self._legal_action_cache)
                raise RegionActionError(
                    "root action-universe reuse produced no live-recipient actions for descendant state"
                )
            self._last_legal_action_cache_report["descendant_reused_action_count"] += len(actions)
            self._last_legal_action_cache_report["descendant_state_dependent_evaluations_avoided"] += 1
            self._last_legal_action_cache_report["last_descendant_action_source"] = "root_universe_reuse"
            self.last_candidates = []
            self._legal_action_cache[cache_key] = (tuple(actions), ())
            self._last_legal_action_cache_report["entries"] = len(self._legal_action_cache)
            return actions

        actions, cands, elapsed_ms = self._dynamic_legal_actions(state)
        if self._legal_action_cache_enabled:
            self._last_legal_action_cache_report["misses"] += 1
            self._last_legal_action_cache_report["generation_calls"] += 1
            self._last_legal_action_cache_report["generation_time_ms"] += elapsed_ms
            self._last_legal_action_cache_report["fallback_dynamic_legal_action_calls"] += 1
        if not actions:
            raise RegionActionError(
                "no legal charging-point action: charging_point_v1 has no empty-action fallback")
        self.last_candidates = cands
        if cache_key is not None:
            self._legal_action_cache[cache_key] = (tuple(actions), tuple(cands))
            self._last_legal_action_cache_report["entries"] = len(self._legal_action_cache)
        return actions

    @staticmethod
    def _is_nonterminal_live_state(state: PlanningState) -> bool:
        """Check structural terminal conditions without recursing into legal_actions."""
        return (
            float(state.current_time) < float(state.end_time)
            and float(state.charger_energy) > 0.0
            and bool(np.any(np.asarray(state.sensor_alive, dtype=bool)))
        )

    def _dynamic_legal_actions(
        self,
        state: PlanningState,
        *,
        action_source: str = "dynamic",
    ) -> tuple[List[PlanningAction], List[Any], float]:
        """Generate current-state actions; recipient snapshots remain diagnostic only."""
        started = time.perf_counter()
        cands = self.candidate_generator.generate(state)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        actions = [
            RegionPlanningAction(
                charger_id=state.charger_id,
                target_kind="charging_point",
                target_id=c.candidate_id,
                target_index=None,
                target_position=(float(c.position[0]), float(c.position[1])),
                candidate_kind=c.kind,
                member_sensor_ids=tuple(int(x) for x in c.member_sensor_ids),
                recipient_count_at_generation=int(c.recipient_count),
                action_source=action_source,
            )
            for c in cands
        ]
        base_action = self._base_action(state)
        if base_action is not None:
            actions.append(base_action)
        return actions, cands, elapsed_ms

    def _base_action(self, state: PlanningState) -> Optional[PlanningAction]:
        """Build the opt-in planner-level base action without stop-point identity."""
        if not self.include_base_action or state.base_position is None:
            return None
        return PlanningAction(
            charger_id=state.charger_id,
            target_kind="base",
            target_id=None,
            target_index=None,
            target_position=(float(state.base_position[0]), float(state.base_position[1])),
        )

    @staticmethod
    def _action_identity(action: PlanningAction) -> tuple[Any, ...]:
        canonical = getattr(action, "canonical_action_id", None)
        if callable(canonical):
            return ("canonical_stop_point", canonical())
        return (
            getattr(action, "target_kind", None),
            getattr(action, "target_id", None),
            tuple(round(float(x), 9) for x in getattr(action, "target_position", ()) or ()),
        )

    def _legal_actions_from_root_universe(self, state: PlanningState) -> List[PlanningAction]:
        actions: List[PlanningAction] = []
        for action in self._root_action_universe_actions:
            if getattr(action, "target_kind", None) != "charging_point":
                continue
            live_idx = recompute_recipients(state, action.target_position, self.region_charging_range)
            if not live_idx:
                continue
            live_ids = tuple(int(state.sensor_ids[i]) for i in live_idx)
            actions.append(
                RegionPlanningAction(
                    charger_id=state.charger_id,
                    target_kind="charging_point",
                    target_id=action.target_id,
                    target_index=None,
                    target_position=(float(action.target_position[0]), float(action.target_position[1])),
                    candidate_kind=getattr(action, "candidate_kind", "root_universe"),
                    member_sensor_ids=live_ids,
                    recipient_count_at_generation=len(live_ids),
                    action_source="root_universe_reuse",
                )
            )
        base_action = self._base_action(state)
        if base_action is not None:
            actions.append(base_action)
        return actions

    def _record_root_universe_divergence(
        self,
        state: PlanningState,
        reused_actions: Sequence[PlanningAction],
    ) -> None:
        started = time.perf_counter()
        cands = self.candidate_generator.generate(state)
        dynamic_actions = [
            RegionPlanningAction(
                charger_id=state.charger_id,
                target_kind="charging_point",
                target_id=c.candidate_id,
                target_index=None,
                target_position=(float(c.position[0]), float(c.position[1])),
                candidate_kind=c.kind,
                member_sensor_ids=tuple(int(x) for x in c.member_sensor_ids),
                recipient_count_at_generation=int(c.recipient_count),
            )
            for c in cands
        ]
        base_action = self._base_action(state)
        if base_action is not None:
            dynamic_actions.append(base_action)
        dynamic_ids = {self._action_identity(action) for action in dynamic_actions}
        reused_ids = {self._action_identity(action) for action in reused_actions}
        missing = sorted(dynamic_ids - reused_ids, key=repr)
        extra = sorted(reused_ids - dynamic_ids, key=repr)
        self._last_legal_action_cache_report["root_universe_divergence_checks"] += 1
        self._last_legal_action_cache_report["generation_time_ms"] += (
            (time.perf_counter() - started) * 1000.0
        )
        if missing or extra:
            self._last_legal_action_cache_report["root_universe_divergence_count"] += 1
            self._last_legal_action_cache_report["root_universe_last_divergence"] = {
                "missing_dynamic_action_count": len(missing),
                "extra_root_universe_action_count": len(extra),
                "missing_dynamic_action_examples": [repr(x) for x in missing[:5]],
                "extra_root_universe_action_examples": [repr(x) for x in extra[:5]],
            }

    # ── recipient verification ──────────────────────────────────────────────
    def verify_action_recipients(self, state: PlanningState, action: PlanningAction) -> dict:
        """Compare the action's stored members against the live recomputation.

        The recomputed set is authoritative. Drift is reported, never silently
        absorbed; with `strict_recipient_check` it raises instead.
        """
        live_idx = recompute_recipients(state, action.target_position, self.region_charging_range)
        live_ids = {int(state.sensor_ids[i]) for i in live_idx}
        stored = set(getattr(action, "member_sensor_ids", ()) or ())
        report = {
            "candidate_id": getattr(action, "target_id", None),
            "stored_members": sorted(stored),
            "recomputed_members": sorted(live_ids),
            "matches": stored == live_ids,
            "missing_from_live": sorted(stored - live_ids),
            "new_in_live": sorted(live_ids - stored),
            "authority": "recomputed",
        }
        if not report["matches"]:
            self.recipient_drift_log.append(report)
            if self.strict_recipient_check:
                raise RegionActionError(
                    f"recipient drift for {report['candidate_id']}: stored "
                    f"{report['stored_members']} vs live {report['recomputed_members']}")
        return report

    # ── transition ──────────────────────────────────────────────────────────
    def step(self, state: PlanningState, action: PlanningAction) -> PlanningState:
        """Inherited physics, applied to a charging point.

        `SearchEnv.step` branches on `target_kind == "sensor"`, so the charging
        point is expressed as a synthetic sensor action whose `target_position`
        IS the charging point. That reproduces S(p) exactly, because the parent
        already measures every candidate recipient's distance from
        `target_position` rather than from the charger's current location. The
        charger therefore flies to the charging point, not to a sensor, and the
        power sharing, rate, duration and energy scaling are the parent's
        unmodified code. `target_index` only selects which recipient the parent
        reports as "the target" in its transition metadata.
        """
        if getattr(action, "target_kind", None) != "charging_point":
            return super().step(state, action)

        support = tuple(int(x) for x in getattr(action, "member_sensor_ids", ()) or ())

        # ── decision-time closure ───────────────────────────────────────────
        decision_idx = recompute_recipients(state, action.target_position, self.region_charging_range)
        covered = tuple(int(state.sensor_ids[i]) for i in decision_idx)
        if not covered:
            # Stale action: candidates are regenerated per state, so a stop point
            # covering nobody at decision time means the caller reused an old set.
            # This is distinct from an arrival that empties out during travel.
            raise RegionActionError(
                f"charging-point action {action.target_id} has no live recipient; "
                "candidates must be regenerated from the current state")
        if support and not set(support).issubset(covered):
            raise RegionActionError("proposal support is outside decision-time coverage")
        self.verify_action_recipients(state, action)

        # ── travel, through the atomic authority ────────────────────────────
        # `SearchEnv._travel_phase` is the single implementation of arrival state;
        # the region path must not re-derive travel time, consumption or movement
        # cost, or it would silently diverge from the atomic transition.
        target_position = (float(action.target_position[0]), float(action.target_position[1]))
        travel = self._travel_phase(state, target_position)
        arrival = PlanningState(
            current_time=travel["current_time"], end_time=state.end_time,
            sensor_ids=state.sensor_ids, sensor_positions=state.sensor_positions,
            sensor_energies=travel["sensor_energies"],
            sensor_max_energies=state.sensor_max_energies,
            sensor_alive=travel["sensor_alive"], charger_id=state.charger_id,
            charger_position=target_position, charger_energy=travel["charger_energy"],
            charger_max_energy=state.charger_max_energy, base_position=state.base_position,
            charger_velocity=state.charger_velocity, charging_range=state.charging_range,
            charging_power=state.charging_power, charging_efficiency=state.charging_efficiency,
            sensor_consumption_rate=state.sensor_consumption_rate, metadata=state.metadata)

        realized_idx = recompute_recipients(arrival, target_position, self.region_charging_range)
        realized = tuple(int(arrival.sensor_ids[i]) for i in realized_idx)
        alive_ids = {int(arrival.sensor_ids[j]) for j in np.flatnonzero(arrival.sensor_alive)}
        alive_support = tuple(x for x in support if x in alive_ids)
        deaths = tuple(x for x in support if x not in alive_ids)

        # ── subset gate, after travel and before any charging ───────────────
        # A support sensor that died in transit is an outcome, not a geometry
        # fault. Only a still-alive support sensor missing from the realized set
        # indicates the stop point does not actually serve what it promised.
        if not set(alive_support).issubset(realized):
            raise RegionActionError(
                "ALIVE_SUPPORT_COVERAGE_MISMATCH: still-alive proposal support "
                f"{sorted(set(alive_support) - set(realized))} is not covered at arrival")

        deficits = [max(0.0, float(arrival.sensor_max_energies[i]) - float(arrival.sensor_energies[i]))
                    for i in realized_idx]
        deficit_sum = float(sum(deficits))
        audit = {
            "action_mode": self.ACTION_MODE,
            "candidate_id": action.target_id,
            "candidate_kind": getattr(action, "candidate_kind", None),
            "proposal_source": getattr(action, "action_source", None),
            "canonical_action_id": action.canonical_action_id() if isinstance(action, RegionPlanningAction) else None,
            "canonical_stop_point_key": action.canonical_stop_point_key() if isinstance(action, RegionPlanningAction) else None,
            "action_schema_version": getattr(action, "ACTION_SCHEMA_VERSION", None),
            "physics_contract_sha": getattr(action, "PHYSICS_CONTRACT_SHA", None),
            "full_precision_stop_point": [target_position[0], target_position[1]],
            "charging_point": list(action.target_position),
            "proposal_support_ids": list(support),
            "covered_sensor_ids_at_decision": list(covered),
            "post_travel_alive_support_ids": list(alive_support),
            "realized_recipient_ids": list(realized),
            "incidental_recipient_ids": sorted(set(realized) - set(support)),
            "proposal_support_deaths_during_travel": list(deaths),
            "subset_check_passed": True,
            "recipients_recomputed": list(realized),
            "recipient_count": len(realized),
            "stored_members": list(support),
            "travel_time": float(travel["travel_time"]),
            "group_size_at_arrival": len(realized),
            "max_deficit_over_sum_deficit": (max(deficits) / deficit_sum) if deficit_sum > 0 else None,
        }

        # ── empty arrival: travel happened, service did not ─────────────────
        if not realized:
            # A synthetic action with no target_index takes the parent's
            # no-charging path, so travel, consumption and deaths are applied by
            # the same code while nothing is delivered. Nothing is rolled back and
            # no replacement stop point is invented.
            synthetic = PlanningAction(
                charger_id=action.charger_id, target_kind="sensor", target_id=None,
                target_index=None, target_position=target_position)
            nxt = super().step(state, synthetic)
            audit.update(outcome_code="NO_RECIPIENTS_AFTER_TRAVEL", service_time=0.0,
                         delivered_energy_total=0.0, charger_energy_scale=0.0,
                         anchor_sensor_id=None)
            return self._with_region_audit(nxt, audit)

        # ── normal service ──────────────────────────────────────────────────
        # Anchor the parent's sensor branch at the charging point. The parent
        # measures in-range distance from `target_position`, so passing the
        # charging point as the target position reproduces S(p) exactly; the
        # target_index only selects which recipient is reported as "the target".
        anchor = min(decision_idx, key=lambda i: (
            float(dist(target_position,
                       (float(state.sensor_positions[i][0]), float(state.sensor_positions[i][1])))),
            int(state.sensor_ids[i])))
        synthetic = PlanningAction(
            charger_id=action.charger_id, target_kind="sensor",
            target_id=int(state.sensor_ids[anchor]), target_index=int(anchor),
            target_position=target_position)
        nxt = super().step(state, synthetic)
        parent = dict(nxt.metadata.get("last_transition", {}) or {})
        audit.update(
            outcome_code="RECIPIENTS_AVAILABLE",
            anchor_sensor_id=int(state.sensor_ids[anchor]),
            service_time=float(parent.get("charging_time", 0.0) or 0.0),
            delivered_energy_total=float(parent.get("charged_amount", 0.0) or 0.0),
            charger_energy_scale=(
                float(parent.get("charger_charging_cost", 0.0) or 0.0)
                / float(parent.get("charging_time", 0.0) * float(state.charging_power))
                if parent.get("charging_time") and state.charging_power else 0.0),
        )
        return self._with_region_audit(nxt, audit)

    def _with_region_audit(self, nxt: PlanningState, audit: dict) -> PlanningState:
        """Attach the region transition audit without disturbing parent metadata."""
        md = dict(nxt.metadata)
        tr = dict(md.get("last_transition", {}) or {})
        tr["region_action"] = audit
        md["last_transition"] = tr
        return PlanningState(
            current_time=nxt.current_time, end_time=nxt.end_time, sensor_ids=nxt.sensor_ids,
            sensor_positions=nxt.sensor_positions, sensor_energies=nxt.sensor_energies,
            sensor_max_energies=nxt.sensor_max_energies, sensor_alive=nxt.sensor_alive,
            charger_id=nxt.charger_id, charger_position=nxt.charger_position,
            charger_energy=nxt.charger_energy, charger_max_energy=nxt.charger_max_energy,
            base_position=nxt.base_position, charger_velocity=nxt.charger_velocity,
            charging_range=nxt.charging_range, charging_power=nxt.charging_power,
            charging_efficiency=nxt.charging_efficiency,
            sensor_consumption_rate=nxt.sensor_consumption_rate, metadata=md)

    # ── priors ──────────────────────────────────────────────────────────────
    def action_prior_components(self, state: PlanningState, action: PlanningAction) -> dict:
        """Urgency prior for a charging point: the parent's own scorer applied to
        the most urgent live recipient, so the region prior is derived from the
        accepted atomic prior rather than re-invented."""
        if getattr(action, "target_kind", None) != "charging_point":
            return super().action_prior_components(state, action)
        live_idx = recompute_recipients(state, action.target_position, self.region_charging_range)
        if not live_idx:
            return {"target_id": action.target_id, "prior": self.prior_min_value,
                    "raw_score": self.prior_min_value, "recipient_count": 0}
        best = None
        for i in live_idx:
            proxy = PlanningAction(
                charger_id=action.charger_id, target_kind="sensor",
                target_id=int(state.sensor_ids[i]), target_index=int(i),
                target_position=(float(action.target_position[0]),
                                 float(action.target_position[1])))
            comp = super().action_prior_components(state, proxy)
            if best is None or comp["prior"] > best["prior"]:
                best = comp
        return {**best, "target_id": action.target_id,
                "recipient_count": len(live_idx),
                "region_prior_rule": "max over live recipients of the inherited atomic prior"}
