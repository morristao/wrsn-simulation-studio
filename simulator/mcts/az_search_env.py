"""Planning model used inside search.

``SearchEnv.step`` is an event-free, closed-form transition model of the
simulator: travel to the target (movement energy, base-station detour when the
charger could not return afterwards), one-to-many charging with equal power
split and distance-attenuated rates, and every sensor's consumption over the
elapsed time using the state's per-sensor effective rates. It also provides
the handcrafted urgency prior and leaf evaluator used by the bootstrap teacher.
"""
from dataclasses import dataclass
from math import dist
from typing import Optional, Union

import numpy as np

from .az_state_adapter import PlanningState


@dataclass(frozen=True)
class PlanningAction:
    charger_id: Union[int, str]
    target_kind: str
    target_id: Optional[int]
    target_index: Optional[int]
    target_position: tuple[float, float]


class SearchEnv:
    _NEAR_FULL_CURRENT_TARGET_RATIO = 0.99
    _CURRENT_TARGET_DISTANCE_EPSILON = 1e-9

    def __init__(
        self,
        fixed_charging_time: Optional[float] = None,
        fallback_charger_velocity: float = 1.0,
        movement_cost_per_meter: Optional[float] = None,
        movement_power: Optional[float] = None,
        charge_only_target: bool = False,
        include_base_action: bool = False,
        base_station_charging_power: Optional[float] = None,
        weight_alive_ratio: float = 2.0,
        weight_avg_energy_ratio: float = 0.3,
        weight_min_energy_ratio: float = 1.0,
        weight_low_energy_penalty: float = 1.5,
        weight_dead_ratio: float = 3.0,
        weight_charger_energy_ratio: float = 0.2,
        weight_time_ratio: float = 0.1,
        weight_last_distance: float = 0.3,
        weight_last_travel_time: float = 0.0,
        weight_last_charging_time: float = 0.3,
        weight_last_total_action_time: float = 0.5,
        low_energy_threshold_ratio: float = 0.25,
        distance_normalizer: float = 1000.0,
        time_normalizer: float = 100.0,
        urgent_ttd_threshold: float = 120.0,
        critical_ttd_threshold: float = 60.0,
        ttd_normalizer: float = 300.0,
        weight_min_ttd: float = 1.5,
        weight_mean_ttd: float = 0.3,
        weight_urgent_sensor_ratio: float = 2.0,
        weight_critical_sensor_ratio: float = 3.0,
        weight_deadline_violation: float = 4.0,
        use_urgency_prior: bool = False,
        prior_weight_energy: float = 1.0,
        prior_weight_ttd: float = 2.0,
        prior_weight_distance: float = 0.5,
        prior_ttd_normalizer: float = 300.0,
        prior_ttd_clip: float = 5.0,
        prior_min_value: float = 1e-3,
        prior_temperature: float = 1.0,
        mirror_live_base_recharge: bool = False,
        idle_wait_time: float = 1.0,
    ):
        self.fixed_charging_time = None if fixed_charging_time is None else max(0.0, float(fixed_charging_time))
        self.fallback_charger_velocity = max(1e-9, float(fallback_charger_velocity))
        self.movement_cost_per_meter = None if movement_cost_per_meter is None else max(0.0, float(movement_cost_per_meter))
        self.movement_power = None if movement_power is None else max(0.0, float(movement_power))
        self.charge_only_target = bool(charge_only_target)
        self.include_base_action = bool(include_base_action)
        self.base_station_charging_power = (
            None if base_station_charging_power is None else max(1e-9, float(base_station_charging_power))
        )
        self.weight_alive_ratio = float(weight_alive_ratio)
        self.weight_avg_energy_ratio = float(weight_avg_energy_ratio)
        self.weight_min_energy_ratio = float(weight_min_energy_ratio)
        self.weight_low_energy_penalty = float(weight_low_energy_penalty)
        self.weight_dead_ratio = float(weight_dead_ratio)
        self.weight_charger_energy_ratio = float(weight_charger_energy_ratio)
        self.weight_time_ratio = float(weight_time_ratio)
        self.weight_last_distance = float(weight_last_distance)
        self.weight_last_travel_time = float(weight_last_travel_time)
        self.weight_last_charging_time = float(weight_last_charging_time)
        self.weight_last_total_action_time = float(weight_last_total_action_time)
        self.low_energy_threshold_ratio = float(low_energy_threshold_ratio)
        self.distance_normalizer = max(1e-9, float(distance_normalizer))
        self.time_normalizer = max(1e-9, float(time_normalizer))
        self.urgent_ttd_threshold = float(urgent_ttd_threshold)
        self.critical_ttd_threshold = float(critical_ttd_threshold)
        self.ttd_normalizer = max(1e-9, float(ttd_normalizer))
        self.weight_min_ttd = float(weight_min_ttd)
        self.weight_mean_ttd = float(weight_mean_ttd)
        self.weight_urgent_sensor_ratio = float(weight_urgent_sensor_ratio)
        self.weight_critical_sensor_ratio = float(weight_critical_sensor_ratio)
        self.weight_deadline_violation = float(weight_deadline_violation)
        self.use_urgency_prior = bool(use_urgency_prior)
        self.prior_weight_energy = float(prior_weight_energy)
        self.prior_weight_ttd = float(prior_weight_ttd)
        self.prior_weight_distance = float(prior_weight_distance)
        self.prior_ttd_normalizer = max(1e-9, float(prior_ttd_normalizer))
        self.prior_ttd_clip = max(1e-9, float(prior_ttd_clip))
        self.prior_min_value = max(1e-12, float(prior_min_value))
        self.prior_temperature = max(1e-9, float(prior_temperature))
        # LP-BTS turns this on; the bootstrap teacher keeps it off (default).
        # When ON, an unaffordable action is
        # redirected into a base recharge exactly as the live simulator does,
        # instead of being partially charged and marked terminal.
        self.mirror_live_base_recharge = bool(mirror_live_base_recharge)
        self.idle_wait_time = max(0.0, float(idle_wait_time))

    def legal_actions(self, state: PlanningState) -> list[PlanningAction]:
        sensor_actions = []
        for idx, alive in enumerate(state.sensor_alive):
            if not bool(alive):
                continue
            position = state.sensor_positions[idx]
            sensor_actions.append(
                PlanningAction(
                    charger_id=state.charger_id,
                    target_kind="sensor",
                    target_id=int(state.sensor_ids[idx]),
                    target_index=int(idx),
                    target_position=(float(position[0]), float(position[1])),
                )
            )

        actions = list(sensor_actions)
        if self.include_base_action and state.base_position is not None:
            actions.append(
                PlanningAction(
                    charger_id=state.charger_id,
                    target_kind="base",
                    target_id=None,
                    target_index=None,
                    target_position=tuple(state.base_position),
                )
            )
        if sensor_actions:
            filtered_sensor_actions = [
                action for action in sensor_actions if not self._is_near_full_current_target_action(state, action)
            ]
            if filtered_sensor_actions:
                actions = filtered_sensor_actions + [action for action in actions if action.target_kind != "sensor"]
        return actions

    def _is_near_full_current_target_action(self, state: PlanningState, action: PlanningAction) -> bool:
        """Return True only for the pathological zero-distance near-full sensor target."""
        if action.target_kind != "sensor" or action.target_index is None:
            return False

        idx = int(action.target_index)
        if idx < 0 or idx >= len(state.sensor_ids):
            return False

        distance_value = float(dist(tuple(state.charger_position), tuple(action.target_position)))
        last_action = (state.metadata.get("last_transition", {}) or {}).get("last_action", {}) or {}
        same_last_target = (
            last_action.get("target_kind") == "sensor"
            and (
                last_action.get("target_index") == action.target_index
                or last_action.get("target_id") == action.target_id
            )
        )
        if (not np.isfinite(distance_value) or distance_value > self._CURRENT_TARGET_DISTANCE_EPSILON) and not same_last_target:
            return False

        energy = float(state.sensor_energies[idx])
        if not np.isfinite(energy):
            return False
        full_energy = float(state.sensor_max_energies[idx])
        if not np.isfinite(full_energy) or full_energy <= 0.0:
            full_energy = 100.0
        return energy / max(full_energy, 1e-9) >= self._NEAR_FULL_CURRENT_TARGET_RATIO

    def _consumption_rates(self, state: PlanningState) -> np.ndarray:
        rates = state.metadata.get("sensor_consumption_rates", ())
        if len(rates) == len(state.sensor_ids):
            return np.array(rates, dtype=np.float64, copy=True)
        rate = state.sensor_consumption_rate
        if rate is None:
            rate = 0.0
        return np.full(len(state.sensor_ids), float(rate), dtype=np.float64)

    def _config_value(self, key, default):
        try:
            import config

            return getattr(config, key, default)
        except Exception:
            return default

    def _movement_power(self, state: PlanningState) -> float:
        if self.movement_power is not None:
            return self.movement_power
        value = state.metadata.get("movement_power", None)
        if value is not None:
            return max(0.0, float(value))
        return max(0.0, float(self._config_value("UAV_MOVEMENT_POWER", 0.05)))

    def _charging_rate_factor(self, state: PlanningState, distance_value: float) -> float:
        # Mirrors UAVChargingLossFromPaper.calculate_charging_rate:
        # lambda / (distance + beta)^2 in formulas.py.
        lam = state.metadata.get("charging_lambda", None)
        beta = state.metadata.get("charging_beta", None)
        if lam is None:
            lam = self._config_value("UAV_CHARGING_LAMBDA", 36.0)
        if beta is None:
            beta = self._config_value("UAV_CHARGING_BETA", 30.0)
        lam = float(lam)
        beta = float(beta)
        return lam / ((float(distance_value) + beta) ** 2)

    def _base_station_charging_power(self, state: PlanningState) -> float:
        if self.base_station_charging_power is not None:
            return self.base_station_charging_power
        value = state.metadata.get("base_station_charging_power", None)
        if value is not None:
            return max(1e-9, float(value))
        return max(1e-9, float(self._config_value("BASE_STATION_CHARGING_POWER", 5.0)))

    def _apply_sensor_consumption(
        self,
        energies: np.ndarray,
        alive: np.ndarray,
        rates: np.ndarray,
        duration: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if duration <= 0:
            return energies, alive
        updated = energies.copy()
        updated[alive] = np.maximum(0.0, updated[alive] - rates[alive] * duration)
        return updated, np.logical_and(alive, updated > 0.0)

    def action_prior_components(self, state: PlanningState, action: PlanningAction) -> dict[str, float]:
        if action.target_kind != "sensor" or action.target_index is None:
            return {
                "target_id": action.target_id,
                "energy": 0.0,
                "energy_ratio": 0.0,
                "time_to_death": float("inf"),
                "distance": float(dist(tuple(state.charger_position), tuple(action.target_position))),
                "energy_urgency": 0.0,
                "ttd_urgency_scaled": 0.0,
                "distance_penalty": 0.0,
                "raw_score": self.prior_min_value,
                "prior": self.prior_min_value,
            }

        idx = int(action.target_index)
        if idx < 0 or idx >= len(state.sensor_ids):
            return {
                "target_id": action.target_id,
                "energy": 0.0,
                "energy_ratio": 0.0,
                "time_to_death": float("inf"),
                "distance": float(dist(tuple(state.charger_position), tuple(action.target_position))),
                "energy_urgency": 0.0,
                "ttd_urgency_scaled": 0.0,
                "distance_penalty": 0.0,
                "raw_score": self.prior_min_value,
                "prior": self.prior_min_value,
            }

        energy = float(state.sensor_energies[idx])
        max_energy = max(float(state.sensor_max_energies[idx]), 1e-9)
        energy_ratio = float(np.clip(energy / max_energy, 0.0, 1.0))
        rates = self._consumption_rates(state)
        rate = float(rates[idx]) if idx < len(rates) else 0.0
        time_to_death = float("inf") if rate <= 0.0 else max(0.0, energy / rate)
        distance_value = float(dist(tuple(state.charger_position), tuple(action.target_position)))

        energy_urgency = 1.0 - energy_ratio
        if np.isinf(time_to_death):
            ttd_urgency_scaled = 0.0
        else:
            ttd_urgency_scaled = min(
                self.prior_ttd_normalizer / (time_to_death + 1e-9),
                self.prior_ttd_clip,
            )
        distance_penalty = distance_value / self.distance_normalizer
        raw_score = (
            self.prior_weight_energy * energy_urgency
            + self.prior_weight_ttd * ttd_urgency_scaled
            - self.prior_weight_distance * distance_penalty
        )
        positive_score = max(raw_score, self.prior_min_value)
        prior = positive_score ** (1.0 / self.prior_temperature)
        return {
            "target_id": action.target_id,
            "energy": energy,
            "energy_ratio": energy_ratio,
            "time_to_death": time_to_death,
            "distance": distance_value,
            "energy_urgency": float(energy_urgency),
            "ttd_urgency_scaled": float(ttd_urgency_scaled),
            "distance_penalty": float(distance_penalty),
            "raw_score": float(raw_score),
            "prior": float(max(prior, self.prior_min_value)),
        }

    def action_prior(self, state: PlanningState, action: PlanningAction) -> float:
        if not self.use_urgency_prior:
            return 1.0
        return self.action_prior_components(state, action)["prior"]

    def _travel_phase(self, state: PlanningState, target_position: tuple[float, float]) -> dict:
        """Fly the charger to `target_position` and settle everything travel changes.

        This is the single authority for arrival state. `step()` calls it, and so
        does `RegionChargingSearchEnv`, so a stop-point action and an atomic action
        reach their arrival state through exactly the same implementation. Nothing
        here charges: charging begins only after the caller has this result.

        """
        metadata_notes: list[str] = []
        charger_position = tuple(state.charger_position)
        distance = float(dist(charger_position, target_position))

        velocity = state.charger_velocity
        if velocity is None or velocity <= 0:
            velocity = self.fallback_charger_velocity
            metadata_notes.append("used_fallback_charger_velocity")
        travel_time = distance / max(float(velocity), 1e-9)

        sensor_energies = state.sensor_energies.copy()
        sensor_alive = state.sensor_alive.copy()
        rates = self._consumption_rates(state)
        sensor_energies, sensor_alive = self._apply_sensor_consumption(
            sensor_energies,
            sensor_alive,
            rates,
            travel_time,
        )

        movement_power = self._movement_power(state)
        movement_energy = movement_power * travel_time
        if self.movement_cost_per_meter is not None:
            movement_energy = distance * self.movement_cost_per_meter
            metadata_notes.append("used_movement_cost_per_meter_override")
        charger_energy = max(0.0, float(state.charger_energy) - movement_energy)
        current_time = float(state.current_time) + travel_time

        return {
            "metadata_notes": metadata_notes,
            "distance": distance,
            "travel_time": travel_time,
            "sensor_energies": sensor_energies,
            "sensor_alive": sensor_alive,
            "rates": rates,
            "movement_energy": movement_energy,
            "charger_energy": charger_energy,
            "current_time": current_time,
        }

    def _movement_energy(self, state: PlanningState, distance: float) -> float:
        """Movement energy for a straight-line hop, using the planner's own
        movement-power authority so travel and redirect stay consistent."""
        if self.movement_cost_per_meter is not None:
            return distance * self.movement_cost_per_meter
        velocity = state.charger_velocity
        if velocity is None or velocity <= 0:
            velocity = self.fallback_charger_velocity
        return self._movement_power(state) * (distance / max(float(velocity), 1e-9))

    def _back_to_base_cost(self, state: PlanningState, position: tuple[float, float]) -> float:
        if state.base_position is None:
            return 0.0
        return self._movement_energy(state, float(dist(tuple(position), tuple(state.base_position))))

    def _base_recharge_phase(self, state: PlanningState, from_position: tuple[float, float],
                             sensor_energies, sensor_alive, rates, charger_energy,
                             current_time) -> dict:
        """Mirror of the live BaseRechargeEvent -> ChargerMoveEvent(base) ->
        BaseChargeEvent chain: fly to the base, then refill to max.

        Live authority: events.BaseRechargeEvent schedules a move to
        `charger.base_station_position` whose arrival event is BaseChargeEvent,
        and BaseChargeEvent sets `charger.energy = charger.max_energy` after
        `(max_energy - energy) / BASE_STATION_CHARGING_POWER` of elapsed time.
        Sensors keep draining throughout, and deaths are applied, because the
        heartbeat does not pause for the charger.
        """
        base = tuple(state.base_position) if state.base_position is not None else tuple(from_position)
        distance = float(dist(tuple(from_position), base))
        velocity = state.charger_velocity
        if velocity is None or velocity <= 0:
            velocity = self.fallback_charger_velocity
        travel_time = distance / max(float(velocity), 1e-9)
        sensor_energies, sensor_alive = self._apply_sensor_consumption(
            sensor_energies, sensor_alive, rates, travel_time)
        charger_energy = max(0.0, float(charger_energy) - self._movement_energy(state, distance))
        current_time = float(current_time) + travel_time

        base_power = self._base_station_charging_power(state)
        recharge_time = max(0.0, (float(state.charger_max_energy) - charger_energy) / base_power)
        sensor_energies, sensor_alive = self._apply_sensor_consumption(
            sensor_energies, sensor_alive, rates, recharge_time)
        current_time = float(current_time) + recharge_time
        return {
            "sensor_energies": sensor_energies, "sensor_alive": sensor_alive,
            "charger_energy": float(state.charger_max_energy),
            "charger_position": base, "current_time": current_time,
            "distance": distance, "travel_time": travel_time,
            "base_recharge_time": recharge_time,
            "recharge_amount": float(state.charger_max_energy) - charger_energy,
        }

    def _redirected_base_recharge_state(self, state: PlanningState, from_position, reason: str,
                                        sensor_energies=None, sensor_alive=None,
                                        charger_energy=None, current_time=None) -> PlanningState:
        rates = self._consumption_rates(state)
        phase = self._base_recharge_phase(
            state, from_position,
            state.sensor_energies.copy() if sensor_energies is None else sensor_energies,
            state.sensor_alive.copy() if sensor_alive is None else sensor_alive,
            rates,
            state.charger_energy if charger_energy is None else charger_energy,
            state.current_time if current_time is None else current_time)
        alive = np.logical_and(phase["sensor_alive"], phase["sensor_energies"] > 0.0)
        metadata = dict(state.metadata)
        metadata["last_transition"] = {
            "physics_model_version": "aligned_v1",
            "action_kind": "base_recharge_redirect",
            "redirect_reason": reason,
            "target_position": phase["charger_position"],
            "distance": phase["distance"], "last_distance": phase["distance"],
            "travel_time": phase["travel_time"], "last_travel_time": phase["travel_time"],
            "charging_time": 0.0, "last_charging_time": 0.0,
            "charged_amount": 0.0, "last_charged_amount": 0.0,
            "movement_cost": self._movement_energy(state, phase["distance"]),
            "charger_charging_cost": 0.0,
            "last_base_recharge_time": phase["base_recharge_time"],
            "base_recharge_amount": phase["recharge_amount"],
            "notes": ("mirrored_live_base_recharge",),
            "previous": dict(state.metadata.get("last_transition", {}) or {}),
        }
        metadata["physics_model_version"] = "aligned_v1"
        return PlanningState(
            current_time=float(phase["current_time"]), end_time=state.end_time,
            sensor_ids=tuple(state.sensor_ids),
            sensor_positions=np.array(state.sensor_positions, dtype=np.float64, copy=True),
            sensor_energies=np.array(phase["sensor_energies"], dtype=np.float64, copy=True),
            sensor_max_energies=np.array(state.sensor_max_energies, dtype=np.float64, copy=True),
            sensor_alive=np.array(alive, dtype=bool, copy=True),
            charger_id=state.charger_id, charger_position=phase["charger_position"],
            charger_energy=float(phase["charger_energy"]),
            charger_max_energy=state.charger_max_energy, base_position=state.base_position,
            charger_velocity=state.charger_velocity, charging_range=state.charging_range,
            charging_power=state.charging_power, charging_efficiency=state.charging_efficiency,
            sensor_consumption_rate=state.sensor_consumption_rate, metadata=metadata)

    def step(self, state: PlanningState, action: PlanningAction) -> PlanningState:
        target_position = tuple(action.target_position)
        if (self.mirror_live_base_recharge and action.target_kind != "base"
                and state.base_position is not None):
            # Live authority: AdvancedCharger.move_to returns -1, and
            # events.ChargerMoveEvent turns that into a BaseRechargeEvent from
            # the CURRENT position -- the trip to the target never happens.
            move_cost = self._movement_energy(
                state, float(dist(tuple(state.charger_position), target_position)))
            if (float(state.charger_energy)
                    < move_cost + self._back_to_base_cost(state, target_position)
                    and tuple(target_position) != tuple(state.base_position)):
                return self._redirected_base_recharge_state(
                    state, tuple(state.charger_position), "travel_unaffordable")
        travel = self._travel_phase(state, target_position)
        metadata_notes = travel["metadata_notes"]
        distance = travel["distance"]
        travel_time = travel["travel_time"]
        sensor_energies = travel["sensor_energies"]
        sensor_alive = travel["sensor_alive"]
        rates = travel["rates"]
        movement_energy = travel["movement_energy"]
        charger_energy = travel["charger_energy"]
        current_time = travel["current_time"]
        charged_amount = 0.0
        charger_charging_cost = 0.0
        charging_time = 0.0
        base_recharge_time = 0.0
        charge_distance = None

        if action.target_kind == "sensor" and action.target_index is not None:
            idx = int(action.target_index)
            in_range_indices = []
            if 0 <= idx < len(sensor_energies) and state.charging_power is not None and state.charging_power > 0:
                if self.charge_only_target:
                    candidate_indices = [idx]
                else:
                    candidate_indices = list(range(len(sensor_energies)))

                for candidate_idx in candidate_indices:
                    if not bool(sensor_alive[candidate_idx]):
                        continue
                    sensor_position = tuple(state.sensor_positions[candidate_idx])
                    candidate_distance = float(dist(target_position, sensor_position))
                    if candidate_idx == idx:
                        charge_distance = candidate_distance
                    if state.charging_range is None or candidate_distance <= float(state.charging_range):
                        in_range_indices.append((candidate_idx, candidate_distance))

            if in_range_indices and charger_energy > 0:
                charging_power = float(state.charging_power)
                if self.mirror_live_base_recharge and state.base_position is not None:
                    # Live authority: CorrectPositionCharger.charge() returns -1
                    # when energy < charging_energy_required + back_to_base_cost,
                    # and events.ChargeEvent turns that into a BaseRechargeEvent
                    # from the ARRIVAL position. No sensor is charged.
                    planned = []
                    for sensor_idx, sensor_distance in in_range_indices:
                        rate = (self._charging_rate_factor(state, sensor_distance)
                                * (charging_power / len(in_range_indices)))
                        deficit = max(0.0, float(state.sensor_max_energies[sensor_idx])
                                      - float(sensor_energies[sensor_idx]))
                        if rate > 0:
                            planned.append(deficit / rate)
                    required = (max(planned) if planned else 0.0) * charging_power
                    if charger_energy < required + self._back_to_base_cost(state, target_position):
                        return self._redirected_base_recharge_state(
                            state, target_position, "charging_unaffordable",
                            sensor_energies=sensor_energies, sensor_alive=sensor_alive,
                            charger_energy=charger_energy, current_time=current_time)
                separate_charging_power = charging_power / len(in_range_indices)
                planned_times = []
                for sensor_idx, sensor_distance in in_range_indices:
                    rate = self._charging_rate_factor(state, sensor_distance) * separate_charging_power
                    deficit = max(0.0, float(state.sensor_max_energies[sensor_idx]) - float(sensor_energies[sensor_idx]))
                    if rate > 0:
                        planned_times.append(deficit / rate)
                charging_time = max(planned_times) if planned_times else 0.0
                if self.fixed_charging_time is not None:
                    charging_time = self.fixed_charging_time
                    metadata_notes.append("used_fixed_charging_time_override")

                # Approximate event-queue heartbeat effects during the charging interval.
                sensor_energies, sensor_alive = self._apply_sensor_consumption(
                    sensor_energies,
                    sensor_alive,
                    rates,
                    charging_time,
                )
                current_time += charging_time

                requested_charger_energy = charging_time * charging_power
                charger_charging_cost = min(charger_energy, requested_charger_energy)
                energy_scale = (
                    0.0 if requested_charger_energy <= 0 else charger_charging_cost / requested_charger_energy
                )

                for sensor_idx, _ in in_range_indices:
                    if not bool(sensor_alive[sensor_idx]):
                        continue
                    deficit = max(0.0, float(state.sensor_max_energies[sensor_idx]) - float(sensor_energies[sensor_idx]))
                    delivered = deficit * energy_scale
                    sensor_energies[sensor_idx] = min(
                        float(state.sensor_max_energies[sensor_idx]),
                        sensor_energies[sensor_idx] + delivered,
                    )
                    charged_amount += delivered
                    sensor_alive[sensor_idx] = sensor_energies[sensor_idx] > 0.0
                charger_energy = max(0.0, charger_energy - charger_charging_cost)
            else:
                metadata_notes.append("no_chargeable_sensor_in_range")
                if self.idle_wait_time > 0.0:
                    sensor_energies, sensor_alive = self._apply_sensor_consumption(
                        sensor_energies,
                        sensor_alive,
                        rates,
                        self.idle_wait_time,
                    )
                    current_time += self.idle_wait_time
                    metadata_notes.append("applied_idle_wait_no_target")
        elif action.target_kind == "base":
            base_power = self._base_station_charging_power(state)
            base_recharge_time = max(0.0, (float(state.charger_max_energy) - charger_energy) / base_power)
            sensor_energies, sensor_alive = self._apply_sensor_consumption(
                sensor_energies,
                sensor_alive,
                rates,
                base_recharge_time,
            )
            current_time += base_recharge_time
            charger_energy = float(state.charger_max_energy)
            metadata_notes.append("base_action_recharged_to_max_with_time")
        else:
            metadata_notes.append(f"unknown_action_kind:{action.target_kind}")

        sensor_alive = np.logical_and(sensor_alive, sensor_energies > 0.0)

        previous_debug = dict(state.metadata.get("last_transition", {}) or {})
        metadata = dict(state.metadata)
        last_action = {
            "charger_id": action.charger_id,
            "target_kind": action.target_kind,
            "target_id": action.target_id,
            "target_index": action.target_index,
            "target_position": target_position,
        }
        metadata["last_transition"] = {
            "physics_model_version": "aligned_v1",
            "last_action": last_action,
            "action_kind": action.target_kind,
            "target_id": action.target_id,
            "target_index": action.target_index,
            "target_position": target_position,
            "distance": distance,
            "last_distance": distance,
            "charge_distance": charge_distance if action.target_kind == "sensor" else None,
            "travel_time": travel_time,
            "last_travel_time": travel_time,
            "charging_time": charging_time,
            "last_charging_time": charging_time,
            "charged_amount": charged_amount,
            "last_charged_amount": charged_amount,
            "movement_cost": movement_energy,
            "last_movement_energy": movement_energy,
            "charger_charging_cost": charger_charging_cost,
            "last_base_recharge_time": base_recharge_time,
            "notes": tuple(metadata_notes),
            "previous": previous_debug,
        }
        metadata["physics_model_version"] = "aligned_v1"

        return PlanningState(
            current_time=float(current_time),
            end_time=state.end_time,
            sensor_ids=tuple(state.sensor_ids),
            sensor_positions=np.array(state.sensor_positions, dtype=np.float64, copy=True),
            sensor_energies=np.array(sensor_energies, dtype=np.float64, copy=True),
            sensor_max_energies=np.array(state.sensor_max_energies, dtype=np.float64, copy=True),
            sensor_alive=np.array(sensor_alive, dtype=bool, copy=True),
            charger_id=state.charger_id,
            charger_position=target_position,
            charger_energy=float(charger_energy),
            charger_max_energy=state.charger_max_energy,
            base_position=state.base_position,
            charger_velocity=state.charger_velocity,
            charging_range=state.charging_range,
            charging_power=state.charging_power,
            charging_efficiency=state.charging_efficiency,
            sensor_consumption_rate=state.sensor_consumption_rate,
            metadata=metadata,
        )

    def is_terminal(self, state: PlanningState) -> bool:
        if state.current_time >= state.end_time:
            return True
        if int(np.count_nonzero(state.sensor_alive)) == 0:
            return True
        if state.charger_energy <= 0:
            return True
        return len(self.legal_actions(state)) == 0







    def evaluate_components(self, state: PlanningState) -> dict[str, float]:
        sensor_count = max(1, len(state.sensor_ids))
        alive_count = int(np.count_nonzero(state.sensor_alive))
        alive_ratio = alive_count / sensor_count

        max_energies = np.maximum(state.sensor_max_energies, 1e-9)
        energy_ratios = np.clip(state.sensor_energies / max_energies, 0.0, 1.0)
        avg_energy_ratio = float(np.mean(energy_ratios)) if len(energy_ratios) else 0.0

        alive_energy_ratios = energy_ratios[state.sensor_alive]
        min_energy_ratio = float(np.min(alive_energy_ratios)) if len(alive_energy_ratios) else 0.0
        low_energy_ratio = 0.0
        if len(alive_energy_ratios):
            low_energy_ratio = float(np.mean(alive_energy_ratios <= self.low_energy_threshold_ratio))

        charger_energy_ratio = 0.0
        if state.charger_max_energy > 0:
            charger_energy_ratio = float(np.clip(state.charger_energy / state.charger_max_energy, 0.0, 1.0))

        dead_ratio = 1.0 - alive_ratio
        time_ratio = 0.0
        if state.end_time > 0:
            time_ratio = float(np.clip(state.current_time / state.end_time, 0.0, 1.0))

        transition = state.metadata.get("last_transition", {}) or {}
        last_distance = float(transition.get("last_distance", 0.0) or 0.0)
        last_distance_norm = last_distance / self.distance_normalizer
        last_travel_time = float(transition.get("last_travel_time", 0.0) or 0.0)
        last_charging_time = float(transition.get("last_charging_time", 0.0) or 0.0)
        last_base_recharge_time = float(transition.get("last_base_recharge_time", 0.0) or 0.0)
        last_total_action_time = last_travel_time + last_charging_time + last_base_recharge_time
        last_travel_time_norm = last_travel_time / self.time_normalizer
        last_charging_time_norm = last_charging_time / self.time_normalizer
        last_total_action_time_norm = last_total_action_time / self.time_normalizer
        rates = self._consumption_rates(state)
        metadata_rates = state.metadata.get("sensor_consumption_rates", ())
        consumption_rate_missing = not (
            len(metadata_rates) == len(state.sensor_ids) or state.sensor_consumption_rate is not None
        )
        alive_mask = np.array(state.sensor_alive, dtype=bool, copy=False)
        alive_energies = np.array(state.sensor_energies, dtype=np.float64, copy=False)[alive_mask]
        alive_rates = rates[alive_mask] if len(rates) == len(state.sensor_ids) else np.zeros(alive_count)
        if alive_count:
            time_to_death = np.full(alive_count, np.inf, dtype=np.float64)
            positive_rate = alive_rates > 0.0
            time_to_death[positive_rate] = alive_energies[positive_rate] / alive_rates[positive_rate]
            finite_ttd = time_to_death[np.isfinite(time_to_death)]
            if len(finite_ttd):
                min_time_to_death = float(np.min(finite_ttd))
                mean_time_to_death = float(np.mean(finite_ttd))
            else:
                min_time_to_death = float("inf")
                mean_time_to_death = float("inf")
            urgent_sensor_ratio = float(np.mean(time_to_death <= self.urgent_ttd_threshold))
            critical_sensor_ratio = float(np.mean(time_to_death <= self.critical_ttd_threshold))
            deadline_violations = time_to_death <= last_total_action_time
            deadline_violation_count = int(np.count_nonzero(deadline_violations))
            deadline_violation_ratio = float(deadline_violation_count / alive_count)
        else:
            min_time_to_death = 0.0
            mean_time_to_death = 0.0
            urgent_sensor_ratio = 0.0
            critical_sensor_ratio = 0.0
            deadline_violation_count = 0
            deadline_violation_ratio = 0.0

        min_ttd_norm = 1.0 if np.isinf(min_time_to_death) else min(min_time_to_death / self.ttd_normalizer, 1.0)
        mean_ttd_norm = (
            1.0 if np.isinf(mean_time_to_death) else min(mean_time_to_death / self.ttd_normalizer, 1.0)
        )

        final_value = (
            self.weight_alive_ratio * alive_ratio
            + self.weight_avg_energy_ratio * avg_energy_ratio
            + self.weight_min_energy_ratio * min_energy_ratio
            + self.weight_charger_energy_ratio * charger_energy_ratio
            + self.weight_min_ttd * min_ttd_norm
            + self.weight_mean_ttd * mean_ttd_norm
            - self.weight_low_energy_penalty * low_energy_ratio
            - self.weight_dead_ratio * dead_ratio
            - self.weight_time_ratio * time_ratio
            - self.weight_last_distance * last_distance_norm
            - self.weight_last_travel_time * last_travel_time_norm
            - self.weight_last_charging_time * last_charging_time_norm
            - self.weight_last_total_action_time * last_total_action_time_norm
            - self.weight_urgent_sensor_ratio * urgent_sensor_ratio
            - self.weight_critical_sensor_ratio * critical_sensor_ratio
            - self.weight_deadline_violation * deadline_violation_ratio
        )
        return {
            "alive_ratio": float(alive_ratio),
            "avg_energy_ratio": float(avg_energy_ratio),
            "min_energy_ratio": float(min_energy_ratio),
            "low_energy_ratio": float(low_energy_ratio),
            "dead_ratio": float(dead_ratio),
            "charger_energy_ratio": float(charger_energy_ratio),
            "time_ratio": float(time_ratio),
            "last_distance_norm": float(last_distance_norm),
            "last_travel_time": float(last_travel_time),
            "last_charging_time": float(last_charging_time),
            "last_base_recharge_time": float(last_base_recharge_time),
            "last_total_action_time": float(last_total_action_time),
            "last_travel_time_norm": float(last_travel_time_norm),
            "last_charging_time_norm": float(last_charging_time_norm),
            "last_total_action_time_norm": float(last_total_action_time_norm),
            "min_time_to_death": float(min_time_to_death),
            "mean_time_to_death": float(mean_time_to_death),
            "min_ttd_norm": float(min_ttd_norm),
            "mean_ttd_norm": float(mean_ttd_norm),
            "urgent_sensor_ratio": float(urgent_sensor_ratio),
            "critical_sensor_ratio": float(critical_sensor_ratio),
            "deadline_violation_count": float(deadline_violation_count),
            "deadline_violation_ratio": float(deadline_violation_ratio),
            "consumption_rate_missing": float(consumption_rate_missing),
            "final_value": float(final_value),
        }

    def evaluate(self, state: PlanningState) -> float:
        return self.evaluate_components(state)["final_value"]
