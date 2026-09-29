"""Planning state extracted from the live simulator.

``StateAdapter.extract_state`` snapshots positions, energies, alive flags,
charger pose/energy/physics and each sensor's *effective* consumption rate
(base rate plus the amortised sensing and data-forwarding costs of its
routing-tree load) into an immutable ``PlanningState``.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np


@dataclass(frozen=True)
class PlanningState:
    current_time: float
    end_time: float
    sensor_ids: tuple[int, ...]
    sensor_positions: np.ndarray
    sensor_energies: np.ndarray
    sensor_max_energies: np.ndarray
    sensor_alive: np.ndarray
    charger_id: Union[int, str]
    charger_position: tuple[float, float]
    charger_energy: float
    charger_max_energy: float
    base_position: Optional[tuple[float, float]]
    charger_velocity: Optional[float]
    charging_range: Optional[float]
    charging_power: Optional[float]
    charging_efficiency: Optional[float]
    sensor_consumption_rate: Optional[float]
    metadata: dict[str, Any] = field(default_factory=dict)


class StateAdapter:
    def __init__(self, simulator):
        self.simulator = simulator

    def _call_optional(self, obj, method_name):
        method = getattr(obj, method_name, None)
        if method is None:
            return None, method_name
        try:
            return method(), None
        except Exception as exc:
            return None, f"{method_name}: {exc}"

    def _attr_optional(self, obj, attr_name):
        if not hasattr(obj, attr_name):
            return None, attr_name
        try:
            return getattr(obj, attr_name), None
        except Exception as exc:
            return None, f"{attr_name}: {exc}"

    def _position_tuple(self, value, missing, name):
        if value is None:
            missing.append(name)
            return None
        try:
            return (float(value[0]), float(value[1]))
        except Exception as exc:
            missing.append(f"{name}: {exc}")
            return None

    def _sensor_max_energy(self, sensor, missing):
        value, miss = self._call_optional(sensor, "get_max_energy")
        if miss is None:
            return value
        value, miss_attr = self._attr_optional(sensor, "max_energy")
        if miss_attr is None:
            return value
        value, miss_attr = self._attr_optional(sensor, "_max_energy")
        if miss_attr is None:
            return value
        missing.append(f"sensor[{getattr(sensor, '_id', '?')}].max_energy")
        return np.nan

    def _config_optional(self, key, default=None):
        try:
            import config

            return getattr(config, key, default)
        except Exception:
            return default

    def extract_state(self, charger, sensors) -> PlanningState:
        missing = []

        base_position = getattr(self.simulator, "base_station_position", None)
        if base_position is None:
            base_position = getattr(charger, "base_station_position", None)
        base_position = self._position_tuple(base_position, missing, "base_position")

        charger_id = getattr(charger, "charger_id", repr(charger))
        charger_position = self._position_tuple(
            charger.get_position(),
            missing,
            "charger_position",
        )
        if charger_position is None:
            charger_position = (0.0, 0.0)

        charger_energy, miss = self._attr_optional(charger, "energy")
        if miss is not None:
            missing.append(f"charger.{miss}")
            charger_energy = np.nan

        charger_max_energy, miss = self._attr_optional(charger, "max_energy")
        if miss is not None:
            missing.append(f"charger.{miss}")
            charger_max_energy = np.nan

        charger_velocity, miss = self._call_optional(charger, "get_velocity")
        if miss is not None:
            missing.append(f"charger.{miss}")

        charging_range, miss = self._call_optional(charger, "get_charging_range")
        if miss is not None:
            missing.append(f"charger.{miss}")

        charging_power, miss = self._call_optional(charger, "get_charging_power")
        if miss is not None:
            missing.append(f"charger.{miss}")

        charging_efficiency, miss = self._call_optional(charger, "get_charging_efficiency")
        if miss is not None:
            missing.append(f"charger.{miss}")

        movement_power = None
        movement_formula = getattr(charger, "movement_cost_formula", None)
        if movement_formula is not None and charger_velocity is not None:
            try:
                movement_power = float(movement_formula.calculate_movement_power(charger_velocity))
            except Exception as exc:
                missing.append(f"charger.movement_cost_formula.calculate_movement_power: {exc}")

        sensor_ids = []
        sensor_positions = []
        sensor_energies = []
        sensor_max_energies = []
        sensor_alive = []
        consumption_rates = []
        sensor_parent_ids = []
        sensor_sensing_sizes = []
        sensor_transmission_costs = []

        for sensor in sensors:
            sensor_id, miss = self._call_optional(sensor, "get_id")
            if miss is not None:
                sensor_id = getattr(sensor, "_id", len(sensor_ids))
                missing.append(f"sensor[{sensor_id}].{miss}")
            sensor_ids.append(int(sensor_id))

            position, miss = self._call_optional(sensor, "get_position")
            if miss is not None:
                missing.append(f"sensor[{sensor_id}].{miss}")
                sensor_positions.append((np.nan, np.nan))
            else:
                parsed_position = self._position_tuple(
                    position,
                    missing,
                    f"sensor[{sensor_id}].position",
                )
                sensor_positions.append(parsed_position if parsed_position is not None else (np.nan, np.nan))

            energy, miss = self._call_optional(sensor, "get_energy")
            if miss is not None:
                missing.append(f"sensor[{sensor_id}].{miss}")
                energy = np.nan
            sensor_energies.append(float(energy))

            sensor_max_energies.append(float(self._sensor_max_energy(sensor, missing)))

            alive, miss = self._call_optional(sensor, "is_alive")
            if miss is not None:
                missing.append(f"sensor[{sensor_id}].{miss}")
                alive = False
            sensor_alive.append(bool(alive))

            consumption_rate, miss = self._call_optional(sensor, "get_base_consumption_rate")
            if miss is None:
                consumption_rates.append(float(consumption_rate))
            else:
                missing.append(f"sensor[{sensor_id}].{miss}")
                consumption_rates.append(0.0)

            parent_id, miss = self._call_optional(sensor, "get_parent_id")
            sensor_parent_ids.append(int(parent_id) if miss is None and parent_id is not None else -1)

            sensing_size, miss = self._call_optional(sensor, "get_data_sensing_size")
            sensor_sensing_sizes.append(float(sensing_size) if miss is None and sensing_size is not None else 0.0)

            transmission_cost, miss = self._call_optional(sensor, "get_data_transmission_cost")
            sensor_transmission_costs.append(
                float(transmission_cost) if miss is None and transmission_cost is not None else 0.0
            )

        # Fold in the periodic sensing and multi-hop data-forwarding energy costs
        # (events.py: SensorSensingEvent, DataForwardingEvent) as an amortized addition
        # to each sensor's base consumption rate. The real simulator drains these on
        # fixed cadences independent of the base rate; step()'s transition model only
        # ever applied the base rate, which made every planned trajectory systematically
        # optimistic about how long sensors survive. Both costs are deterministic given
        # config + topology, so amortizing them (cost / interval) instead of predicting
        # them is exact in expectation and exact in the long run, though it does not
        # reproduce the exact instant a discrete sensing/forwarding event fires.
        enable_sensing = bool(self._config_optional("ENABLE_SENSOR_SENSING", False))
        enable_forwarding = bool(self._config_optional("ENABLE_DATA_FORWARDING", False))
        sensing_interval = float(self._config_optional("SENSOR_SENSING_INTERVAL", 0.0) or 0.0)
        forwarding_interval = float(self._config_optional("DATA_FORWARDING_INTERVAL", 0.0) or 0.0)
        sensing_cost = float(self._config_optional("SENSOR_SENSING_COST", 0.0) or 0.0)

        id_to_index = {sid: idx for idx, sid in enumerate(sensor_ids)}
        children_of = {sid: [] for sid in sensor_ids}
        for idx, sid in enumerate(sensor_ids):
            pid = sensor_parent_ids[idx]
            if pid != -1 and pid in children_of:
                children_of[pid].append(sid)

        subtree_size_memo: dict[int, int] = {}

        def _alive_subtree_size(sid: int) -> int:
            if sid in subtree_size_memo:
                return subtree_size_memo[sid]
            idx = id_to_index.get(sid)
            if idx is None or not sensor_alive[idx]:
                subtree_size_memo[sid] = 0
                return 0
            total = 0
            for child_sid in children_of.get(sid, []):
                child_idx = id_to_index.get(child_sid)
                if child_idx is None or not sensor_alive[child_idx]:
                    # A dead relay node cannot forward anything, including whatever
                    # its own subtree still has queued, so it (and its descendants)
                    # contribute nothing to this alive ancestor's forwarding load.
                    continue
                total += 1 + _alive_subtree_size(child_sid)
            subtree_size_memo[sid] = total
            return total

        def _finite_position(pos) -> Optional[tuple[float, float]]:
            if pos is None or any(not math.isfinite(v) for v in pos):
                return None
            return pos

        for idx, sid in enumerate(sensor_ids):
            if not sensor_alive[idx]:
                continue
            extra_rate = 0.0
            if enable_sensing and sensing_interval > 0:
                extra_rate += sensing_cost / sensing_interval
            if enable_forwarding and forwarding_interval > 0:
                my_pos = _finite_position(sensor_positions[idx])
                pid = sensor_parent_ids[idx]
                if pid != -1 and pid in id_to_index:
                    hop_target = _finite_position(sensor_positions[id_to_index[pid]])
                else:
                    hop_target = _finite_position(base_position) if base_position is not None else None
                if my_pos is not None and hop_target is not None:
                    hop_distance = math.dist(my_pos, hop_target)
                    packets = (_alive_subtree_size(sid) + 1) * sensor_sensing_sizes[idx]
                    extra_rate += packets * sensor_transmission_costs[idx] * (hop_distance ** 2) / forwarding_interval
            consumption_rates[idx] += extra_rate

        sensor_consumption_rate = None
        if consumption_rates:
            first_rate = consumption_rates[0]
            if all(abs(rate - first_rate) <= 1e-12 for rate in consumption_rates):
                sensor_consumption_rate = first_rate

        metadata = {
            "missing_fields": tuple(missing),
            "sensor_consumption_rates": tuple(consumption_rates),
            "movement_power": movement_power,
            "movement_power_model": type(movement_formula).__name__ if movement_formula is not None else None,
            "base_station_charging_power": self._config_optional("BASE_STATION_CHARGING_POWER", None),
            "charging_loss_model": type(getattr(charger, "charging_loss_formula", None)).__name__
            if getattr(charger, "charging_loss_formula", None) is not None
            else None,
            "charging_lambda": self._config_optional("UAV_CHARGING_LAMBDA", 36.0),
            "charging_beta": self._config_optional("UAV_CHARGING_BETA", 30.0),
        }

        return PlanningState(
            current_time=float(getattr(self.simulator, "current_time", np.nan)),
            end_time=float(getattr(self.simulator, "end_time", np.nan)),
            sensor_ids=tuple(sensor_ids),
            sensor_positions=np.array(sensor_positions, dtype=np.float64, copy=True),
            sensor_energies=np.array(sensor_energies, dtype=np.float64, copy=True),
            sensor_max_energies=np.array(sensor_max_energies, dtype=np.float64, copy=True),
            sensor_alive=np.array(sensor_alive, dtype=bool, copy=True),
            charger_id=charger_id,
            charger_position=charger_position,
            charger_energy=float(charger_energy),
            charger_max_energy=float(charger_max_energy),
            base_position=base_position,
            charger_velocity=None if charger_velocity is None else float(charger_velocity),
            charging_range=None if charging_range is None else float(charging_range),
            charging_power=None if charging_power is None else float(charging_power),
            charging_efficiency=None if charging_efficiency is None else float(charging_efficiency),
            sensor_consumption_rate=sensor_consumption_rate,
            metadata=metadata,
        )
