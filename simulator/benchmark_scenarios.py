"""Immutable, content-hashed evaluation worlds.

A world stores every realized quantity literally (sensor coordinates, initial
energies, rates, MST routing topology, workload phases, charger physics), so
every method evaluated on it receives byte-identical physics. ``scenario_sha256``
is the SHA-256 of its canonical JSON.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensors import CorrectPositionSensor
from topology import Topology

SCHEMA_VERSION = "immutable_benchmark_scenario_v1"
UNIFORM_XY_V1 = "UNIFORM_XY_V1"


def _finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("scenario canonical JSON rejects non-finite floats")
    if isinstance(value, dict):
        for item in value.values(): _finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value: _finite(item)


def canonical_bytes(value: Any) -> bytes:
    """Stable semantic JSON: sorted keys, compact whitespace, IEEE float repr."""
    _finite(value)
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def scenario_semantic_payload(snapshot: dict) -> dict:
    payload = dict(snapshot)
    payload.pop("scenario_sha256", None)
    return payload


def scenario_sha256(snapshot: dict) -> str:
    return hashlib.sha256(canonical_bytes(scenario_semantic_payload(snapshot))).hexdigest()


def seal_scenario(snapshot: dict) -> dict:
    sealed = scenario_semantic_payload(snapshot)
    sealed["scenario_sha256"] = scenario_sha256(sealed)
    return sealed


def validate_scenario(snapshot: dict) -> None:
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported immutable benchmark scenario schema")
    if not snapshot.get("scenario_id"):
        raise ValueError("scenario_id is required")
    if snapshot.get("scenario_sha256") != scenario_sha256(snapshot):
        raise ValueError("scenario SHA256 mismatch")
    fields = ("field", "base", "chargers", "sensors", "communication", "workload",
              "common_environment_physics", "generator_provenance")
    if any(key not in snapshot for key in fields):
        raise ValueError("scenario is missing required realized-state fields")


def _sensor(row: dict) -> CorrectPositionSensor:
    sensor = CorrectPositionSensor(int(row["sensor_id"]), float(row["initial_energy"]),
                                   float(row["max_energy"]), tuple(row["position"]))
    sensor.set_base_consumption_rate(float(row["base_consumption_rate"]))
    sensor.set_data_sensing_size(float(row["data_sensing_size"]))
    sensor.set_sensing_cost(float(row["sensing_cost"]))
    sensor.set_data_transmission_cost(float(row["data_transmission_cost"]))
    sensor.set_alive(bool(row["alive"]))
    sensor.set_parent(row.get("parent_id")); sensor.set_level(row.get("level"))
    return sensor


def uniform_xy_v1_profile(*, scenario_id: str, scenario_generation_seed: int,
                          sensor_count: int = 8, width: float = 100.0,
                          height: float = 100.0, max_energy: float = 100.0,
                          base_consumption_rate: float = 0.01) -> dict:
    """Build a small explicit profile with independent coordinate/attribute RNGs.

    Coordinates are continuous float64 samples from half-open ``[0,width)`` and
    ``[0,height)`` intervals. Base and charger locations do not affect them.
    """
    if sensor_count <= 0 or width <= 0 or height <= 0:
        raise ValueError("positive sensor count and field dimensions required")
    seed = int(scenario_generation_seed)
    coord_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    attribute_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    phase_rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    positions = coord_rng.uniform([0.0, 0.0], [float(width), float(height)], size=(sensor_count, 2))
    energies = attribute_rng.uniform(0.2 * max_energy, max_energy, size=sensor_count)
    base_position = [float(width) / 2.0, float(height) / 2.0]
    rows = [{"sensor_id": i, "position": [float(v) for v in positions[i]],
             "initial_energy": float(energies[i]), "max_energy": float(max_energy),
             "base_consumption_rate": float(base_consumption_rate), "data_sensing_size": 1.0,
             "sensing_cost": 0.1, "data_transmission_cost": 1e-4, "alive": True,
             "parent_id": None, "level": None} for i in range(sensor_count)]
    sensors = [_sensor(row) for row in rows]
    comm_range = max(float(width), float(height)) * 2.0
    topology = Topology(sensors, base_station_pos=tuple(base_position), comm_range=comm_range)
    topology.build_mst_tree_topology()
    for row, sensor in zip(rows, sensors):
        row["parent_id"], row["level"] = sensor.get_parent_id(), sensor.get_level()
    edges = [[left, right] for left, right in sorted(topology.mst.edges(), key=lambda pair: (str(pair[0]), str(pair[1])))]
    sensing_interval = 10.0
    snapshot = {
        "schema_version": SCHEMA_VERSION, "scenario_id": str(scenario_id),
        "field": {"dimensions": [float(width), float(height)], "coordinate_convention": "continuous_xy_half_open_[0,L)"},
        "base": {"position": base_position, "recharge_power": 50.0},
        "chargers": [{"charger_id": 0, "initial_position": base_position, "initial_energy": 10000.0,
                      "capacity": 10000.0, "velocity": 5.0, "charging_range": 30.0,
                      "charging_power": 10.0, "charging_efficiency": 0.9,
                      "charging_law_id": "uav_charging_loss_from_paper_v1", "movement_rule_id": "uav_moving_cost_from_paper_v1"}],
        "sensors": rows,
        "communication": {"range": comm_range, "topology_rule": "realized_mst_v1", "mst_edges": edges},
        "workload": {"heartbeat_seconds": 1.0, "sensor_sensing_enabled": True,
                     "sensor_sensing_interval": sensing_interval,
                     "sensing_phases": [float(x) for x in phase_rng.uniform(0.0, sensing_interval, sensor_count)],
                     "data_forwarding_enabled": True, "data_forwarding_interval": 10.0},
        "common_environment_physics": {"charging_recipient_rule": "all_alive_in_range_v1",
            "movement_rule": "uav_moving_cost_from_paper_v1", "recharge_rule": "base_station_constant_power_v1",
            "charging_law": "uav_charging_loss_from_paper_v1"},
        "generator_provenance": {"generator_name": UNIFORM_XY_V1, "generator_version": "v1",
            "generation_seed": seed, "coordinate_rng": "numpy.PCG64/SeedSequence(seed,1)",
            "attribute_rng": "numpy.PCG64/SeedSequence(seed,2)",
            "dynamic_seed": int(np.random.SeedSequence([seed, 3]).generate_state(1)[0])},
    }
    return seal_scenario(snapshot)


@dataclass
class LoadedScenario:
    snapshot: dict
    sensors: list[CorrectPositionSensor]
    max_level: int


def load_scenario(snapshot: dict) -> LoadedScenario:
    """Recreate the common correct-position initial world from sealed bytes."""
    validate_scenario(snapshot)
    sensors = [_sensor(row) for row in snapshot["sensors"]]
    return LoadedScenario(snapshot=snapshot, sensors=sensors,
                          max_level=max((int(s.get_level() or 0) for s in sensors), default=0))
