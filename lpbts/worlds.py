"""Evaluation worlds used in the paper (stored, content-hashed scenarios).

``generate_world(seed, ...)`` realizes one scenario with the UNIFORM_XY_V1
generator (uniform sensor coordinates, energies uniform in [0.2, 1.0] x
max_energy, base station and charger start at the field centre). The world
is sealed with a SHA-256 of its canonical JSON, and every method evaluated on
it receives byte-identical physics.

``CENTRAL`` is the paper's central setting. The paper's sealed confirmatory
bank is ``generate_bank(seed_base=600, worlds=30,
id_prefix="final_bank-central-confirmatory")``. Its stored reference world 3
(seed 603) has scenario_sha256 ``9d58858cc642...`` (``tests/test_release.py``).
Seed regeneration can differ in the last floating-point digits across platforms;
load the sealed world bytes when byte-identical physics is required.
Evaluation uses a 30,000 s horizon.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from benchmark_scenarios import load_scenario, seal_scenario, uniform_xy_v1_profile, validate_scenario
from chargers import CorrectPositionCharger
from data_logger import CorrectSensorDataLogger, MultiDataLogger
from events import HeartbeatEvent, MoveToChargeEvent
from formulas import UAVChargingLossFromPaper, UAVMovingCostFromPaper
from simulator import Simulator

HORIZON = 30000.0
HEARTBEAT_INTERVAL = 1.0

CENTRAL = {
    "field_dimensions": [1000.0, 1000.0], "sensor_count": 250, "max_energy": 150.0,
    "consumption_rate": 0.00375, "charger_count": 1, "charger_speed": 5.0,
    "charging_radius": 30.0, "charging_power": 10.0, "charging_efficiency": 0.9,
    "charger_capacity": 10000.0, "base_power": 50.0, "deployment": "UNIFORM_XY_V1",
}


def generate_world(seed: int, scenario_id: str, physics: Mapping[str, Any] = CENTRAL) -> dict:
    """One sealed world for the given physics (defaults to the central setting)."""
    p = {**CENTRAL, **dict(physics)}
    w = uniform_xy_v1_profile(
        scenario_id=scenario_id, scenario_generation_seed=int(seed),
        sensor_count=int(p["sensor_count"]),
        width=float(p["field_dimensions"][0]), height=float(p["field_dimensions"][1]),
        max_energy=float(p["max_energy"]), base_consumption_rate=float(p["consumption_rate"]))
    c = w["chargers"][0]
    c["velocity"] = p["charger_speed"]; c["charging_range"] = p["charging_radius"]
    c["charging_power"] = p["charging_power"]; c["charging_efficiency"] = p["charging_efficiency"]
    c["capacity"] = p["charger_capacity"]; c["initial_energy"] = p["charger_capacity"]
    w = seal_scenario(w)
    validate_scenario(w)
    return w


def generate_bank(seed_base: int, worlds: int, id_prefix: str,
                  physics: Mapping[str, Any] = CENTRAL) -> dict:
    """A bank of ``worlds`` sealed worlds with seeds ``seed_base .. seed_base+worlds-1``."""
    out, seen = [], set()
    for k in range(int(worlds)):
        w = generate_world(seed_base + k, f"{id_prefix}-{k}", physics)
        if w["scenario_sha256"] in seen:
            raise ValueError(f"scenario SHA collision at world {k}")
        seen.add(w["scenario_sha256"])
        out.append(w)
    payload = {"schema_version": "lpbts_world_bank_v1", "seed_base": int(seed_base),
               "seeds": list(range(seed_base, seed_base + int(worlds))),
               "physics": {**CENTRAL, **dict(physics)}, "worlds": out}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["bank_sha256"] = hashlib.sha256(blob).hexdigest()
    return payload


def build_world_simulator(snapshot: Mapping[str, Any], strategy_cls, strategy_kwargs: Mapping[str, Any],
                          *, horizon: float = HORIZON) -> Simulator:
    """Construct the evaluation simulator from the sealed world only.

    No energy capping, no charging-power substitution and no charger-energy
    inflation: a method cannot change the physics through its own builder.
    """
    world = load_scenario(dict(snapshot))
    spec = snapshot["chargers"][0]
    logger = MultiDataLogger(charger_ids=[0], logger_cls=CorrectSensorDataLogger)
    charger = CorrectPositionCharger(
        0, tuple(spec["initial_position"]), spec["capacity"],
        UAVChargingLossFromPaper(), UAVMovingCostFromPaper(), logger,
    )
    charger.set_velocity(spec["velocity"])
    charger.set_charging_range(spec["charging_range"])
    charger.set_charging_power(spec["charging_power"])
    charger.set_charging_efficiency(spec["charging_efficiency"])
    charger.base_station_position = tuple(snapshot["base"]["position"])
    simulator = Simulator(
        end_time=horizon, charger=charger, sensors=world.sensors,
        route_strategy=strategy_cls, strategy_kwargs=dict(strategy_kwargs),
        max_level=world.max_level, data_logger=logger,
    )
    simulator.schedule_event(MoveToChargeEvent(0.0, charger))
    simulator.schedule_event(HeartbeatEvent(0.0, HEARTBEAT_INTERVAL))
    return simulator


def physical_fingerprint(simulator: Simulator, snapshot: Mapping[str, Any], *, horizon: float) -> str:
    """SHA-256 of the physics-owned initial state (nothing policy-owned)."""
    charger = simulator.charger
    sensors = [
        {"id": int(s.get_id()), "position": [float(x) for x in s.get_position()],
         "energy": float(s.get_energy()), "max_energy": float(s.get_max_energy()),
         "rate": float(s.get_base_consumption_rate()), "alive": bool(s.is_alive())}
        for s in sorted(simulator.sensors, key=lambda s: s.get_id())
    ]
    payload = {
        "scenario_sha256": snapshot["scenario_sha256"],
        "field_dimensions": [float(x) for x in snapshot["field"]["dimensions"]],
        "base_position": [float(x) for x in snapshot["base"]["position"]],
        "base_recharge_power": float(snapshot["base"]["recharge_power"]),
        "horizon": float(horizon),
        "heartbeat_interval": HEARTBEAT_INTERVAL,
        "sensor_count": len(sensors),
        "sensors": sensors,
        "charger": {
            "position": [float(x) for x in charger.get_position()],
            "energy": float(charger.energy),
            "max_energy": float(charger.max_energy),
            "velocity": float(charger.get_velocity()),
            "charging_range": float(charger.get_charging_range()),
            "charging_power": float(charger.get_charging_power()),
            "charging_efficiency": float(charger.get_charging_efficiency()),
            "base_station_position": [float(x) for x in charger.base_station_position],
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    return hashlib.sha256(blob).hexdigest()
