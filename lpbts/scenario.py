"""Seed-generated training scenario and simulator construction.

``resolved_exp_for(n, rate, seed, horizon)`` fully specifies one scenario:
``n`` sensors in a 1000 m x 1000 m field, initial energies uniform in
[0.2, 1.0] x 150 J, base consumption ``rate`` J/s, one charger starting at the
central base station, 30 m charging radius. Sensor positions follow the
power-law layout generator in ``simulator/map/make_map.py``. The layout is a
deterministic function of the seed.

All training data in the paper (teacher corpus, self-play) were generated on
this construction with n=250, rate=0.00375 and a 20,000 s horizon.
"""
from __future__ import annotations

import random

import numpy as np

import config
from chargers import CorrectPositionCharger
from data_logger import CorrectSensorDataLogger, MultiDataLogger
from events import DataForwardingEvent, HeartbeatEvent, MoveToChargeEvent, SensorSensingEvent
from formulas import UAVChargingLossFromPaper, UAVMovingCostFromPaper
from map import make_map
from sensors import CorrectPositionSensor
from simulator import Simulator
from topology import Topology

SCALE = 250
RATE = 0.00375
HORIZON = 20000.0

# Module-level config attributes that the formula objects and the event loop
# read at runtime; every episode writes the scenario's values into them.
_CONFIG_OVERRIDE_KEYS = (
    "SPACE_LENGTH", "SENSOR_NUM", "SENSOR_BASE_CONSUMPTION_RATE", "SENSOR_BATTERY_SIZE",
    "SENSOR_SENSING_SIZE", "SENSOR_DATA_PACKET_SIZE", "SENSOR_SENSING_COST",
    "SENSOR_DATA_TRANSMISSION_COST", "SENSOR_COMMUNICATION_RANGE", "ENABLE_SENSOR_SENSING",
    "SENSOR_SENSING_INTERVAL", "ENABLE_DATA_FORWARDING", "DATA_FORWARDING_INTERVAL",
    "UAV_MAX_ENERGY", "UAV_VELOCITY", "UAV_CHARGING_RANGE", "UAV_CHARGING_POWER",
    "UAV_CHARGING_EFFICIENCY", "UAV_MOVEMENT_POWER", "UAV_CHARGING_LAMBDA", "UAV_CHARGING_BETA",
    "UAV_COMMUNICATION_RADIUS", "UAV_HEIGHT", "BASE_STATION_CHARGING_POWER", "CHARGER_NUM",
    "CHARGER_INIT_POSITIONS", "IDLE_INTERVAL", "CHARGER_DENSITY_GRID_SIZE", "TARGET_NUM",
    "TARGET_COVERAGE_RADIUS",
)


def _charger_init_positions(charger_num, space_length, base_station_position):
    """Deterministic start positions: the lattice points closest to the base."""
    charger_num = max(0, int(charger_num))
    if charger_num <= 0:
        return []
    cx, cy = float(base_station_position[0]), float(base_station_position[1])
    grid_size = int(np.ceil(np.sqrt(charger_num)))
    margin = float(space_length) / float(grid_size + 1)
    coords = np.linspace(margin, float(space_length) - margin, grid_size)
    candidates = []
    for x in coords:
        for y in coords:
            angle = np.arctan2(float(y) - cy, float(x) - cx)
            dist2 = (float(x) - cx) ** 2 + (float(y) - cy) ** 2
            candidates.append((dist2, angle, (float(x), float(y))))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [pos for _, _, pos in candidates[:charger_num]]


def resolved_exp_for(scale: int, rate: float, seed: int, sim_time: float) -> dict:
    """Every physical parameter of one scenario, explicitly."""
    space_length = float(config.SPACE_LENGTH)
    base = [space_length / 2.0, space_length / 2.0]
    return {
        "RANDOM_SEED": int(seed),
        "SIMULATION_TIME": float(sim_time),
        "SPACE_LENGTH": space_length,
        "SENSOR_NUM": int(scale),
        "SENSOR_BASE_CONSUMPTION_RATE": float(rate),
        "SENSOR_BATTERY_SIZE": float(config.SENSOR_BATTERY_SIZE),
        "SENSOR_SENSING_SIZE": float(config.SENSOR_SENSING_SIZE),
        "SENSOR_DATA_PACKET_SIZE": float(config.SENSOR_DATA_PACKET_SIZE),
        "SENSOR_SENSING_COST": float(config.SENSOR_SENSING_COST),
        "SENSOR_DATA_TRANSMISSION_COST": float(config.SENSOR_DATA_TRANSMISSION_COST),
        "SENSOR_COMMUNICATION_RANGE": float(config.SENSOR_COMMUNICATION_RANGE),
        "ENABLE_SENSOR_SENSING": bool(config.ENABLE_SENSOR_SENSING),
        "SENSOR_SENSING_INTERVAL": float(config.SENSOR_SENSING_INTERVAL),
        "ENABLE_DATA_FORWARDING": bool(config.ENABLE_DATA_FORWARDING),
        "DATA_FORWARDING_INTERVAL": float(config.DATA_FORWARDING_INTERVAL),
        "UAV_MAX_ENERGY": float(config.UAV_MAX_ENERGY),
        "UAV_VELOCITY": float(config.UAV_VELOCITY),
        "UAV_CHARGING_RANGE": float(config.UAV_CHARGING_RANGE),
        "UAV_CHARGING_POWER": float(config.UAV_CHARGING_POWER),
        "UAV_CHARGING_EFFICIENCY": float(config.UAV_CHARGING_EFFICIENCY),
        "UAV_MOVEMENT_POWER": float(config.UAV_MOVEMENT_POWER),
        "UAV_CHARGING_LAMBDA": float(config.UAV_CHARGING_LAMBDA),
        "UAV_CHARGING_BETA": float(config.UAV_CHARGING_BETA),
        "UAV_COMMUNICATION_RADIUS": float(config.UAV_COMMUNICATION_RADIUS),
        "UAV_HEIGHT": float(config.UAV_HEIGHT),
        "BASE_STATION_CHARGING_POWER": float(config.BASE_STATION_CHARGING_POWER),
        "CHARGER_NUM": 1,
        "CHARGER_INIT_POSITIONS": _charger_init_positions(1, space_length, base),
        "BASE_STATION_POSITION": base,
        "IDLE_INTERVAL": float(config.IDLE_INTERVAL),
        "CHARGER_DENSITY_GRID_SIZE": int(config.CHARGER_DENSITY_GRID_SIZE),
        "TARGET_NUM": int(config.TARGET_NUM),
        "TARGET_COVERAGE_RADIUS": float(config.TARGET_COVERAGE_RADIUS),
        "MAKE_MAP_FUNCTION": "assign_positions_powerlaw_graph",
    }


def apply_overrides_to_config(resolved_exp: dict) -> None:
    for key in _CONFIG_OVERRIDE_KEYS:
        if key in resolved_exp:
            setattr(config, key, resolved_exp[key])


def build_original_sensors(resolved_exp: dict) -> list:
    rng = np.random.default_rng(int(resolved_exp["RANDOM_SEED"]))
    battery = float(resolved_exp["SENSOR_BATTERY_SIZE"])
    side = float(resolved_exp["SPACE_LENGTH"])
    sensors = []
    for sensor_id in range(int(resolved_exp["SENSOR_NUM"])):
        sensor = CorrectPositionSensor(
            sensor_id=sensor_id,
            energy=battery * (0.2 + 0.8 * float(rng.random())),
            max_energy=battery,
            position=(float(rng.random() * side), float(rng.random() * side)),
        )
        sensor.set_base_consumption_rate(float(resolved_exp["SENSOR_BASE_CONSUMPTION_RATE"]))
        sensor.set_data_sensing_size(float(resolved_exp["SENSOR_DATA_PACKET_SIZE"]))
        sensor.set_sensing_cost(float(resolved_exp["SENSOR_SENSING_COST"]))
        sensor.set_data_transmission_cost(float(resolved_exp["SENSOR_DATA_TRANSMISSION_COST"]))
        sensors.append(sensor)
    return sensors


def build_simulator(resolved_exp: dict, strategy_cls, strategy_kwargs: dict) -> Simulator:
    """Construct the event-driven world for one scenario and one strategy."""
    seed = int(resolved_exp["RANDOM_SEED"])
    np.random.seed(seed)
    random.seed(seed)
    apply_overrides_to_config(resolved_exp)

    sensors = build_original_sensors(resolved_exp)
    runtime_state = [(float(s.get_energy()), float(s.get_base_consumption_rate())) for s in sensors]
    map_fn = getattr(make_map, resolved_exp["MAKE_MAP_FUNCTION"])
    map_fn(sensors, field_size=float(resolved_exp["SPACE_LENGTH"]), seed=seed)
    # The layout generator only places the sensors: keep the uniform-random
    # energies and base rates drawn above.
    for sensor, (energy, base_rate) in zip(sensors, runtime_state):
        sensor.set_energy(energy)
        sensor.set_base_consumption_rate(base_rate)

    charger_num = int(resolved_exp["CHARGER_NUM"])
    multi_logger = MultiDataLogger(charger_ids=list(range(charger_num)),
                                   logger_cls=CorrectSensorDataLogger)
    base_station_pos = tuple(resolved_exp["BASE_STATION_POSITION"])
    init_positions = resolved_exp["CHARGER_INIT_POSITIONS"]

    chargers = []
    for idx in range(charger_num):
        charger = CorrectPositionCharger(
            charger_id=idx, position=tuple(init_positions[idx]),
            max_energy=float(resolved_exp["UAV_MAX_ENERGY"]),
            charging_loss_formula=UAVChargingLossFromPaper(),
            movement_cost_formula=UAVMovingCostFromPaper(),
            data_logger=multi_logger)
        charger.set_velocity(float(resolved_exp["UAV_VELOCITY"]))
        charger.set_charging_range(float(resolved_exp["UAV_CHARGING_RANGE"]))
        charger.set_charging_power(float(resolved_exp["UAV_CHARGING_POWER"]))
        charger.set_charging_efficiency(float(resolved_exp["UAV_CHARGING_EFFICIENCY"]))
        if hasattr(charger, "set_height"):
            charger.set_height(float(resolved_exp.get("UAV_HEIGHT", 0.0)))
        charger.base_station_position = base_station_pos
        chargers.append(charger)

    topology = Topology(sensors=sensors, base_station_pos=base_station_pos,
                        comm_range=float(resolved_exp["SENSOR_COMMUNICATION_RANGE"]))
    topology.build_mst_tree_topology()

    sim = Simulator(
        end_time=float(resolved_exp["SIMULATION_TIME"]), chargers=chargers, sensors=sensors,
        route_strategy=strategy_cls, strategy_kwargs=strategy_kwargs,
        max_level=topology.get_max_level(), data_logger=multi_logger, visulizer=None,
        path=None, idle_interval=float(resolved_exp["IDLE_INTERVAL"]),
        targets=None, target_coverage_radius=resolved_exp.get("TARGET_COVERAGE_RADIUS"))

    for charger in chargers:
        sim.schedule_event(MoveToChargeEvent(time_end=0, charger=charger))
    sim.schedule_event(HeartbeatEvent(time_end=0, interval=1))
    if bool(resolved_exp.get("ENABLE_SENSOR_SENSING", False)):
        interval = float(resolved_exp.get("SENSOR_SENSING_INTERVAL", 0.0))
        if interval > 0:
            rng = np.random.default_rng(seed + 7919)
            for sensor in sensors:
                sim.schedule_event(SensorSensingEvent(
                    time_end=float(rng.uniform(0.0, interval)),
                    sensor_id=sensor.get_id(), interval=interval))
    if bool(resolved_exp.get("ENABLE_DATA_FORWARDING", False)):
        interval = float(resolved_exp.get("DATA_FORWARDING_INTERVAL", 0.0))
        if interval > 0:
            sim.schedule_event(DataForwardingEvent(time_end=interval, interval=interval))
    return sim


def build_training_simulator(seed: int, strategy_cls, strategy_kwargs: dict,
                             sim_time: float = HORIZON) -> Simulator:
    return build_simulator(resolved_exp_for(SCALE, RATE, seed, sim_time), strategy_cls, strategy_kwargs)
