"""Simulation events.

* ``HeartbeatEvent``   - every ``interval`` seconds: drain each live sensor's
  base consumption, schedule deaths, log the alive count.
* ``SensorSensingEvent`` / ``DataForwardingEvent`` - network workload: sensing
  costs energy and produces data that is forwarded hop by hop up the MST
  routing tree, at a distance-dependent transmission cost.
* ``SensorDeathEvent`` - marks a sensor dead and records its lifetime.
* ``MoveToChargeEvent`` - asks the strategy for the next stop, checks the
  movement energy, and schedules the move (or a return to base).
* ``ChargerMoveEvent`` - moves the charger and fires the arrival event.
* ``ChargeEvent`` - one-to-many charging at the arrival pose; the recipients
  are decided by physics, never by the strategy (``realized_charge_targets``).
* ``BaseRechargeEvent`` / ``BaseChargeEvent`` - fly to base and recharge at
  the base-station power.
"""
import abc
import time
from math import dist

import numpy as np

import config
from abstract_charger import AbstractCharger
from constant import RANDOM_SEED
from simulator_constants import config_value as _simulator_config_value

np.random.seed(RANDOM_SEED)


def _verbose(flag_name: str, default: bool = False) -> bool:
    return bool(getattr(config, flag_name, default))


def realized_charge_targets(sensors, strategy_targets, charger_position, charging_range):
    """The single authority on who receives energy at a stop.

    A strategy chooses where the charger stops. What it reaches is then a fact
    about the world at arrival: every alive sensor within charging range of the
    charger's actual position, and nothing else. ``strategy_targets`` is
    accepted but cannot add a sensor that is out of range or remove one that is
    in range: charging power is split among recipients, so a strategy that
    named a strict subset would charge its chosen sensors faster, and
    cross-method comparison would no longer share the same physics.
    """
    del strategy_targets  # deliberately not consulted for physics
    reachable = []
    for sensor in sensors or []:
        if sensor is None or not sensor.is_alive():
            continue
        if dist(charger_position, sensor.get_position()) <= charging_range:
            reachable.append(sensor)
    return reachable


class Event(abc.ABC):
    def __init__(self, time_end: float):
        self.time_end = time_end

    def __lt__(self, other):
        return self.time_end < other.time_end

    @abc.abstractmethod
    def handle_event(self, simulator):
        pass


class HeartbeatEvent(Event):
    """Periodic drain of every live sensor's base consumption over ``interval``."""

    def __init__(self, time_end: float, interval: float):
        super().__init__(time_end)
        self.interval = interval

    def handle_event(self, simulator):
        new_death_sensor_event = []
        live_num = 0
        for sensor in simulator.sensors:
            if sensor.is_alive():
                sensor.consume_energy(sensor.get_base_consumption_rate() * self.interval)
                if sensor.get_energy() <= 0:
                    if _verbose("VERBOSE_SENSOR_DEATH") or _verbose("VERBOSE_SIM_EVENTS"):
                        print(f"Time {self.time_end}: sensor {sensor.get_id()} depleted")
                    new_death_sensor_event.append(SensorDeathEvent(self.time_end, sensor.get_id()))
                else:
                    live_num += 1

        # alive-count time series, one sample per heartbeat
        if simulator.data_logger:
            if hasattr(simulator.data_logger, "log_live_sensor_num_all"):
                simulator.data_logger.log_live_sensor_num_all(live_num)
            else:
                simulator.data_logger.log_live_sensor_num(live_num)
            if hasattr(simulator.data_logger, "log_cost_time_all"):
                simulator.data_logger.log_cost_time_all(self.time_end)
            else:
                simulator.data_logger.log_cost_time(self.time_end)
        if hasattr(simulator.route_strategy, "on_heartbeat"):
            simulator.route_strategy.on_heartbeat(self.time_end)

        log_every = getattr(config, "HEARTBEAT_LOG_INTERVAL", None)
        if log_every is not None and log_every > 0:
            if int(self.time_end) % int(log_every) == 0:
                avg_e = 0.0
                if live_num > 0:
                    avg_e = sum(s.get_energy() for s in simulator.sensors if s.is_alive()) / live_num
                print(f"[HB] time={self.time_end:.0f} alive={live_num} avg_energy={avg_e:.2f}")

        next_time = self.time_end + self.interval
        if next_time <= simulator.end_time:
            return [HeartbeatEvent(next_time, self.interval)] + new_death_sensor_event
        return new_death_sensor_event


class SensorSensingEvent(Event):
    """One sensing action: enqueue a packet and pay the sensing cost."""

    def __init__(self, time_end, sensor_id, interval):
        super().__init__(time_end)
        self.sensor_id = sensor_id
        self.interval = interval

    def handle_event(self, simulator):
        sensor = simulator.get_sensor_by_id(self.sensor_id)
        if sensor is None or not sensor.is_alive():
            return []
        packet_size = max(0.0, float(sensor.get_data_sensing_size()))
        sensing_cost = max(0.0, float(sensor.get_sensing_cost()))
        sensor.enqueue_data(packet_size)
        sensor.consume_energy(sensing_cost)
        if not sensor.is_alive():
            return [SensorDeathEvent(self.time_end, self.sensor_id)]
        return [SensorSensingEvent(self.time_end + self.interval, self.sensor_id, self.interval)]


class SensorDeathEvent(Event):
    def __init__(self, time_end, sensor_id):
        super().__init__(time_end)
        self.sensor_id = sensor_id

    def handle_event(self, simulator):
        sensor = simulator.get_sensor_by_id(self.sensor_id)
        if sensor.is_alive():
            sensor.set_alive(False)
            if _verbose("VERBOSE_SENSOR_DEATH") or _verbose("VERBOSE_SIM_EVENTS"):
                print(f"Time {self.time_end}: sensor {self.sensor_id} dead")
            simulator.data_logger.log_sensor_lifetime(self.sensor_id, self.time_end)
            if hasattr(simulator.route_strategy, "on_sensor_death_generic"):
                simulator.route_strategy.on_sensor_death_generic(sensor)
        return []


class DataForwardingEvent(Event):
    """Multi-hop forwarding: from the deepest routing level upwards, every live
    sensor sends its queue to its parent (or the base station) and pays
    data x cost x distance^2."""

    def __init__(self, time_end: float, interval: float):
        super().__init__(time_end)
        self.interval = interval

    def handle_event(self, simulator):
        max_level = simulator.max_level
        sensors_by_level = {}
        for s in simulator.sensors:
            lvl = s.get_level()
            if lvl:
                sensors_by_level.setdefault(lvl, []).append(s)

        for lvl in range(max_level, 0, -1):
            if lvl not in sensors_by_level:
                continue
            for s in sensors_by_level[lvl]:
                if not s.is_alive():
                    continue
                data_to_send = s.dequeue_all_data()
                if data_to_send > 0:
                    parent_id = s.get_parent_id()
                    if parent_id == -1:
                        base_pos = getattr(simulator, "base_station_position", None)
                        if base_pos is None:
                            base_pos = simulator.charger.get_position()
                        energy_cost = data_to_send * s.get_data_transmission_cost() * (dist(s.get_position(), base_pos) ** 2)
                        s.consume_energy(energy_cost)
                    else:
                        parent_sensor = simulator.get_sensor_by_id(parent_id)
                        if parent_sensor is not None and parent_sensor.is_alive():
                            energy_cost = data_to_send * s.get_data_transmission_cost() * (dist(s.get_position(), parent_sensor.get_position()) ** 2)
                            s.consume_energy(energy_cost)
                            parent_sensor.enqueue_data(data_to_send)

        next_time = self.time_end + self.interval
        if next_time <= simulator.end_time:
            return [DataForwardingEvent(next_time, self.interval)]
        return []


class MoveToChargeEvent(Event):
    """Decision point: the strategy picks the next stop (zero simulated time)."""

    def __init__(self, time_end, charger):
        super().__init__(time_end)
        self.charger = charger

    def handle_event(self, simulator):
        alive_count = 0
        for sensor in simulator.sensors:
            if sensor.is_alive():
                alive_count += 1
                if alive_count > 1:
                    break
        if alive_count <= 1:
            return []
        charger = self.charger

        decision_started = time.perf_counter()
        target_sensor = simulator.route_strategy.select_next_sensor_to_charge(charger, simulator.sensors)
        if simulator.data_logger:
            simulator.data_logger.log_decision_latency(
                time.perf_counter() - decision_started,
                charger_id=getattr(charger, "charger_id", None),
            )

        if target_sensor is None:
            if simulator.data_logger:
                simulator.data_logger.log_no_target(charger_id=getattr(charger, "charger_id", None))
            idle_interval = getattr(simulator, "idle_interval", 1.0)
            return [MoveToChargeEvent(time_end=self.time_end + idle_interval, charger=self.charger)]

        target_position = target_sensor.get_position()
        distance = dist(target_position, charger.get_position())
        move_time = distance / charger.get_velocity()
        move_cost = charger.movement_cost_formula.calculate_movement_power(charger.get_velocity()) * move_time

        if charger.energy < move_cost:
            if simulator.data_logger:
                simulator.data_logger.log_infeasible_target(charger_id=getattr(charger, "charger_id", None))
            return [BaseRechargeEvent(self.time_end, charger=charger)]

        return [ChargerMoveEvent(self.time_end, target_position, charger=charger, arrive_event=ChargeEvent)]


class ChargerMoveEvent(Event):
    """Move the charger to ``target_position``; fire ``arrive_event`` on arrival."""

    def __init__(self, time_end, target_position, charger, arrive_event, *args):
        super().__init__(time_end)
        self.target_position = target_position
        self.charger = charger
        self.arrive_event = arrive_event
        self.args = args

    def handle_event(self, simulator):
        charger = self.charger
        cost_time = dist(charger.get_position(), self.target_position) / charger.get_velocity()
        move_success = charger.move_to(self.target_position)
        if move_success == -1:  # could not return to base afterwards: recharge first
            return [BaseRechargeEvent(self.time_end, charger=charger)]
        return [self.arrive_event(self.time_end + cost_time, self.charger, *self.args)]


class ChargeEvent(Event):
    """One-to-many charging at the charger's current position."""

    def __init__(self, time_end, charger):
        super().__init__(time_end)
        self.charger = charger

    def handle_event(self, simulator):
        charger: AbstractCharger = self.charger
        sensors = simulator.sensors
        physical_recipients = [
            sensor for sensor in sensors
            if sensor.is_alive()
            and dist(sensor.get_position(), charger.get_position()) <= charger.get_charging_range()
        ]
        # the strategy decides only where the charger goes; who receives
        # energy is decided here from the arrival pose and the alive set
        strategy_targets = None
        if hasattr(simulator.route_strategy, "get_charge_targets"):
            strategy_targets = simulator.route_strategy.get_charge_targets(charger, sensors)
        charge_targets = realized_charge_targets(
            sensors, strategy_targets, charger.get_position(), charger.get_charging_range())
        charging_time = charger.charge(charge_targets, simulator, self.time_end)
        if charging_time == -1:  # not enough energy: recharge at base first
            return [BaseRechargeEvent(self.time_end, charger=charger)]
        if charging_time == -2:
            if simulator.data_logger:
                simulator.data_logger.log_no_target(charger_id=getattr(charger, "charger_id", None))
            # no live sensor in range: advance time slightly to avoid a zero-time loop
            idle_wait = max(getattr(simulator, "idle_interval", 1.0), 1e-6)
            if hasattr(simulator.route_strategy, "on_charge_no_targets_generic"):
                simulator.route_strategy.on_charge_no_targets_generic(charger, charge_targets)
            return [MoveToChargeEvent(time_end=self.time_end + idle_wait, charger=self.charger)]
        charging_time = max(charging_time, 0)
        if charging_time > 0 and simulator.data_logger:
            simulator.data_logger.log_charge_stop(
                len(physical_recipients),
                charger_id=getattr(charger, "charger_id", None),
            )
        if hasattr(simulator.route_strategy, "on_charge_complete_generic"):
            simulator.route_strategy.on_charge_complete_generic(charger, charge_targets)
        if charging_time <= 0:
            # guard against zero-time rescheduling loops
            charging_time = max(getattr(simulator, "idle_interval", 1.0), 1e-6)
        if _verbose("VERBOSE_CHARGE_PROGRESS"):
            print(f"{int(self.time_end / simulator.end_time * 100)}% dwell={charging_time:.1f}s "
                  f"alive={sum(sensor.is_alive() for sensor in sensors)}")
        return [MoveToChargeEvent(time_end=self.time_end + charging_time, charger=self.charger)]


class BaseRechargeEvent(Event):
    """Fly back to the base station, then recharge there."""

    def __init__(self, time_end, charger):
        super().__init__(time_end)
        self.charger = charger

    def handle_event(self, simulator):
        charger = self.charger
        if simulator.data_logger:
            simulator.data_logger.log_base_recharge(charger_id=charger.charger_id)
        return [ChargerMoveEvent(self.time_end, charger.base_station_position, charger, BaseChargeEvent)]


class BaseChargeEvent(Event):
    """Recharge to full at the base-station charging power."""

    def __init__(self, time_end, charger):
        super().__init__(time_end)
        self.charger = charger

    def handle_event(self, simulator):
        charger = self.charger
        _base_station_charging_power = _simulator_config_value("BASE_STATION_CHARGING_POWER")
        charing_time = (charger.max_energy - charger.energy) / _base_station_charging_power
        recharge_amount = charger.max_energy - charger.energy
        charger.energy = charger.max_energy
        if _verbose("VERBOSE_BASE_RECHARGE") or _verbose("VERBOSE_SIM_EVENTS"):
            print(f"Time {self.time_end + charing_time}: charger recharged at base")
        if simulator.data_logger:
            simulator.data_logger.log_base_recharge_time(charing_time, charger_id=charger.charger_id)
            simulator.data_logger.log_base_recharge_amount(recharge_amount, charger_id=charger.charger_id)
        return [MoveToChargeEvent(time_end=self.time_end + charing_time, charger=self.charger)]
