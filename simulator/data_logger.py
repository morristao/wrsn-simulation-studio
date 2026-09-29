"""Episode metrics.

``DataLogger`` accumulates what an episode reports: charger movement, energy
delivered and spent, charging/base-recharge time, per-sensor lifetimes, and
the alive-count time series sampled at every heartbeat (used for Alive-AUC).
``MultiDataLogger`` keeps one aggregate logger (``total``) plus one logger per
charger and forwards every call to both.
"""
import config


class DataLogger:
    def __init__(self):
        self.charging_amount = 0.0              # energy spent by the charger on charging (J)
        self.sensor_lifetime = {}               # sensor id -> death time
        self.movement = 0                       # distance travelled (m)
        self.movement_history = []
        self.round_logger = []
        self.live_sensor_num = 0
        self.cost_time = 0.0
        self.live_sensor_num_history = []       # alive count at every heartbeat
        self.cost_time_history = []             # heartbeat times
        self.sensor_received_energy_total = 0.0
        self.charging_time = 0
        self.base_recharge_count = 0
        self.base_recharge_time = 0.0
        self.base_recharge_amount = 0.0
        self.charge_stop_count = 0
        self.charge_recipient_counts = []
        self.infeasible_target_count = 0
        self.no_target_count = 0
        self.decision_latency_seconds = 0.0
        self.decision_count = 0

    def log_movement(self, distance, charger_id=None):
        self.movement += distance
        self.movement_history.append(self.movement)
        if self.round_logger:
            self.round_logger[-1].log_movement(distance)

    def log_charging(self, amount, charger_id=None):
        self.charging_amount += amount
        if self.round_logger:
            self.round_logger[-1].log_charging(amount)

    def log_charging_time(self, time, charger_id=None):
        self.charging_time += time
        if self.round_logger:
            self.round_logger[-1].log_charging_time(time)

    def log_base_recharge(self, charger_id=None):
        self.base_recharge_count += 1
        if self.round_logger:
            self.round_logger[-1].log_base_recharge()

    def log_base_recharge_time(self, time, charger_id=None):
        self.base_recharge_time += time
        if self.round_logger:
            self.round_logger[-1].log_base_recharge_time(time)

    def log_base_recharge_amount(self, amount, charger_id=None):
        self.base_recharge_amount += amount
        if self.round_logger:
            self.round_logger[-1].log_base_recharge_amount(amount)

    def log_charge_stop(self, recipient_count, charger_id=None):
        self.charge_stop_count += 1
        self.charge_recipient_counts.append(int(recipient_count))
        if self.round_logger:
            self.round_logger[-1].log_charge_stop(recipient_count)

    def log_infeasible_target(self, charger_id=None):
        self.infeasible_target_count += 1
        if self.round_logger:
            self.round_logger[-1].log_infeasible_target()

    def log_no_target(self, charger_id=None):
        self.no_target_count += 1
        if self.round_logger:
            self.round_logger[-1].log_no_target()

    def log_decision_latency(self, seconds, charger_id=None):
        self.decision_latency_seconds += float(seconds)
        self.decision_count += 1
        if self.round_logger:
            self.round_logger[-1].log_decision_latency(seconds)

    def log_live_sensor_num(self, live_sensor_num, charger_id=None):
        self.live_sensor_num = live_sensor_num
        self.live_sensor_num_history.append(live_sensor_num)
        if self.round_logger:
            self.round_logger[-1].log_live_sensor_num(live_sensor_num)

    def log_sensor_lifetime(self, sensor_id, lifetime, charger_id=None):
        self.sensor_lifetime[sensor_id] = lifetime
        if self.round_logger:
            self.round_logger[-1].log_sensor_lifetime(sensor_id, lifetime)

    def log_cost_time(self, cost_time, charger_id=None):
        self.cost_time = cost_time
        self.cost_time_history.append(cost_time)
        if self.round_logger:
            self.round_logger[-1].log_cost_time(cost_time)

    def log_sensor_received_energy_total(self, energy, charger_id=None):
        self.sensor_received_energy_total += energy
        if self.round_logger:
            self.round_logger[-1].log_sensor_received_energy_total(energy)

    def get_summary(self, simulation):
        """Episode summary. ``sensor_survival_rate`` is the fraction of sensors
        alive at the last heartbeat; lifetimes of surviving sensors count as
        the full horizon."""
        sensor_lifetime_min = 10e9
        sensor_lifetime_max = 0
        sensor_lifetime_sum = 0
        for sensor_id in self.sensor_lifetime.keys():
            sensor_lifetime_max = max(sensor_lifetime_max, self.sensor_lifetime[sensor_id])
            sensor_lifetime_min = min(sensor_lifetime_min, self.sensor_lifetime[sensor_id])
            sensor_lifetime_sum += self.sensor_lifetime[sensor_id]
        simulation_time = simulation.end_time
        sensor_num = len(simulation.sensors)
        if len(self.sensor_lifetime) < sensor_num:
            sensor_lifetime_min = min(sensor_lifetime_min, simulation_time)
            sensor_lifetime_max = max(sensor_lifetime_max, simulation_time)
            sensor_lifetime_sum += (sensor_num - len(self.sensor_lifetime)) * simulation_time

        sensor_survival_rate = self.live_sensor_num / max(sensor_num, 1)
        mc_energy_utilization_efficiency = (
            self.sensor_received_energy_total / self.charging_amount
            if self.charging_amount > 1e-12
            else 0.0
        )
        return {
            "movement": self.movement,
            "charging_amount": self.charging_amount,
            "sensor_received_energy_total": self.sensor_received_energy_total,
            "sensor_survival_rate": sensor_survival_rate,
            "mc_energy_utilization_efficiency": mc_energy_utilization_efficiency,
            "sensor_lifetime_min": sensor_lifetime_min,
            "sensor_lifetime_max": sensor_lifetime_max,
            "sensor_lifetime_avg": sensor_lifetime_sum / sensor_num,
            "live_sensor_num": self.live_sensor_num,
            "cost_time": self.cost_time,
            "charging_time": self.charging_time,
            "base_recharge_count": self.base_recharge_count,
            "base_recharge_time": self.base_recharge_time,
            "base_recharge_amount": self.base_recharge_amount,
            "charge_stop_count": self.charge_stop_count,
            "infeasible_target_count": self.infeasible_target_count,
            "no_target_count": self.no_target_count,
            "decision_latency_seconds": self.decision_latency_seconds,
            "decision_count": self.decision_count,
            "mean_decision_walltime_seconds": (self.decision_latency_seconds / self.decision_count
                                               if self.decision_count else None),
        }


class MultiDataLogger:
    """Aggregate logger (``total``) plus one logger per charger id."""

    def __init__(self, charger_ids, logger_cls=DataLogger):
        self.total = logger_cls()
        self.per_charger = {cid: logger_cls() for cid in charger_ids}

    def start_round(self, logger_cls):
        self.total.round_logger.append(logger_cls())
        for logger in self.per_charger.values():
            logger.round_logger.append(logger_cls())

    def _both(self, method, charger_id, *args):
        getattr(self.total, method)(*args)
        if charger_id in self.per_charger:
            getattr(self.per_charger[charger_id], method)(*args)

    def log_movement(self, distance, charger_id=None):
        self._both("log_movement", charger_id, distance)

    def log_charging(self, amount, charger_id=None):
        self._both("log_charging", charger_id, amount)

    def log_charging_time(self, time, charger_id=None):
        self._both("log_charging_time", charger_id, time)

    def log_base_recharge(self, charger_id=None):
        self._both("log_base_recharge", charger_id)

    def log_base_recharge_time(self, time, charger_id=None):
        self._both("log_base_recharge_time", charger_id, time)

    def log_base_recharge_amount(self, amount, charger_id=None):
        self._both("log_base_recharge_amount", charger_id, amount)

    def log_sensor_lifetime(self, sensor_id, lifetime, charger_id=None):
        self._both("log_sensor_lifetime", charger_id, sensor_id, lifetime)

    def log_sensor_received_energy_total(self, energy, charger_id=None):
        self._both("log_sensor_received_energy_total", charger_id, energy)

    def log_charge_stop(self, recipient_count, charger_id=None):
        self._both("log_charge_stop", charger_id, recipient_count)

    def log_infeasible_target(self, charger_id=None):
        self._both("log_infeasible_target", charger_id)

    def log_no_target(self, charger_id=None):
        self._both("log_no_target", charger_id)

    def log_decision_latency(self, seconds, charger_id=None):
        self._both("log_decision_latency", charger_id, seconds)

    def log_live_sensor_num_all(self, live_sensor_num):
        self.total.log_live_sensor_num(live_sensor_num)
        if not bool(getattr(config, "PERF_LOG_PER_CHARGER_GLOBAL_HISTORY", False)):
            return
        for logger in self.per_charger.values():
            logger.log_live_sensor_num(live_sensor_num)

    def log_cost_time_all(self, cost_time):
        self.total.log_cost_time(cost_time)
        if not bool(getattr(config, "PERF_LOG_PER_CHARGER_GLOBAL_HISTORY", False)):
            return
        for logger in self.per_charger.values():
            logger.log_cost_time(cost_time)

    def get_summary(self, simulation):
        return self.total.get_summary(simulation)


class CorrectSensorDataLogger(DataLogger):
    """Logger used in the experiments (sensors with exact positions)."""
