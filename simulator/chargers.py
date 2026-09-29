"""Mobile charger (MC) physics.

``AdvancedCharger`` holds the MC state (position, battery, speed, charging
radius/power/efficiency) and implements movement with the energy check that
sends the MC back to the base station when it could not return afterwards.

``CorrectPositionCharger.charge`` implements one-to-many charging at a stop:
every live sensor within the charging radius is a recipient, the transmit
power is split equally among the recipients, each recipient's received rate
follows the distance-dependent loss model, and the MC dwells until the
slowest recipient is full. The stop costs dwell time x transmit power.
Return codes: dwell time (s) on success, -1 if the MC must first return to
base, -2 if no live sensor is in range.
"""
from math import dist

from abstract_charger import AbstractCharger
from events import _verbose


class AdvancedCharger(AbstractCharger):
    """Mobile charger with battery, movement cost and range charging."""

    def __init__(self, charger_id, position, max_energy, charging_loss_formula, movement_cost_formula, data_logger):
        """
        :param charger_id: charger id
        :param position: initial position
        :param max_energy: battery capacity (J)
        :param charging_loss_formula: ChargingLossFormula instance
        :param movement_cost_formula: MovementCostFormula instance
        """
        self.charger_id = charger_id
        self._position = position
        self.max_energy = max_energy
        self.energy = max_energy
        self.charging_loss_formula = charging_loss_formula
        self.movement_cost_formula = movement_cost_formula
        # fallback values; scenario builders set every one of them explicitly
        self.base_station_position = (0, 0)
        self._velocity = 15.0
        self._charging_range = 5.0
        self._charging_power = 5000.0
        self.data_logger = data_logger
        self._comunicaion_radius = 5
        self._charging_efficiency = 0.9
        self._height = 0.0

    def get_height(self):
        return self._height

    def set_height(self, height):
        self._height = height

    def get_charging_range(self):
        return self._charging_range

    def set_charging_range(self, charging_range):
        self._charging_range = charging_range

    def get_position(self):
        return self._position

    def set_position(self, position):
        self._position = position

    def get_velocity(self):
        return self._velocity

    def set_velocity(self, velocity):
        self._velocity = velocity

    def get_charging_power(self):
        return self._charging_power

    def set_charging_power(self, charging_power):
        self._charging_power = charging_power

    def get_charging_efficiency(self):
        return self._charging_efficiency

    def set_charging_efficiency(self, charging_efficiency):
        self._charging_efficiency = charging_efficiency

    def move_to(self, position):
        """Move to ``position`` and pay the movement energy.

        Returns the distance travelled, or -1 when the MC would not be able to
        return to base from ``position`` (the caller then sends it to base).
        """
        distance = dist(self._position, position)
        move_cost = self.movement_cost_formula.calculate_movement_power(self.get_velocity()) * (distance / self.get_velocity())
        if self.max_energy < move_cost + self.target_position_back_to_base_cost(position):
            raise ValueError(
                f"charger {self.charger_id} (at {self.get_position()}): capacity {self.max_energy} cannot cover "
                f"moving to {position} and returning ({move_cost:.2f}+{self.target_position_back_to_base_cost(position):.2f})")
        if self.energy < move_cost + self.target_position_back_to_base_cost(position) and tuple(position) != tuple(self.base_station_position):
            if _verbose("VERBOSE_SIM_EVENTS"):
                print(f"charger {self.charger_id}: insufficient energy for move ({move_cost}), returning to base")
            return -1
        if self.energy < move_cost:
            raise ValueError(f"charger {self.charger_id}: energy {self.energy} < move cost {move_cost:.2f} to {position}")
        self.energy -= move_cost
        self._position = position
        self.data_logger.log_movement(distance, charger_id=self.charger_id)
        return distance

    def target_position_back_to_base_cost(self, target_position):
        """Energy to fly from ``target_position`` back to the base station."""
        distance = dist(target_position, self.base_station_position)
        return self.movement_cost_formula.calculate_movement_power(self.get_velocity()) * (distance / self.get_velocity())

    def get_back_to_base_cost(self):
        return self.target_position_back_to_base_cost(self._position)


class CorrectPositionCharger(AdvancedCharger):
    """Mobile charger with exact sensor positions (the setting of the paper)."""

    def charge(self, sensors, simulator=None, current_time=0, is_simulation=False):
        """One-to-many charging at the current position (see module docstring)."""
        current_position = self._position
        charging_range = self.get_charging_range()
        sensors_in_range = []
        distances_by_id = {}
        for sensor in sensors:
            if not sensor.is_alive():
                continue
            distance = dist(current_position, sensor.get_position())
            if distance <= charging_range:
                sensors_in_range.append(sensor)
                distances_by_id[sensor.get_id()] = distance

        if not sensors_in_range:
            if _verbose("VERBOSE_SIM_EVENTS"):
                print(f"charger {self.charger_id}: no live sensor in range")
            return -2

        # transmit power is split equally among the recipients
        seperate_charging_power = self.get_charging_power() / len(sensors_in_range)
        max_charging_time = 0.0
        for sensor in sensors_in_range:
            charging_rate = self.charging_loss_formula.calculate_charging_rate(
                distances_by_id[sensor.get_id()]
            ) * seperate_charging_power
            charging_time = (sensor.get_max_energy() - sensor.get_energy()) / charging_rate
            if charging_time > max_charging_time:
                max_charging_time = charging_time

        charging_energy_required = max_charging_time * self.get_charging_power()
        total_energy_required = charging_energy_required  # no hover power in this model

        if self.energy < total_energy_required + self.get_back_to_base_cost():
            if _verbose("VERBOSE_SIM_EVENTS"):
                print(f"charger {self.charger_id}: insufficient energy to charge, returning to base")
            return -1
        total_sensor_recevied_energy = 0
        if not is_simulation:
            self.energy -= total_energy_required
            for sensor in sensors_in_range:
                needed_energy = sensor.get_max_energy() - sensor.get_energy()
                sensor.set_energy(sensor.get_max_energy())
                total_sensor_recevied_energy += needed_energy
        if sensors:
            self.data_logger.log_charging(charging_energy_required, charger_id=self.charger_id)
            self.data_logger.log_sensor_received_energy_total(total_sensor_recevied_energy, charger_id=self.charger_id)
            self.data_logger.log_charging_time(max_charging_time, charger_id=self.charger_id)
        return max_charging_time
