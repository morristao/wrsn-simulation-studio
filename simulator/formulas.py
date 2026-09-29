"""Charger physics models.

* Charging: a sensor at distance d from the charger receives a fraction
  lambda / (d + beta)^2 of the transmit power allotted to it
  (lambda = UAV_CHARGING_LAMBDA, beta = UAV_CHARGING_BETA).
* Movement: constant movement power UAV_MOVEMENT_POWER (J/s) while flying.
"""
import abc

import config


class ChargingLossFormula(abc.ABC):
    @abc.abstractmethod
    def calculate_charging_rate(self, distance: float) -> float:
        """Fraction of transmitted power received at ``distance``."""


class MovementCostFormula(abc.ABC):
    @abc.abstractmethod
    def calculate_movement_power(self, v: float) -> float:
        """Power (J/s) drawn while moving at speed ``v``."""


class UAVMovingCostFromPaper(MovementCostFormula):
    def calculate_movement_power(self, v):
        return float(getattr(config, "UAV_MOVEMENT_POWER", 0.01))


class UAVChargingLossFromPaper(ChargingLossFormula):
    def calculate_charging_rate(self, distance: float) -> float:
        lambda_const = float(getattr(config, "UAV_CHARGING_LAMBDA", 36.0))
        beta = float(getattr(config, "UAV_CHARGING_BETA", 30.0))
        return lambda_const / ((distance + beta) ** 2)
