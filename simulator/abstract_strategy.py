"""Charging-strategy interface.

At every decision the simulator calls ``select_next_sensor_to_charge`` and
moves the charger to the returned object's position (a sensor or a stop
point wrapped as a sensor-like object). Recipients are then decided by the
charging physics, not by the strategy.
"""
import abc


class ChargingRouteStrategy(abc.ABC):
    def __init__(self, simulator, **kwargs):
        self.simulator = simulator
        self.kwargs = kwargs

    @abc.abstractmethod
    def select_next_sensor_to_charge(self, charger, sensors):
        """Return the next target (anything with ``get_position()``) or None to idle."""
