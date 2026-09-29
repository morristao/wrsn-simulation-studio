"""Sensor nodes.

``SimpleSensor`` holds battery state, base consumption rate, routing-tree
parent/level and a data queue. ``CorrectPositionSensor`` is the sensor used in
the experiments (its position is known exactly).
"""


from abstract_sensor import AbstractSensor
import random
import numpy as np
from constant import RANDOM_SEED
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
class SimpleSensor(AbstractSensor):
    def __init__(self, sensor_id: int, energy: float, max_energy: float, position: tuple):
        self._id = sensor_id
        self._energy = energy
        self._max_energy = max_energy
        self._position = position
        self._parent_id = None
        self._level = None
        self._is_alive = True
        self._data_queue = 0.0  # queued data awaiting forwarding
        self._DATA_SENSING_SIZE=1
        self._DATA_TRANSMISSION_COST=1e-3
        self._SENSING_COST=1
        self._base_consumption_rate = 30#43 too big 20 too small
    def get_id(self) -> int:
        return self._id

    def get_energy(self) -> float:
        return self._energy

    def set_energy(self, energy: float):
        self._energy = min(energy, self._max_energy)

    def set_position(self, position: tuple):
        self._position = position

    def get_position(self) -> tuple:
        return self._position

    def get_max_energy(self) -> float:
        return self._max_energy


    def set_parent(self, parent_id: int):
        self._parent_id = parent_id

    def get_parent_id(self) -> int:
        return self._parent_id

    def set_level(self, level: int):
        self._level = level

    def get_level(self) -> int:
        return self._level

    def set_data_sensing_size(self, size: float):
        self._DATA_SENSING_SIZE = size

    def get_data_sensing_size(self) -> float:
            return self._DATA_SENSING_SIZE

    def enqueue_data(self, data_size: float):
        self._data_queue += data_size

    def dequeue_all_data(self) -> float:
        data = self._data_queue
        self._data_queue = 0.0
        return data
    def consume_energy(self, amount):
        if self._is_alive:
            self._energy -= amount
            if self._energy <= 0:
                self._energy = 0
                self._is_alive = False

    def is_alive(self):
        # Single source of truth for liveness
        return self._is_alive

    def set_alive(self, alive):
        self._is_alive = alive

    def set_base_consumption_rate(self, consumption_rate):
        self._base_consumption_rate = consumption_rate
    def get_base_consumption_rate(self):
        return self._base_consumption_rate
    def get_data_transmission_cost(self):
        return self._DATA_TRANSMISSION_COST
    def set_data_transmission_cost(self, cost):
        self._DATA_TRANSMISSION_COST = cost
    def get_sensing_cost(self):
        return self._SENSING_COST
    def set_sensing_cost(self, cost):
        self._SENSING_COST = cost
    def get_deadline(self):
        return self.get_energy()/self.get_base_consumption_rate()

class CorrectPositionSensor(SimpleSensor):
    def __init__(self, sensor_id: int, energy: float, max_energy: float, position: tuple):
        super().__init__(sensor_id, energy, max_energy, position)
        self.is_corrected = True

    def set_real_position(self, position: tuple):
        self._position = position

    def get_real_position(self) -> tuple:
        return self._position
