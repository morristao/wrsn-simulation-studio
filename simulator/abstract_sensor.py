import abc

class AbstractSensor(abc.ABC):
    @abc.abstractmethod
    def get_id(self) -> int:
        pass

    @abc.abstractmethod
    def get_energy(self) -> float:
        pass

    @abc.abstractmethod
    def set_energy(self, energy: float):
        pass

    @abc.abstractmethod
    def get_position(self) -> tuple:
        pass

    @abc.abstractmethod
    def consume_energy(self, amount: float):
        pass

    @abc.abstractmethod
    def is_alive(self) -> bool:
        pass

    @abc.abstractmethod
    def get_level(self) -> int:
        pass

    @abc.abstractmethod
    def get_parent_id(self) -> int:
        pass

    @abc.abstractmethod
    def enqueue_data(self, data_size: float):
        pass

    @abc.abstractmethod
    def dequeue_all_data(self) -> float:
        pass
