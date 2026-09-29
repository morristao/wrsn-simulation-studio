import abc

class AbstractCharger(abc.ABC):
    @abc.abstractmethod
    def get_position(self) -> tuple:
        pass

    @abc.abstractmethod
    def move_to(self, position: tuple):
        pass

    @abc.abstractmethod
    def charge(self, sensor, amount: float):
        pass
