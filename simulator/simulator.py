"""Discrete-event simulator core.

``Simulator`` owns the event queue (a min-heap ordered by event end time), the
sensors, the mobile charger(s) and the charging strategy. ``run`` pops events
in time order and lets each event mutate the world and schedule follow-ups,
until the queue is empty or the next event lies beyond ``end_time``.
"""
import heapq

import config


class Simulator:
    def __init__(self, end_time=200.0, charger=None, chargers=None, sensors=None, route_strategy=None,
                 max_level=0, data_logger=None, visulizer=None, strategy_kwargs=None, path=None,
                 idle_interval=1.0, targets=None, target_coverage_radius=None):
        self.current_time = 0.0
        self.round = 0
        self.end_time = end_time
        self.event_queue = []  # min-heap of pending events

        if chargers is not None:
            self.chargers = chargers
        else:
            self.chargers = [charger] if charger is not None else []
        self.charger = self.chargers[0] if self.chargers else charger
        self.sensors = sensors if sensors is not None else []
        self.sensors_id_map = {sensor.get_id(): sensor for sensor in self.sensors}
        self.max_level = max_level
        self.data_logger = data_logger
        self.path = path
        self.base_station_position = getattr(self.charger, "base_station_position", None) if self.charger else None
        self.visulizer = visulizer(self) if visulizer is not None else None
        self.request_manager = None
        self.route_strategy = route_strategy(self, kwargs=strategy_kwargs) if route_strategy is not None else None
        self.idle_interval = idle_interval
        self.targets = targets
        self.target_coverage_radius = target_coverage_radius

    def schedule_event(self, event):
        heapq.heappush(self.event_queue, event)

    def get_sensor_by_id(self, sensor_id):
        return self.sensors_id_map.get(sensor_id)

    def run(self, observer=None):
        """Process events; optional read-only observer sees settled timestamps.

        observer(simulator, phase) receives start/update/completed. Updates occur
        after all events at the current timestamp, including generated follow-ups.
        With no observer, the original event ordering and physics are unchanged.
        """
        if observer is not None:
            observer(self, "start")
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            if event.time_end > self.end_time:
                if getattr(config, "VERBOSE_SIM_EVENTS", False):
                    print(f"Event time {event.time_end} exceeds simulation end time {self.end_time}, stopping simulation.")
                break
            assert self.current_time <= event.time_end
            self.current_time = event.time_end
            for ev in event.handle_event(self):
                self.schedule_event(ev)
            if observer is not None and (not self.event_queue or
                                        self.event_queue[0].time_end > self.current_time):
                observer(self, "update")
        if observer is not None:
            observer(self, "completed")
